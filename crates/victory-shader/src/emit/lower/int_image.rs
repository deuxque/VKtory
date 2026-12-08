//! Consumer-driven integer view classification for non-d16 `image_load`,
//! `image_load_mip`, and typed `buffer_load_format_*` loads.
//!
//! Declaring integer textures or typed buffers (`R32_UINT`, `R16_UINT`,
//! `R8_UINT`, ...) with `ElementType::F32` (`0x409`) and `textureLoad.f32` /
//! `bufferLoad.f32` compiles under Vulkan to `OpTypeImage %float` +
//! `OpImageFetch %v4float` against `VK_FORMAT_*_UINT` views
//! (`VUID-vkCmdDraw-None-08611`). When every consumer of the loaded channels is
//! unambiguously integer-only (after following type-neutral moves, selects,
//! bitwise ops, and lane shuffles), lower the load with `ElementType::U32`
//! (`0x405`) and `textureLoad.i32` / `bufferLoad.i32` instead.

use std::collections::{HashMap, HashSet};

use super::Lower;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::resource::Site;

/// Reverse def-use index over SSA values, built lazily once per `Lower` on the
/// first image or typed-buffer load query.
pub(super) struct ValueReaders {
    phis: HashMap<Value, Vec<Value>>,
    insts: HashMap<Value, Vec<Site>>,
}

impl ValueReaders {
    pub(super) fn of(p: &Program) -> Self {
        let mut phis: HashMap<Value, Vec<Value>> = HashMap::new();
        let mut insts: HashMap<Value, Vec<Site>> = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for &arg in &phi.args {
                    phis.entry(arg).or_default().push(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.reads {
                    let list = insts.entry(v).or_default();
                    if list.last() != Some(&(b, i)) {
                        list.push((b, i));
                    }
                }
            }
        }
        Self { phis, insts }
    }
}

impl Lower<'_> {
    /// Whether `inst` is a non-d16 `image_load`/`image_load_mip` whose loaded
    /// channels are consumed exclusively as integer values.
    pub(super) fn image_load_read_as_int(&self, inst: &Inst) -> bool {
        let Fields::Image {
            data: Operand::Vector { reg, .. },
            dmask,
            d16,
            ..
        } = &inst.fields
        else {
            return false;
        };
        if *d16 || !matches!(inst.name(), "image_load" | "image_load_mip") {
            return false;
        }
        let count = dmask.count_ones() as u8;
        if count == 0 {
            return false;
        }
        self.vgpr_results_read_as_int(inst, *reg, count)
    }

    /// Whether `inst` is a non-d16 typed `buffer_load_format_*` whose loaded
    /// channels are consumed exclusively as integer values.
    pub(super) fn buffer_load_read_as_int(&self, inst: &Inst, count: u32) -> bool {
        let Fields::Buffer {
            data: Some(Operand::Vector { reg, .. }),
            ..
        } = &inst.fields
        else {
            return false;
        };
        if count == 0 {
            return false;
        }
        self.vgpr_results_read_as_int(inst, *reg, count as u8)
    }

    fn vgpr_results_read_as_int(&self, inst: &Inst, reg: u8, count: u8) -> bool {
        let p = self.x.p;
        let r = self.value_readers.get_or_init(|| ValueReaders::of(p));
        let mut seen = HashSet::new();
        let mut work = Vec::new();
        for k in 0..count {
            if let Some(v) = inst.write(Reg::V(reg + k))
                && seen.insert(v)
            {
                work.push(v);
            }
        }
        if work.is_empty() {
            return false;
        }
        let mut saw_int = false;
        while let Some(val) = work.pop() {
            for &phi in r.phis.get(&val).into_iter().flatten() {
                if seen.insert(phi) {
                    work.push(phi);
                }
            }
            for &(b, i) in r.insts.get(&val).into_iter().flatten() {
                let u = &p.blocks[b].insts[i];
                let operands = crate::ir::operand_reads(p, u);
                let regs: Vec<Reg> = u
                    .reads
                    .iter()
                    .filter(|rd| rd.1 == val && operands.contains(&rd.0))
                    .map(|rd| rd.0)
                    .collect();
                if regs.is_empty() {
                    continue;
                }
                if is_type_neutral_passthrough(u, &regs) {
                    for &(wr, w) in &u.writes {
                        if matches!(wr, Reg::V(_) | Reg::S(_)) && seen.insert(w) {
                            work.push(w);
                        }
                    }
                    continue;
                }
                if is_int_only_consumer(u, &regs) {
                    saw_int = true;
                    continue;
                }
                return false;
            }
        }
        saw_int
    }
}

pub(super) fn operand_has_reg(op: Operand, r: Reg) -> bool {
    match (op, r) {
        (Operand::Vector { reg, dwords }, Reg::V(v)) => {
            v >= reg && v < reg.saturating_add(dwords)
        }
        (Operand::Scalar { code, dwords }, Reg::S(s)) => {
            s >= code && s < code.saturating_add(dwords)
        }
        _ => false,
    }
}

/// Whether `u` copies, selects, or applies type-neutral bitwise/lane-shuffle
/// ops to `regs` without implying either float or integer interpretation on its
/// own.
fn is_type_neutral_passthrough(u: &Inst, regs: &[Reg]) -> bool {
    let name = u.name();
    match &u.fields {
        Fields::Valu(v) => {
            if v.abs != 0 || v.neg != 0 || v.neg_hi != 0 || v.clamp || v.omod != 0 {
                return false;
            }
            if matches!(
                name,
                "v_readlane_b32" | "v_permlane16_b32" | "v_permlanex16_b32"
            ) {
                return v.src.first().is_some_and(|&s0| {
                    regs.iter().all(|&r| operand_has_reg(s0, r))
                }) && !v.src.iter().skip(1).any(|&s| {
                    regs.iter().any(|&r| operand_has_reg(s, r))
                });
            }
            matches!(
                name,
                "v_mov_b32"
                    | "v_cndmask_b32"
                    | "v_readfirstlane_b32"
                    | "v_and_b32"
                    | "v_or_b32"
                    | "v_xor_b32"
                    | "v_not_b32"
                    | "v_or3_b32"
                    | "v_xor3_b32"
                    | "v_and_or_b32"
                    | "v_bfi_b32"
            )
        }
        Fields::Sop { .. } => matches!(
            name,
            "s_mov_b32"
                | "s_cmov_b32"
                | "s_cselect_b32"
                | "s_and_b32"
                | "s_andn2_b32"
                | "s_or_b32"
                | "s_orn2_b32"
                | "s_xor_b32"
                | "s_xnor_b32"
                | "s_nand_b32"
                | "s_nor_b32"
                | "s_not_b32"
        ),
        Fields::Ds { addr, data, .. } => {
            matches!(name, "ds_swizzle_b32" | "ds_bpermute_b32")
                && regs.iter().all(|&r| {
                    data.iter().any(|&d| operand_has_reg(d, r))
                        && !addr.is_some_and(|a| operand_has_reg(a, r))
                })
        }
        _ => false,
    }
}

/// Whether `u` consumes `regs` unambiguously as integer data (integer ALU,
/// integer compare/convert, bit shift/extract, or memory address/coordinate).
fn is_int_only_consumer(u: &Inst, regs: &[Reg]) -> bool {
    let name = u.name();
    match &u.fields {
        Fields::Valu(v) => {
            if v.abs != 0 || v.neg != 0 || v.neg_hi != 0 || v.clamp || v.omod != 0 {
                return false;
            }
            if matches!(
                name,
                "v_readlane_b32" | "v_permlane16_b32" | "v_permlanex16_b32"
            ) {
                return v.src.iter().skip(1).any(|&s| {
                    regs.iter().all(|&r| operand_has_reg(s, r))
                }) && !v.src.first().is_some_and(|&s0| {
                    regs.iter().any(|&r| operand_has_reg(s0, r))
                });
            }
            const INT_SUFFIXES: &[&str] = &[
                "_u32", "_i32", "_u16", "_i16", "_u24", "_i24", "_u8", "_i8", "_u64", "_i64",
                "_ubyte0", "_ubyte1", "_ubyte2", "_ubyte3",
            ];
            if INT_SUFFIXES.iter().any(|s| name.ends_with(s)) {
                return true;
            }
            matches!(
                name,
                "v_lshlrev_b32"
                    | "v_lshlrev_b16"
                    | "v_lshlrev_b64"
                    | "v_lshrrev_b32"
                    | "v_lshrrev_b16"
                    | "v_lshrrev_b64"
                    | "v_lshl_or_b32"
                    | "v_bfm_b32"
                    | "v_bfrev_b32"
                    | "v_ffbl_b32"
                    | "v_bcnt_u32_b32"
                    | "v_alignbit_b32"
                    | "v_alignbyte_b32"
                    | "v_perm_b32"
            )
        }
        Fields::Sop { .. } => {
            const SOP_INT_SUFFIXES: &[&str] = &["_u32", "_i32", "_u64", "_i64"];
            if SOP_INT_SUFFIXES.iter().any(|s| name.ends_with(s)) {
                return true;
            }
            matches!(
                name,
                "s_lshl_b32"
                    | "s_lshr_b32"
                    | "s_lshl_b64"
                    | "s_lshr_b64"
                    | "s_bitcmp0_b32"
                    | "s_bitcmp1_b32"
                    | "s_bitset0_b32"
                    | "s_bitset1_b32"
                    | "s_ff0_i32_b32"
                    | "s_ff1_i32_b32"
                    | "s_bcnt0_i32_b32"
                    | "s_bcnt1_i32_b32"
                    | "s_flbit_i32_b32"
            )
        }
        Fields::Image {
            addr,
            data,
            rsrc,
            sampler,
            ..
        } => {
            (matches!(name, "image_load" | "image_load_mip" | "image_store")
                || name.starts_with("image_atomic_"))
                && regs.iter().all(|&r| {
                    addr.iter().any(|&a| operand_has_reg(a, r))
                        && !operand_has_reg(*data, r)
                        && !operand_has_reg(*rsrc, r)
                        && !sampler.is_some_and(|s| operand_has_reg(s, r))
                })
        }
        Fields::Buffer {
            addr,
            soffset,
            data,
            rsrc,
            ..
        } => regs.iter().all(|&r| {
            (operand_has_reg(*addr, r) || operand_has_reg(*soffset, r))
                && !data.is_some_and(|d| operand_has_reg(d, r))
                && !operand_has_reg(*rsrc, r)
        }),
        Fields::Ds { addr, data, .. } => regs.iter().all(|&r| {
            addr.is_some_and(|a| operand_has_reg(a, r))
                && !data.iter().any(|&d| operand_has_reg(d, r))
        }),
        Fields::Smem {
            soffset,
            base,
            data,
            ..
        } => regs.iter().all(|&r| {
            operand_has_reg(*soffset, r)
                && !operand_has_reg(*base, r)
                && !data.is_some_and(|d| operand_has_reg(d, r))
        }),
        Fields::Flat {
            addr,
            saddr,
            data,
            ..
        } => regs.iter().all(|&r| {
            (addr.is_some_and(|a| operand_has_reg(a, r))
                || saddr.is_some_and(|s| operand_has_reg(s, r)))
                && !data.is_some_and(|d| operand_has_reg(d, r))
        }),
        _ => false,
    }
}

#[cfg(test)]
mod int_image_load_tests {
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }

    const fn s_load_dwordx8(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }

    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
        (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        [
            0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
            (src2 as u32 & 0x1FF) << 18 | (src1 as u32 & 0x1FF) << 9 | (src0 as u32 & 0x1FF),
        ]
    }

    const fn s_cmp_eq_u32(src0: u8, src1: u8) -> u32 {
        0xBF00_0000 | 0x06 << 16 | (src1 as u32) << 8 | src0 as u32
    }

    const fn s_cbranch_scc0(rel_dwords: i16) -> u32 {
        0xBF80_0000 | 0x04 << 16 | (rel_dwords as u16) as u32
    }

    const fn image_load_2d(vdata: u8, vaddr: u8, srsrc: u8, dmask: u8) -> [u32; 2] {
        [
            0x3C << 26 | (dmask as u32 & 0xF) << 8 | 1 << 3,
            ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    const fn image_load_mip_2d(vdata: u8, vaddr: u8, srsrc: u8, dmask: u8) -> [u32; 2] {
        [
            0x3C << 26 | 1 << 18 | (dmask as u32 & 0xF) << 8 | 1 << 3,
            ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    const fn buffer_load_format_x(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
        // MUBUF op 0 (buffer_load_format_x) with idxen=1.
        [
            0x38 << 26 | 1 << 13,
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    fn emit_image_load_cs_with(load: [u32; 2], body: &[u32]) -> Vec<u8> {
        let mut words = vec![s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(&s_load_dwordx8(16, 6));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, i as u16));
        }
        words.extend_from_slice(&load);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 6,
                    slot: 2,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 6,
                    slot: 2,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 7 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let stage_io = io::raise(&p, &native).expect("io::raise");
        let lowered = super::super::lower(&super::super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        lowered.dxil
    }

    fn emit_image_load_cs(body: &[u32]) -> Vec<u8> {
        emit_image_load_cs_with(image_load_2d(5, 1, 16, 1), body)
    }

    fn emit_typed_buffer_load_cs(body: &[u32]) -> Vec<u8> {
        let mut words = vec![s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(&s_load_dwordx4(16, 6));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, i as u16));
        }
        words.extend_from_slice(&buffer_load_format_x(5, 1, 16));
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 6,
                    slot: 2,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 6,
                    slot: 2,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 7 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let stage_io = io::raise(&p, &native).expect("io::raise");
        let lowered = super::super::lower(&super::super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        lowered.dxil
    }

    /// Calls `record` with the enclosing block's id, the code and the operands of
    /// every record of a DXIL bitcode stream produced by `emit::bitcode::Module`
    /// (unabbreviated LLVM 3.7 records).
    fn dxil_records(dxil: &[u8], mut record: impl FnMut(Option<u64>, u64, &[u64])) {
        let start = dxil
            .windows(4)
            .position(|w| w == b"BC\xc0\xde")
            .expect("BC magic in DXIL");
        let bc = &dxil[start + 4..];
        struct Bits<'a> {
            data: &'a [u8],
            pos: usize,
        }
        impl Bits<'_> {
            fn read(&mut self, n: usize) -> u64 {
                let mut v = 0u64;
                for i in 0..n {
                    let byte = self.data[self.pos / 8];
                    let bit = (byte >> (self.pos % 8)) & 1;
                    v |= u64::from(bit) << i;
                    self.pos += 1;
                }
                v
            }
            fn vbr(&mut self, width: usize) -> u64 {
                let mask = (1u64 << (width - 1)) - 1;
                let mut v = 0u64;
                let mut shift = 0;
                loop {
                    let chunk = self.read(width);
                    v |= (chunk & mask) << shift;
                    if chunk >> (width - 1) == 0 {
                        return v;
                    }
                    shift += width - 1;
                }
            }
            fn align32(&mut self) {
                let rem = self.pos % 32;
                if rem != 0 {
                    self.pos += 32 - rem;
                }
            }
        }
        let mut b = Bits { data: bc, pos: 0 };
        let mut stack: Vec<(u64, usize)> = Vec::new();
        while b.pos + 2 <= bc.len() * 8 {
            let width = stack.last().map_or(2, |s| s.1);
            let abbrev = b.read(width);
            match abbrev {
                0 => {
                    b.align32();
                    if stack.pop().is_none() {
                        break;
                    }
                }
                1 => {
                    let id = b.vbr(8);
                    let new_width = b.vbr(4) as usize;
                    b.align32();
                    let _len_words = b.read(32);
                    stack.push((id, new_width));
                }
                3 => {
                    let code = b.vbr(6);
                    let n = b.vbr(6) as usize;
                    let mut ops = Vec::with_capacity(n);
                    for _ in 0..n {
                        ops.push(b.vbr(6));
                    }
                    record(stack.last().map(|s| s.0), code, &ops);
                }
                _ => break,
            }
        }
    }

    /// Extract symbol and named-struct strings from a DXIL bitcode stream
    /// ([`dxil_records`]).
    fn dxil_names(dxil: &[u8]) -> Vec<String> {
        let mut names = Vec::new();
        dxil_records(dxil, |blk, code, ops| {
            if blk == Some(14) && code == 1 && ops.len() > 1 {
                let s: String = ops[1..].iter().map(|&c| c as u8 as char).collect();
                names.push(s);
            } else if blk == Some(17) && code == 19 && !ops.is_empty() {
                let s: String = ops.iter().map(|&c| c as u8 as char).collect();
                names.push(s);
            }
        });
        names
    }

    /// The `and` instructions of the emitted function.
    fn dxil_ands(dxil: &[u8]) -> usize {
        let mut ands = 0;
        dxil_records(dxil, |blk, code, ops| {
            // FUNCTION_BLOCK INST_BINOP: [lhs, rhs, opcode(, flags)], opcode 10 = and
            if blk == Some(12) && code == 2 && ops.get(2) == Some(&10) {
                ands += 1;
            }
        });
        ands
    }

    /// A pixel program that writes its lane's own number to its target, as a
    /// console wave of 32 or of 64 lanes: the count of all lanes below this one
    /// in the wave's low half (`lo`), in its high half (`hi`), or in both, which
    /// is how the number of a lane of a 64-lane wave is taken.
    fn emit_lane_number_ps(wave64: bool, lo: bool, hi: bool) -> Vec<u8> {
        let mut words = Vec::new();
        if lo {
            words.extend_from_slice(&vop3(0x365, 4, 193, 128, 128));
        }
        if hi {
            words.extend_from_slice(&vop3(0x366, 4, 193, if lo { 256 + 4 } else { 128 }, 128));
        }
        words.extend_from_slice(&[vop1(0x006, 4, 256 + 4), 0xF800_180F, 0x0404_0404, S_ENDPGM]);
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                patches: Vec::new(),
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let stage_io = io::raise(&p, &native).expect("io::raise");
        let target = super::super::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let lowered = super::super::lower(&super::super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: Vec::new(),
            outputs: vec![target],
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        lowered.dxil
    }

    #[test]
    fn wave32_pixel_lane_number_stays_in_the_console_wave() {
        let check = |lo, hi, label| {
            let w32_dxil = emit_lane_number_ps(false, lo, hi);
            let w32_unmasked = super::super::super::shader::test_hooks::UNMASKED_LANE_USES.get();
            let w64_dxil = emit_lane_number_ps(true, lo, hi);
            let w64_unmasked = super::super::super::shader::test_hooks::UNMASKED_LANE_USES.get();
            assert_eq!(
                w32_unmasked, 0,
                "{label}: wave32 must mask every waveGetLaneIndex use with & 31"
            );
            assert!(
                w64_unmasked > 0,
                "{label}: wave64 should keep unmasked waveGetLaneIndex uses"
            );
            (dxil_ands(&w32_dxil), dxil_ands(&w64_dxil))
        };
        // Low half alone: `bitcode::fold` collapses `(lane & 31) & 31` into a single `& 31`,
        // while `w32_unmasked == 0` verifies `icmp uge` uses the masked lane.
        let _ = check(true, false, "low half");
        // High half alone: one extra `and` for the masked lane before `below = select(...)`.
        let (w32_hi, w64_hi) = check(false, true, "high half");
        assert_eq!(w32_hi, w64_hi + 1, "`and`s, high half: wave32 {w32_hi}, wave64 {w64_hi}");
        // Low + high pair: both share the single masked lane.
        let _ = check(true, true, "lo+hi pair");
    }

    #[test]
    fn int_image_load_emits_texture_load_i32() {
        // v_cvt_f32_u32 v0, v5
        let names = dxil_names(&emit_image_load_cs(&[vop1(0x006, 0, 256 + 5)]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(names.iter().any(|n| n == "dx.types.ResRet.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn int_image_load_signed_cvt_emits_texture_load_i32() {
        // v_cvt_f32_i32 v0, v5
        let names = dxil_names(&emit_image_load_cs(&[vop1(0x005, 0, 256 + 5)]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn int_image_load_mip_emits_texture_load_i32() {
        // image_load_mip v5, v[1:3], s[16:23] dmask:0x1; v_cvt_f32_u32 v0, v5
        let names = dxil_names(&emit_image_load_cs_with(
            image_load_mip_2d(5, 1, 16, 1),
            &[vop1(0x006, 0, 256 + 5)],
        ));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn int_image_load_sparse_dmask_emits_texture_load_i32() {
        // image_load v[5:6], v[1:2], s[16:23] dmask:0xA (G, A); v_add_nc_u32 v0, v5, v6
        let names = dxil_names(&emit_image_load_cs_with(
            image_load_2d(5, 1, 16, 0xA),
            &[vop2(0x25, 0, 6, 256 + 5)],
        ));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn int_image_load_through_bitwise_mask_emits_texture_load_i32() {
        // v_and_b32 v6, 0xff, v5 (literal); v_cvt_f32_u32 v0, v6
        let names = dxil_names(&emit_image_load_cs(&[
            vop2(0x1b, 6, 5, 255),
            0xff,
            vop1(0x006, 0, 256 + 6),
        ]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn int_image_load_through_permlanex16_wave_or_emits_texture_load_i32() {
        let mut body = vec![vop2(0x1c, 6, 3, 256 + 5)];
        body.extend_from_slice(&vop3(0x378, 7, 256 + 6, 128, 128));
        body.push(vop2(0x1c, 6, 6, 256 + 7));
        body.extend_from_slice(&vop3(0x360, 2, 256 + 6, 128, 0));
        body.push(s_cmp_eq_u32(2, 128));
        body.push(vop1(0x006, 0, 2));
        let names = dxil_names(&emit_image_load_cs(&body));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn int_image_load_through_branch_phi_emits_texture_load_i32() {
        let names = dxil_names(&emit_image_load_cs(&[
            s_cmp_eq_u32(0, 128),
            s_cbranch_scc0(1),
            vop1(0x001, 5, 256 + 3),
            vop1(0x006, 0, 256 + 5),
        ]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn float_image_load_stays_texture_load_f32() {
        // v_add_f32 v0, v5, v3
        let names = dxil_names(&emit_image_load_cs(&[vop2(0x03, 0, 3, 256 + 5)]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
    }

    #[test]
    fn float_abs_bit_hack_stays_texture_load_f32() {
        // v_and_b32 v6, 0x7fffffff, v5; v_add_f32 v0, v6, v3
        let names = dxil_names(&emit_image_load_cs(&[
            vop2(0x1b, 6, 5, 255),
            0x7fff_ffff,
            vop2(0x03, 0, 3, 256 + 6),
        ]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
    }

    #[test]
    fn float_bfi_and_or_sign_ops_stay_texture_load_f32() {
        let mut bfi_body = Vec::new();
        bfi_body.extend_from_slice(&vop3(0x14a, 6, 255, 256 + 5, 256 + 3));
        bfi_body.push(0x7fff_ffff);
        bfi_body.push(vop2(0x03, 0, 4, 256 + 6));
        let names = dxil_names(&emit_image_load_cs(&bfi_body));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");

        let mut and_or_body = Vec::new();
        and_or_body.extend_from_slice(&vop3(0x371, 6, 256 + 5, 255, 256 + 3));
        and_or_body.push(0x7fff_ffff);
        and_or_body.push(vop2(0x03, 0, 4, 256 + 6));
        let names = dxil_names(&emit_image_load_cs(&and_or_body));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
    }

    #[test]
    fn mixed_shift_and_float_stays_texture_load_f32() {
        // v_lshrrev_b32 v6, 16, v5; v_add_f32 v0, v5, v6
        let names = dxil_names(&emit_image_load_cs(&[
            vop2(0x16, 6, 5, 128 + 16),
            vop2(0x03, 0, 6, 256 + 5),
        ]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
    }

    #[test]
    fn int_typed_buffer_load_emits_buffer_load_i32() {
        // v_readfirstlane_b32 s2, v5; s_cmp_eq_u32 s2, -1; v_mov_b32 v6, s2; v_lshlrev_b32 v0, 4, v6
        let names = dxil_names(&emit_typed_buffer_load_cs(&[
            vop1(0x002, 2, 256 + 5),
            s_cmp_eq_u32(2, 193),
            vop1(0x001, 6, 2),
            vop2(0x1a, 0, 6, 128 + 4),
        ]));
        assert!(names.iter().any(|n| n == "dx.op.bufferLoad.i32"), "{names:?}");
        assert!(names.iter().any(|n| n == "dx.types.ResRet.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.bufferLoad.f32"), "{names:?}");

        // Branch phi + shift + low-16 mask + integer sub
        let names = dxil_names(&emit_typed_buffer_load_cs(&[
            s_cmp_eq_u32(0, 128),
            s_cbranch_scc0(1),
            vop1(0x001, 5, 193),
            vop2(0x16, 6, 5, 128 + 16),
            vop2(0x1b, 7, 5, 255),
            0xffff,
            vop2(0x25, 0, 7, 256 + 6),
        ]));
        assert!(names.iter().any(|n| n == "dx.op.bufferLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.bufferLoad.f32"), "{names:?}");
    }

    #[test]
    fn float_typed_buffer_load_stays_buffer_load_f32() {
        // v_add_f32 v0, v5, v3
        let names = dxil_names(&emit_typed_buffer_load_cs(&[vop2(0x03, 0, 3, 256 + 5)]));
        assert!(names.iter().any(|n| n == "dx.op.bufferLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.bufferLoad.i32"), "{names:?}");

        // Float abs bit-hack: v_and_b32 v6, 0x7fffffff, v5; v_add_f32 v0, v6, v3
        let names = dxil_names(&emit_typed_buffer_load_cs(&[
            vop2(0x1b, 6, 5, 255),
            0x7fff_ffff,
            vop2(0x03, 0, 3, 256 + 6),
        ]));
        assert!(names.iter().any(|n| n == "dx.op.bufferLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.bufferLoad.i32"), "{names:?}");
    }
}
