//! Unit tests for descriptor join widening/fallback (`#1347`) and heap-picked
//! 32-bit integer buffer atomics (`#1006`).

use super::{HostShader, lower};
use crate::dxbc::Container;
use crate::native::{
    ComputeIo, HwStage, MeshIo, NativeProgram, ResourceType, RootParam, RootType, StageIo,
    UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const S_BARRIER: u32 = 0xBF8A_0000;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

const fn s_load_dwordx4_at(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        (soffset as u32) << 25,
    ]
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn sgpr(n: u8) -> u16 {
    n as u16
}

const fn mubuf(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26
            | (op as u32 >> 7 & 1) << 25
            | (op as u32 & 0x7F) << 18
            | (idxen as u32) << 13
            | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    mubuf(0x1C, vdata, 0, srsrc, false, byte_off)
}

const fn buffer_atomic(
    op: u8,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    idxen: bool,
    glc: bool,
) -> [u32; 2] {
    let [w0, w1] = mubuf(op, vdata, vaddr, srsrc, idxen, 0);
    [w0 | (glc as u32) << 14, w1]
}

const fn v_cmp_eq_v0(k: u32) -> u32 {
    0x7C00_0000 | 0xC2 << 17 | (128 + k)
}

const fn s_and_saveexec_vcc(sdst: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x3C << 8 | VCC_LO
}

const fn s_or_exec(s: u32) -> u32 {
    0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
}

const fn s_cbranch_execz(skip: u32) -> u32 {
    0xBF80_0000 | 8 << 16 | skip
}

const fn s_and_saveexec_vcc64(sdst: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x24 << 8 | VCC_LO
}

const fn s_or_exec64(s: u32) -> u32 {
    0x8000_0000 | 0x11 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
}

fn build_cs(body: &[u32], heap: bool) -> HostShader {
    build_cs_with(body, heap, [1, 1, 1], false, false)
}

fn build_cs_with(
    body: &[u32],
    heap: bool,
    threads: [u32; 3],
    wave64: bool,
    emitted: bool,
) -> HostShader {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    for i in 0..4u8 {
        words.push(vop1(0x001, i + 1, sgpr(i)));
    }
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);
    let mut native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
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
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    if heap {
        native.layout.push(RootParam {
            root: RootType::ResourceHeap,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 6,
            slot: 2,
        });
        native.io = StageIo::Cs(ComputeIo {
            rsrc2: 8 << 1,
            threads,
        });
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    if emitted {
        let c = Container {
            digest: [0; 16],
            version: (0, 0),
            parts: Vec::new(),
        };
        return super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
    }
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
    HostShader {
        stage: HwStage::Cs,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: Vec::new(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views,
        kept_per_lane: None,
    }
}

fn translated(
    body: &[u32],
    threads: u32,
    wave64: bool,
    host_wave32: bool,
) -> (Vec<(bool, bool)>, usize) {
    super::shader::test_hooks::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
    super::WIDENED.set(0);
    let was = lower::TEST_HOST_WAVE.replace(Some(if host_wave32 { 32 } else { 64 }));
    build_cs_with(body, false, [threads, 1, 1], wave64, true);
    lower::TEST_HOST_WAVE.set(was);
    let handles = super::shader::test_hooks::HEAP_HANDLES.with(|h| h.take());
    assert!(!handles.is_empty(), "no heap handle made");
    (handles, super::WIDENED.get())
}

fn handles_of(body: &[u32]) -> (Vec<(bool, bool)>, usize) {
    translated(body, 32, false, false)
}

fn all_uniform(handles: &[(bool, bool)]) -> bool {
    handles.iter().all(|&(_, nonuniform)| !nonuniform)
}

fn all_non_uniform(handles: &[(bool, bool)]) -> bool {
    handles.iter().all(|&(_, nonuniform)| nonuniform)
}

fn per_lane_skip() -> Vec<u32> {
    let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
    body.extend_from_slice(&s_load_dwordx4(8, 4));
    body.push(s_or_exec(20));
    body
}

fn per_lane_skip64() -> Vec<u32> {
    let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(2)];
    body.extend_from_slice(&s_load_dwordx4(8, 4));
    body.push(s_or_exec64(20));
    body
}

#[test]
fn a_descriptor_joined_from_two_edges_after_a_per_lane_skip_takes_the_skip_wave_wide() {
    let (handles, widened) = handles_of(&per_lane_skip());
    assert_eq!(widened, 1, "{handles:?}");
    assert!(all_uniform(&handles), "{handles:?}");
}

#[test]
fn a_descriptor_joined_after_nested_per_lane_skips_takes_both_wave_wide() {
    let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(8)];
    body.extend_from_slice(&s_load_dwordx4(8, 4));
    body.extend([v_cmp_eq_v0(1), s_and_saveexec_vcc(21), s_cbranch_execz(2)]);
    body.extend_from_slice(&s_load_dwordx4(8, 4));
    body.extend([s_or_exec(21), s_or_exec(20)]);
    let (handles, widened) = handles_of(&body);
    assert_eq!(widened, 2, "{handles:?}");
    assert!(all_uniform(&handles), "{handles:?}");
}

#[test]
fn a_wave32_join_on_a_wave32_host_takes_the_skip_wave_wide() {
    let (handles, widened) = translated(&per_lane_skip(), 32, false, true);
    assert_eq!(widened, 1, "{handles:?}");
    assert!(all_uniform(&handles), "{handles:?}");
}

#[test]
fn a_wave64_join_on_a_wave64_host_takes_the_skip_wave_wide() {
    let (handles, widened) = translated(&per_lane_skip64(), 64, true, false);
    assert_eq!(widened, 1, "{handles:?}");
    assert!(all_uniform(&handles), "{handles:?}");
}

#[test]
fn a_join_in_a_group_of_several_waves_falls_back_to_non_uniform() {
    for (body, threads, wave64, host_wave32) in [
        (per_lane_skip(), 128, false, true),
        (per_lane_skip(), 128, false, false),
        (per_lane_skip64(), 128, true, false),
    ] {
        let (handles, widened) = translated(&body, threads, wave64, host_wave32);
        let case = format!("{threads} threads, wave64 {wave64}, wave32 host {host_wave32}");
        assert_eq!(widened, 0, "{case}: {handles:?}");
        assert!(all_non_uniform(&handles), "{case}: {handles:?}");
    }
}

#[test]
fn a_join_after_a_skip_holding_a_group_barrier_in_several_waves_falls_back_to_non_uniform() {
    let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
    body.extend_from_slice(&s_load_dwordx4(8, 4));
    body.extend([S_BARRIER, s_or_exec(20)]);
    for host_wave32 in [true, false] {
        let (handles, widened) = translated(&body, 128, false, host_wave32);
        assert_eq!(widened, 0, "wave32 host {host_wave32}: {handles:?}");
        assert!(
            all_non_uniform(&handles),
            "wave32 host {host_wave32}: {handles:?}"
        );
    }
}

#[test]
fn a_panic_inside_with_split_joins_restores_the_setting_before() {
    let caught =
        std::panic::catch_unwind(|| lower::with_split_joins(|| panic!("a lowering that panics")));
    assert!(caught.is_err());
    let (handles, widened) = handles_of(&per_lane_skip());
    assert_eq!(widened, 1, "{handles:?}");
    assert!(all_uniform(&handles), "{handles:?}");
    lower::with_split_joins(|| {
        let caught = std::panic::catch_unwind(|| {
            lower::with_split_joins(|| panic!("a lowering that panics"))
        });
        assert!(caught.is_err());
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_non_uniform(&handles), "{handles:?}");
    });
}

fn mesh_handles_of(body: &[u32]) -> Vec<(bool, bool)> {
    let mut words = vec![s_mov_b32(9, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(12, 8));
    // v_mbcnt_lo_u32_b32 v0, -1, 0
    words.extend([0xD765_0000, 193 | 128 << 9]);
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 12, 0));
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl: 0,
            threads: 32,
            max_vertices: 3,
            max_primitives: 1,
            topology: 2,
            lds_bytes: 0,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        parts: Vec::new(),
    };
    super::shader::test_hooks::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
    super::WIDENED.set(0);
    let shader = super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
    assert_eq!(shader.stage, HwStage::Ms);
    assert_eq!(super::WIDENED.get(), 0, "a mesh program is not widened");
    let handles = super::shader::test_hooks::HEAP_HANDLES.with(|h| h.take());
    assert!(!handles.is_empty(), "no heap handle made");
    handles
}

#[test]
fn a_descriptor_joined_after_a_per_lane_skip_in_a_mesh_program_is_non_uniform() {
    let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
    body.extend_from_slice(&s_load_dwordx4(12, 8));
    body.push(s_or_exec(20));
    let handles = mesh_handles_of(&body);
    assert!(all_non_uniform(&handles), "{handles:?}");
}

#[test]
fn a_descriptor_loaded_once_in_a_mesh_program_is_uniform() {
    let handles = mesh_handles_of(&[]);
    assert!(all_uniform(&handles), "{handles:?}");
}

#[test]
fn a_wave64_join_split_across_wave32_halves_falls_back_to_non_uniform() {
    for threads in [64, 128] {
        let (handles, widened) = translated(&per_lane_skip64(), threads, true, true);
        assert_eq!(widened, 0, "{threads} threads: {handles:?}");
        assert!(all_non_uniform(&handles), "{threads} threads: {handles:?}");
    }
}

#[test]
fn a_descriptor_joined_after_a_skip_left_per_lane_falls_back_to_non_uniform() {
    let (handles, widened) = lower::with_split_joins(|| handles_of(&per_lane_skip()));
    assert_eq!(widened, 0, "{handles:?}");
    assert!(all_non_uniform(&handles), "{handles:?}");
}

#[test]
fn a_descriptor_joined_after_a_scalar_branch_stays_uniform() {
    let mut body = vec![
        // s_cmp_eq_u32 s0, 0
        0xBF00_0000 | 0x06 << 16 | 128 << 8,
        // s_cbranch_scc0 over the load
        0xBF80_0000 | 4 << 16 | 2,
    ];
    body.extend_from_slice(&s_load_dwordx4(8, 4));
    let (handles, widened) = handles_of(&body);
    assert_eq!(widened, 0, "{handles:?}");
    assert!(all_uniform(&handles), "{handles:?}");
}

#[test]
fn a_descriptor_joined_beside_another_escaping_scalar_is_uniform_once_the_skip_is_the_waves() {
    let mut body = vec![
        s_mov_b32(12, 128),
        v_cmp_eq_v0(0),
        s_and_saveexec_vcc(20),
        s_cbranch_execz(3),
    ];
    body.extend_from_slice(&s_load_dwordx4(8, 4));
    body.extend([s_mov_b32(12, 133), s_or_exec(20), vop1(0x001, 0, sgpr(12))]);
    let (handles, widened) = handles_of(&body);
    assert_eq!(widened, 1, "{handles:?}");
    assert!(all_uniform(&handles), "{handles:?}");
}

#[test]
fn a_descriptor_joined_after_an_execnz_skip_is_uniform_once_the_skip_is_the_waves() {
    let mut body = vec![
        v_cmp_eq_v0(0),
        s_and_saveexec_vcc(20),
        0xBF80_0000 | 9 << 16 | 2,
    ];
    body.extend_from_slice(&s_load_dwordx4(8, 4));
    body.push(s_or_exec(20));
    let (handles, widened) = handles_of(&body);
    assert_eq!(widened, 1, "{handles:?}");
    assert!(all_uniform(&handles), "{handles:?}");
}

fn atomic_ops(op: u8, heap: bool) -> Vec<String> {
    let mut body = vec![
        s_mov_b32(7, 0x80),
        vop1(0x001, 5, 129),
        vop1(0x001, 0, 135),
        vop1(0x001, 1, 131),
    ];
    let srsrc = if heap {
        body.extend(s_load_dwordx4_at(12, 6, 3));
        12
    } else {
        8
    };
    body.extend(buffer_atomic(op, 0, 5, srsrc, heap, true));
    let (_, ops) = super::shader::test_hooks::recording(|| build_cs(&body, heap));
    ops
}

fn after<'a>(ops: &'a [String], handle: &str) -> Vec<&'a str> {
    let at = ops
        .iter()
        .position(|o| o == handle)
        .unwrap_or_else(|| panic!("no {handle} in {ops:?}"));
    ops[at + 1..].iter().map(String::as_str).collect()
}

#[test]
fn heap_atomics_go_typed_through_integer_views_and_raw_elsewhere() {
    for (op, name) in [
        (0x32, "atomicBinOp.i32"),
        (0x31, "atomicCompareExchange.i32"),
    ] {
        let ops = atomic_ops(op, true);
        for handle in ["handle 0x100a 0x105", "handle 0x100a 0x104"] {
            let typed = after(&ops, handle);
            assert_eq!(
                typed.iter().find(|o| o.starts_with("atomic")),
                Some(&name),
                "{handle}: {ops:?}"
            );
        }
        assert_eq!(
            ops.iter().filter(|o| *o == name).count(),
            3,
            "two typed and a raw {name}: {ops:?}"
        );
        assert!(
            ops.iter().any(|o| o == "handle 0x100b 0x0"),
            "the raw handle: {ops:?}"
        );

        let ops = atomic_ops(op, false);
        assert!(
            !ops.iter().any(|o| o.starts_with("handle 0x100a")),
            "no typed handle: {ops:?}"
        );
        assert_eq!(ops.iter().filter(|o| *o == name).count(), 1, "{ops:?}");
    }
}
