//! SM 6.2 native 16-bit floating-point (`half`) lowering and packed-half
//! register caching for scalar (`v_*_f16`) and packed (`v_pk_*_f16`) VALU ops,
//! strict IEEE (`flags = 0`) and gated behind `VICTORY_NATIVE_FP16=1`.

use crate::ir::{Inst, Reg};
use crate::gfx10::{Fields, Operand, Valu};

use super::bitcode::{Attr, Bin, Cast, V, pred};
use super::lower::{Lower, Why, f16_nearest_on, host_rdna, inline_f16};

impl Lower<'_> {
    /// Whether SM 6.2 native 16-bit `half` codegen is active for this shader.
    pub(super) fn native_f16_on(&self) -> bool {
        super::native_fp16() && !f16_nearest_on()
    }

    /// Reinterprets the low 16 bits of an `i32` as a native SM 6.2 `half`.
    pub(super) fn i32_low16_to_half(&mut self, low16: V) -> V {
        let f16t = self.s.f16_ty();
        let i16t = self.s.i16_ty();
        let c = self.cur;
        let bits = self.s.m.cast(c, Cast::Trunc, low16, i16t);
        self.s.m.cast(c, Cast::Bitcast, bits, f16t)
    }

    /// Zero-extends the 16-bit representation of a native `half` into `i32`.
    pub(super) fn half_to_i32_low16(&mut self, h: V) -> V {
        let i16t = self.s.i16_ty();
        let i32t = self.s.t.i32;
        let c = self.cur;
        let bits = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        self.s.m.cast(c, Cast::ZExt, bits, i32t)
    }

    pub(super) fn unary_f16(&mut self, op: u32, x: V) -> V {
        let f16t = self.s.f16_ty();
        self.s.op(self.cur, "unary.f16", Attr::ReadNone, f16t, op, &[x])
    }

    pub(super) fn binary_f16(&mut self, op: u32, a: V, b: V) -> V {
        let f16t = self.s.f16_ty();
        self.s
            .op(self.cur, "binary.f16", Attr::ReadNone, f16t, op, &[a, b])
    }

    /// Native `half` FMax/FMin: single DXIL op on AMD RDNA (`rdna::MAX_MIN`),
    /// with `-0 < +0` ordering preserved on non-RDNA hosts.
    pub(super) fn max_min_f16(&mut self, max: bool, a: V, b: V) -> V {
        let r = self.binary_f16(if max { 35 } else { 36 }, a, b);
        if host_rdna() & super::rdna::MAX_MIN != 0 {
            return r;
        }
        let c = self.cur;
        let i16t = self.s.i16_ty();
        let f16t = self.s.f16_ty();
        let ia = self.s.m.cast(c, Cast::Bitcast, a, i16t);
        let ib = self.s.m.cast(c, Cast::Bitcast, b, i16t);
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let mag = self.s.m.int_const(i16t, 0x7FFF);
        let either = self.s.m.bin(c, Bin::And, either, mag);
        let zero = self.s.m.int_const(i16t, 0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        let pick = if max {
            self.s.m.bin(c, Bin::And, ia, ib)
        } else {
            self.s.m.bin(c, Bin::Or, ia, ib)
        };
        let pick = self.s.m.cast(c, Cast::Bitcast, pick, f16t);
        self.s.m.select(c, zeros, pick, r)
    }

    pub(super) fn fmad_f16(&mut self, a: V, b: V, c: V) -> V {
        let f16t = self.s.f16_ty();
        self.s
            .op(self.cur, "tertiary.f16", Attr::ReadNone, f16t, 46, &[a, b, c])
    }

    /// Bitwise IEEE-754 half NaN test (`(zext(bitcast half -> i16) & 0x7FFF) > 0x7C00`).
    pub(super) fn is_nan_f16(&mut self, h: V) -> V {
        let c = self.cur;
        let bits = self.half_to_i32_low16(h);
        let mask = self.s.m.i32(0x7FFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i32(0x7C00);
        self.s.m.cmp(c, pred::IUGT, abs, inf)
    }

    /// Propagates cached FP16 half-pair (and f32) metadata across a plain `v_mov_b32`.
    pub(super) fn propagate_mov_cache(&mut self, inst: &Inst, v: &Valu, guard: Option<V>) {
        if guard.is_some() || Self::sdwa_dst(inst).is_some() {
            return;
        }
        let src_val = match v.src.first() {
            Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
            Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
            _ => None,
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else { return };
        let Some(new) = inst.write(Reg::V(reg)) else { return };
        if let Some(pair) = src_val.and_then(|val| self.f16_vals.get(&val).copied()) {
            self.f16_vals.insert(new, pair);
        }
        if let Some(fv) = src_val.and_then(|val| self.floats.get(&val).copied()) {
            self.floats.insert(new, fv);
        }
    }

    /// Propagates cached FP16 half-pair metadata across `v_cndmask_b32` by selecting each cached half.
    pub(super) fn propagate_cndmask_f16(&mut self, inst: &Inst, v: &Valu, cond: V, guard: Option<V>) {
        if guard.is_some() || Self::sdwa_dst(inst).is_some() {
            return;
        }
        let src_pair = |idx: usize| -> Option<[Option<V>; 2]> {
            let r = match v.src.get(idx) {
                Some(&Operand::Vector { reg, .. }) => Reg::V(reg),
                Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                _ => return None,
            };
            self.f16_vals.get(&inst.read(r)?).copied()
        };
        let (Some(p0), Some(p1)) = (src_pair(0), src_pair(1)) else { return };
        let Some(Operand::Vector { reg, .. }) = v.dst else { return };
        let Some(new) = inst.write(Reg::V(reg)) else { return };
        let c = self.cur;
        let mut out = [None, None];
        for k in 0..2 {
            if let (Some(h0), Some(h1)) = (p0[k], p1[k]) {
                out[k] = Some(self.s.m.select(c, cond, h1, h0));
            }
        }
        if out[0].is_some() || out[1].is_some() {
            self.f16_vals.insert(new, out);
        }
    }

    /// Stores the f16 result of `v_fma_mixlo_f16` / `v_fma_mixhi_f16` in native `half` and updates
    /// `f16_vals` while preserving the untouched half.
    pub(super) fn write_fma_mix_f16(
        &mut self,
        inst: &Inst,
        reg: u8,
        r: V,
        hi_dst: bool,
        guard: Option<V>,
    ) -> Result<(), Why> {
        let c = self.cur;
        let f16t = self.s.f16_ty();
        let h_val = self.s.m.cast(c, Cast::FpTrunc, r, f16t);
        let h = self.half_to_i32_low16(h_val);
        let old_val = inst.read(Reg::V(reg));
        let old = match old_val {
            Some(o) => self.i32_of(o)?,
            None => self.s.m.i32(0),
        };
        let (keep, shifted) = if hi_dst {
            let k16 = self.s.m.i32(16);
            (0xFFFF, self.s.m.bin(c, Bin::Shl, h, k16))
        } else {
            (0xFFFF_0000, h)
        };
        let keep = self.s.m.i32(keep);
        let old = self.s.m.bin(c, Bin::And, old, keep);
        let x = self.s.m.bin(c, Bin::Or, old, shifted);
        self.write(inst, Reg::V(reg), x, guard);
        if guard.is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            let mut pair = old_val.and_then(|o| self.f16_vals.get(&o).copied()).unwrap_or([None, None]);
            pair[usize::from(hi_dst)] = Some(h_val);
            self.f16_vals.insert(new, pair);
        }
        Ok(())
    }

    /// Extracts half `high` of `op` as a native SM 6.2 `half`, reusing
    /// [`Self::f16_vals`] when available to eliminate pack/unpack round-trips.
    pub(super) fn half_of_operand(&mut self, inst: &Inst, op: &Operand, high: bool) -> Result<V, Why> {
        let reg = match *op {
            Operand::Vector { reg, .. } => Some(Reg::V(reg)),
            Operand::Scalar { code, .. } => Some(Reg::S(code)),
            Operand::Const(c @ 240..=248) => {
                self.s.f16_ty();
                let bits = if high { 0 } else { inline_f16(c) as u16 };
                return Ok(self.s.m.f16(bits));
            }
            _ => None,
        };
        if let Some(r) = reg
            && let Some(val) = inst.read(r)
            && let Some(Some(h)) = self.f16_vals.get(&val).map(|pair| pair[usize::from(high)])
        {
            return Ok(h);
        }
        let x = self.f16_operand(inst, op)?;
        let c = self.cur;
        let low = if high {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        Ok(self.i32_low16_to_half(low))
    }

    /// An f16 source as a native SM 6.2 `half`, with its abs/neg modifiers.
    pub(super) fn half_src_f16(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let mut h = if (k == 0 && self.src0.is_some()) || v.sdwa.is_some() {
            let x = self.half_src(inst, k)?;
            self.i32_low16_to_half(x)
        } else {
            let op = *v.src.get(k).ok_or("a missing operand")?;
            let high = v.opsel >> k & 1 != 0;
            self.half_of_operand(inst, &op, high)?
        };
        if v.abs >> k & 1 != 0 {
            h = self.unary_f16(6, h);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f16(0x8000);
            h = self.s.m.bin(self.cur, Bin::Sub, z, h);
        }
        Ok(h)
    }

    /// Writes a native `half` into the low or high half of `v.dst` and caches it
    /// in `self.f16_vals` (preserving the untouched half when cached).
    pub(super) fn write_half_f16(&mut self, inst: &Inst, h: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let high = v.opsel >> 3 & 1 != 0;
        let old_pair = inst.read(Reg::V(reg)).and_then(|o| self.f16_vals.get(&o).copied());
        let x = self.half_to_i32_low16(h);
        self.write_half(inst, x, guard)?;
        if guard.is_none()
            && v.sdwa.is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            let mut pair = old_pair.unwrap_or([None, None]);
            pair[usize::from(high)] = Some(h);
            self.f16_vals.insert(new, pair);
        }
        Ok(())
    }

    /// Packs two native `half` values `(lo, hi)` into `v.dst` and caches both in
    /// `self.f16_vals` so subsequent FP16 ops consume them without unpacking.
    pub(super) fn write_packed_f16(
        &mut self,
        inst: &Inst,
        lo: V,
        hi: V,
        guard: Option<V>,
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a packed 16-bit result outside a VGPR");
        };
        let c = self.cur;
        let lo_i = self.half_to_i32_low16(lo);
        let hi_i = self.half_to_i32_low16(hi);
        let k16 = self.s.m.i32(16);
        let hi_s = self.s.m.bin(c, Bin::Shl, hi_i, k16);
        let packed = self.s.m.bin(c, Bin::Or, lo_i, hi_s);
        self.write(inst, Reg::V(reg), packed, guard);
        if guard.is_none()
            && v.sdwa.is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.f16_vals.insert(new, [Some(lo), Some(hi)]);
        }
        Ok(())
    }

    /// Native SM 6.2 lowering for `valu16_op` float instructions. Returns
    /// `Ok(true)` if handled, `Ok(false)` to fall back to the f32 path.
    pub(super) fn try_valu16_f16(
        &mut self,
        inst: &Inst,
        name: &str,
        guard: Option<V>,
        float2: &[&str],
        float3: &[&str],
    ) -> Result<bool, Why> {
        if !self.native_f16_on() {
            return Ok(false);
        }
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let finish_f16 = |l: &mut Self, mut h: V| -> Result<bool, Why> {
            match v.omod {
                0 => {}
                k => {
                    let bits: u16 = [0x3C00, 0x4000, 0x4400, 0x3800][usize::from(k)];
                    let kf = l.s.m.f16(bits);
                    h = l.s.m.bin(l.cur, Bin::Mul, h, kf);
                }
            }
            if v.clamp {
                h = l.unary_f16(7, h);
            }
            l.write_half_f16(inst, h, guard)?;
            Ok(true)
        };
        if name == "v_cvt_f16_f32" {
            let mut f = self.fsrc(inst, 0)?;
            match v.omod {
                0 => {}
                k => {
                    let kf = self.s.m.f32([1.0f32, 2.0, 4.0, 0.5][usize::from(k)].to_bits());
                    f = self.s.m.bin(self.cur, Bin::Mul, f, kf);
                }
            }
            if v.clamp {
                f = self.unary(7, f);
            }
            let r = self
                .s
                .op(self.cur, "legacyF32ToF16", Attr::ReadNone, self.s.t.i32, 130, &[f]);
            let h = self.i32_low16_to_half(r);
            self.write_half_f16(inst, h, guard)?;
            return Ok(true);
        }
        if float2.contains(&name) {
            let (a, b) = (self.half_src_f16(inst, 0)?, self.half_src_f16(inst, 1)?);
            let r = match name {
                "v_add_f16" => self.s.m.bin(self.cur, Bin::Add, a, b),
                "v_sub_f16" => self.s.m.bin(self.cur, Bin::Sub, a, b),
                "v_subrev_f16" => self.s.m.bin(self.cur, Bin::Sub, b, a),
                "v_mul_f16" => self.s.m.bin(self.cur, Bin::Mul, a, b),
                "v_max_f16" => self.max_min_f16(true, a, b),
                _ => self.max_min_f16(false, a, b),
            };
            return finish_f16(self, r);
        }
        if float3.contains(&name) && name != "v_med3_f16" {
            let (a, b) = (self.half_src_f16(inst, 0)?, self.half_src_f16(inst, 1)?);
            let acc = if matches!(name, "v_fmac_f16" | "v_mac_f16") {
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let high = v.opsel >> 3 & 1 != 0;
                self.half_of_operand(inst, &Operand::Vector { reg, dwords: 1 }, high)?
            } else {
                self.half_src_f16(inst, 2)?
            };
            let r = match name {
                "v_fma_f16" | "v_fmac_f16" | "v_mad_f16" | "v_mac_f16" => {
                    self.fmad_f16(a, b, acc)
                }
                "v_max3_f16" => {
                    let t = self.max_min_f16(true, a, b);
                    self.max_min_f16(true, t, acc)
                }
                _ => {
                    let t = self.max_min_f16(false, a, b);
                    self.max_min_f16(false, t, acc)
                }
            };
            return finish_f16(self, r);
        }
        if matches!(
            name,
            "v_rcp_f16"
                | "v_sqrt_f16"
                | "v_rsq_f16"
                | "v_log_f16"
                | "v_exp_f16"
                | "v_trunc_f16"
                | "v_floor_f16"
                | "v_ceil_f16"
                | "v_rndne_f16"
        ) {
            let a = self.half_src_f16(inst, 0)?;
            let r = match name {
                "v_rcp_f16" => {
                    let one = self.s.m.f16(0x3C00);
                    self.s.m.bin(self.cur, Bin::SDiv, one, a)
                }
                "v_sqrt_f16" => self.unary_f16(24, a),
                "v_rsq_f16" => self.unary_f16(25, a),
                "v_log_f16" => self.unary_f16(23, a),
                "v_exp_f16" => self.unary_f16(21, a),
                "v_trunc_f16" => self.unary_f16(29, a),
                "v_floor_f16" => self.unary_f16(27, a),
                "v_ceil_f16" => self.unary_f16(28, a),
                _ => self.unary_f16(26, a),
            };
            return finish_f16(self, r);
        }
        Ok(false)
    }

    /// Native SM 6.2 lowering for packed FP16 (`v_pk_*_f16`) instructions.
    pub(super) fn lower_packed16_f16(
        &mut self,
        inst: &Inst,
        op: &str,
        n: usize,
        guard: Option<V>,
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let mut out = Vec::with_capacity(2);
        for high in [false, true] {
            let mut xs = Vec::with_capacity(n);
            for k in 0..n {
                let mut h = if op == "fmac_f16" {
                    if k == 0 && self.src0.is_some() {
                        let x = self.fmac_half(inst, k, high)?;
                        self.i32_low16_to_half(x)
                    } else {
                        let oper = if k == 2 { v.dst } else { v.src.get(k).copied() }
                            .ok_or("a missing operand")?;
                        if matches!(oper, Operand::Const(_) | Operand::Literal(_)) {
                            return Err("a constant operand of v_pk_fmac_f16");
                        }
                        self.half_of_operand(inst, &oper, high)?
                    }
                } else {
                    let oper = *v.src.get(k).ok_or("a missing operand")?;
                    let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
                    self.half_of_operand(inst, &oper, sel)?
                };
                let neg = if high { v.neg_hi } else { v.neg };
                if neg >> k & 1 != 0 {
                    let z = self.s.m.f16(0x8000);
                    h = self.s.m.bin(self.cur, Bin::Sub, z, h);
                }
                xs.push(h);
            }
            let mut r = match op {
                "add_f16" => self.s.m.bin(self.cur, Bin::Add, xs[0], xs[1]),
                "mul_f16" => self.s.m.bin(self.cur, Bin::Mul, xs[0], xs[1]),
                "min_f16" => self.max_min_f16(false, xs[0], xs[1]),
                "max_f16" => self.max_min_f16(true, xs[0], xs[1]),
                _ => self.fmad_f16(xs[0], xs[1], xs[2]),
            };
            if v.clamp {
                r = self.unary_f16(7, r);
            }
            out.push(r);
        }
        self.write_packed_f16(inst, out[0], out[1], guard)
    }
}

#[cfg(test)]
mod tests {
    use crate::dxbc::{Container, FourCC};
    use crate::emit::container::SigElement;
    use crate::emit::{self, NATIVE_FP16_FOR_TESTS};
    use crate::native::{HwStage, NativeProgram, StageIo};
    use crate::{io, ir, resource, structure};

    fn with_native_fp16<R>(on: bool, f: impl FnOnce() -> R) -> R {
        NATIVE_FP16_FOR_TESTS.with(|c| c.set(Some(on)));
        let r = f();
        NATIVE_FP16_FOR_TESTS.with(|c| c.set(None));
        r
    }

    fn emit_ps(words: &[u32], vgprs: u16) -> (emit::HostShader, emit::HostShader) {
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let osg1 = emit::container::signature(
            &[SigElement {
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
            }],
            false,
        );
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let off = with_native_fp16(false, || emit::emit(&c, &native, &p, &st, &io, &res).unwrap());
        let on = with_native_fp16(true, || emit::emit(&c, &native, &p, &st, &io, &res).unwrap());
        (off, on)
    }

    fn sfi0_features(dxil: &[u8]) -> u64 {
        let c = Container::parse(dxil).expect("valid DXBC container");
        let p = c.part(FourCC::SFI0).expect("SFI0 part");
        u64::from_le_bytes(p.data[..8].try_into().unwrap())
    }

    #[test]
    fn scalar_f16_emits_native_flag_only_when_enabled() {
        // v_mov_b32 v0, 0x3C00 (1.0h); v_mov_b32 v1, 0x4000 (2.0h);
        // v_add_f16 v2, v0, v1; v_cvt_f32_f16 v3, v2; exp mrt0 v3...; s_endpgm
        let words: &[u32] = &[
            0x7E00_02FF, 0x0000_3C00, // v_mov_b32 v0, 0x3C00
            0x7E02_02FF, 0x0000_4000, // v_mov_b32 v1, 0x4000
            0x6404_0300,              // v_add_f16 v2, v0, v1
            0x7E06_1702,              // v_cvt_f32_f16 v3, v2
            0xF800_080F, 0x0303_0303, // exp mrt0 v3, v3, v3, v3 done vm
            0xBF81_0000,              // s_endpgm
        ];
        let (off, on) = emit_ps(&words, 4);

        assert_eq!(sfi0_features(&off.dxil) & 0x4_0000, 0, "default must not set SFI0 Native16Bit");
        assert_ne!(sfi0_features(&on.dxil) & 0x4_0000, 0, "native FP16 must set SFI0 0x4_0000");
        assert_ne!(off.dxil, on.dxil);
    }

    #[test]
    fn packed_f16_and_cache_reuse_and_invalidation_on_write() {
        // 1) v_cvt_pkrtz_f16_f32 v0, v4, v5 (populates f16_vals for v0)
        // 2) v_pk_add_f16 v1, v0, v0 (reuses cached halfs of v0, caches v1)
        // 3) v_pk_mul_f16 v2, v1, v0 (reuses cached halfs of v1 & v0)
        // 4) v_xor_b32 v1, 0x80008000, v1 (non-FP16 write -> new SSA Value, misses f16_vals)
        // 5) v_pk_add_f16 v2, v2, v1 (unpacks fresh v1 bits rather than stale pre-xor halfs)
        // 6) v_cvt_f32_f16 v3, v2 -> exp mrt0
        let words: &[u32] = &[
            0x7E08_02F2,              // v_mov_b32 v4, 1.0
            0x7E0A_02F3,              // v_mov_b32 v5, 2.0
            0x5E00_0B04,              // v_cvt_pkrtz_f16_f32 v0, v4, v5 (VOP2 0x2f)
            0xCC0F_0001, 0x1802_0100, // v_pk_add_f16 v1, v0, v0
            0xCC10_0002, 0x1802_0101, // v_pk_mul_f16 v2, v1, v0
            0x3A02_02FF, 0x8000_8000, // v_xor_b32 v1, 0x80008000, v1
            0xCC0F_0002, 0x1802_0302, // v_pk_add_f16 v2, v2, v1
            0x7E06_1702,              // v_cvt_f32_f16 v3, v2
            0xF800_080F, 0x0303_0303, // exp mrt0 v3, v3, v3, v3 done vm
            0xBF81_0000,              // s_endpgm
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let ir = ir::build(&code, false, 6).unwrap();
        let names: Vec<&str> = ir.blocks.iter().flat_map(|b| &b.insts).map(|i| i.name()).collect();
        assert!(names.contains(&"v_cvt_pkrtz_f16_f32"), "{names:?}");
        assert!(names.contains(&"v_pk_add_f16"), "{names:?}");
        assert!(names.contains(&"v_pk_mul_f16"), "{names:?}");
        assert!(names.contains(&"v_xor_b32"), "{names:?}");
        let (off, on) = emit_ps(&words, 6);

        assert_eq!(sfi0_features(&off.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_features(&on.dxil) & 0x4_0000, 0);
        assert_ne!(off.dxil, on.dxil);
    }

    #[test]
    fn fp16_chains_survive_mov_cndmask_cmp_and_fma_mix() {
        // 1) v_cvt_pkrtz_f16_f32 v0, v4, v5          (caches f16_vals[v0])
        // 2) v_mov_b32 v1, v0                        (propagates f16_vals to v1)
        // 3) v_cmp_gt_f16 vcc_lo, v1, v0             (native fcmp ogt half)
        // 4) v_cndmask_b32 v2, v0, v1, vcc_lo        (propagates f16_vals to v2 via half select)
        // 5) v_fma_mixlo_f16 v3, v2, v1, v0 opsel_hi=7 (reads cached halfs, writes native f16)
        // 6) v_cmp_neq_f16 vcc_lo, v3, v2            (unordered f16 cmp -> bitwise is_nan_f16)
        // 7) v_cvt_f32_f16 v3, v3 -> exp mrt0
        let words: &[u32] = &[
            0x7E08_02F2,              // v_mov_b32 v4, 1.0
            0x7E0A_02F3,              // v_mov_b32 v5, 2.0
            0x5E00_0B04,              // v_cvt_pkrtz_f16_f32 v0, v4, v5
            0x7E02_0300,              // v_mov_b32 v1, v0
            0x7D98_0101,              // v_cmp_gt_f16 vcc_lo, v1, v0 (VOPC op 0xcc = 0xc8 + 4)
            0x0204_0300,              // v_cndmask_b32 v2, v0, v1, vcc_lo
            0xCC21_0003, 0x1C02_0302, // v_fma_mixlo_f16 v3, v2, v1, v0 op_sel_hi=[1,1,1]
            0x7D9E_0503,              // v_cmp_o_f16 vcc_lo, v3, v2 (tests is_nan_f16 path)
            0x7E06_1703,              // v_cvt_f32_f16 v3, v3
            0xF800_080F, 0x0303_0303, // exp mrt0 v3, v3, v3, v3 done vm
            0xBF81_0000,              // s_endpgm
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let ir = ir::build(&code, false, 6).unwrap();
        let names: Vec<&str> = ir.blocks.iter().flat_map(|b| &b.insts).map(|i| i.name()).collect();
        assert!(names.contains(&"v_mov_b32"), "{names:?}");
        assert!(names.contains(&"v_cmp_gt_f16"), "{names:?}");
        assert!(names.contains(&"v_cndmask_b32"), "{names:?}");
        assert!(names.contains(&"v_fma_mixlo_f16"), "{names:?}");
        assert!(names.contains(&"v_cmp_o_f16"), "{names:?}");
        let (off, on) = emit_ps(&words, 6);
        assert_eq!(sfi0_features(&off.dxil) & 0x4_0000, 0, "default NATIVE_FP16=0 unchanged");
        assert_ne!(sfi0_features(&on.dxil) & 0x4_0000, 0, "native FP16 must set SFI0 0x4_0000");
        assert_ne!(off.dxil, on.dxil);
    }
}
