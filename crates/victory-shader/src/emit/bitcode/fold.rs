//! Exact IEEE / bit-exact DXIL bitcode folds called from [`super::opt`].
//!
//! Every rule here is unconditionally exact (zero fast-math, zero NaN-dropping,
//! zero `finite_reads` or `legacy_product` approximations).

use super::{Bin, Cast, Const, Module, Op, Ty, TypeDef, V, pred};

#[inline]
fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

#[inline]
fn signed(bits: u32, v: u64) -> i64 {
    let shift = 64 - bits.min(64);
    ((v << shift) as i64) >> shift
}

impl Module {
    /// Exact integer binary folds beyond basic identity/zero rules:
    /// - `Sub(x, x) -> 0`, `Xor(x, x) -> 0`
    /// - Redundant `And` masks after `ZExt`, `LShr`, `Shl`, and nested `And`
    /// - Reassociation of `Add`/`Sub`/`Or`/`Xor` with constants
    /// - Combining consecutive constant shifts in the same direction
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fold_bin_extra(
        &mut self,
        i: u32,
        ty: Ty,
        bits: u32,
        all: u64,
        op: Bin,
        a: V,
        b: V,
        ka: Option<u64>,
        kb: Option<u64>,
        changed: &mut bool,
    ) -> Option<V> {
        match (op, ka, kb) {
            (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
            // `And(ZExt(x: i16), 0xFFFF)` -> `ZExt(x: i16)`, redundant masks
            // after shifts, and `And(And(x, k1), k2) -> And(x, k1 & k2)`.
            (Bin::And, None, Some(m)) | (Bin::And, Some(m), None) => {
                let non_k = if ka.is_none() { a } else { b };
                if let V::Inst(zi) = non_k {
                    match self.insts[zi as usize].op {
                        Op::Cast(Cast::ZExt, inner)
                            if self.int_bits(self.type_of(inner)).is_some_and(|src_bits| {
                                src_bits < bits && (m & mask(src_bits)) == mask(src_bits)
                            }) =>
                        {
                            return Some(non_k);
                        }
                        // `(x >> k) & m == (x >> k)` when `m` covers all `bits - k` low bits.
                        Op::Bin(Bin::LShr, _, sh)
                            if self.int_k(sh).is_some_and(|(_, k)| {
                                k < u64::from(bits) && {
                                    let rem = mask(bits - k as u32);
                                    (m & rem) == rem
                                }
                            }) =>
                        {
                            return Some(non_k);
                        }
                        // `(x << k) & m == (x << k)` when `m` covers all `bits - k` high bits.
                        Op::Bin(Bin::Shl, _, sh)
                            if self.int_k(sh).is_some_and(|(_, k)| {
                                k < u64::from(bits) && {
                                    let shifted = (all << (k as u32)) & all;
                                    (m & shifted) == shifted
                                }
                            }) =>
                        {
                            return Some(non_k);
                        }
                        Op::Bin(Bin::And, x, y) => {
                            let inner_k = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k1))) => Some((x, k1)),
                                (Some((_, k1)), None) => Some((y, k1)),
                                _ => None,
                            };
                            if let Some((base, k1)) = inner_k {
                                let combined = self.k(ty, bits, k1 & m);
                                self.insts[i as usize].op = Op::Bin(Bin::And, base, combined);
                                *changed = true;
                            }
                        }
                        _ => {}
                    }
                }
                None
            }
            // Reassociate `Add(Add/Sub(x, k1), k2)`, `Or(Or(x, k1), k2)`, `Xor(Xor(x, k1), k2)`.
            (Bin::Add | Bin::Or | Bin::Xor, None, Some(k2))
            | (Bin::Add | Bin::Or | Bin::Xor, Some(k2), None) => {
                let non_k = if ka.is_none() { a } else { b };
                if let V::Inst(ai) = non_k {
                    match self.insts[ai as usize].op {
                        Op::Bin(op2, x, y) if op2 == op => {
                            let inner_k = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k1))) => Some((x, k1)),
                                (Some((_, k1)), None) => Some((y, k1)),
                                _ => None,
                            };
                            if let Some((base, k1)) = inner_k {
                                let r = match op {
                                    Bin::Add => k1.wrapping_add(k2),
                                    Bin::Or => k1 | k2,
                                    Bin::Xor => k1 ^ k2,
                                    _ => unreachable!(),
                                };
                                let combined = self.k(ty, bits, r);
                                self.insts[i as usize].op = Op::Bin(op, base, combined);
                                *changed = true;
                            }
                        }
                        Op::Bin(Bin::Sub, x, y) if op == Bin::Add => {
                            if let Some((_, k1)) = self.int_k(y) {
                                let combined = self.k(ty, bits, k2.wrapping_sub(k1));
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, combined);
                                *changed = true;
                            }
                        }
                        _ => {}
                    }
                }
                None
            }
            // Reassociate `Sub(Add(x, k1), k2) -> Add(x, k1 - k2)` and `Sub(Sub(x, k1), k2) -> Sub(x, k1 + k2)`.
            (Bin::Sub, None, Some(k2)) => {
                if let V::Inst(ai) = a {
                    match self.insts[ai as usize].op {
                        Op::Bin(Bin::Add, x, y) => {
                            let inner_k = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k1))) => Some((x, k1)),
                                (Some((_, k1)), None) => Some((y, k1)),
                                _ => None,
                            };
                            if let Some((base, k1)) = inner_k {
                                let combined = self.k(ty, bits, k1.wrapping_sub(k2));
                                self.insts[i as usize].op = Op::Bin(Bin::Add, base, combined);
                                *changed = true;
                            }
                        }
                        Op::Bin(Bin::Sub, x, y) => {
                            if let Some((_, k1)) = self.int_k(y) {
                                let combined = self.k(ty, bits, k1.wrapping_add(k2));
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, x, combined);
                                *changed = true;
                            }
                        }
                        _ => {}
                    }
                }
                None
            }
            // Combine consecutive constant shifts of the same direction.
            (Bin::Shl | Bin::LShr | Bin::AShr, None, Some(k2)) if k2 < u64::from(bits) => {
                if let V::Inst(si) = a
                    && let Op::Bin(op2, x, sh1) = self.insts[si as usize].op
                    && op2 == op
                    && let Some((_, k1)) = self.int_k(sh1)
                    && k1 < u64::from(bits)
                {
                    let sum = k1 + k2;
                    if sum >= u64::from(bits) {
                        if op != Bin::AShr {
                            return Some(self.k(ty, bits, 0));
                        }
                        let clamped = self.k(ty, bits, u64::from(bits - 1));
                        self.insts[i as usize].op = Op::Bin(Bin::AShr, x, clamped);
                        *changed = true;
                    } else {
                        let combined = self.k(ty, bits, sum);
                        self.insts[i as usize].op = Op::Bin(op, x, combined);
                        *changed = true;
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// `Cmp(EQ/NE, Select(c, k1, k2), k3)` (e.g. `v_cndmask(0, 1, c) != 0 -> c`).
    pub(super) fn fold_cmp_select(&mut self, i: u32, p: u8, a: V, b: V, changed: &mut bool) -> Option<V> {
        if !matches!(p, pred::EQ | pred::NE) {
            return None;
        }
        let (sel_v, k3) = match (self.int_k(a), self.int_k(b)) {
            (None, Some((_, k))) => (a, k),
            (Some((_, k)), None) => (b, k),
            _ => return None,
        };
        let V::Inst(si) = sel_v else { return None };
        let Op::Select(c, ta, fb) = self.insts[si as usize].op else { return None };
        let (Some((_, k1)), Some((_, k2))) = (self.int_k(ta), self.int_k(fb)) else { return None };
        let t_holds = if p == pred::EQ { k1 == k3 } else { k1 != k3 };
        let f_holds = if p == pred::EQ { k2 == k3 } else { k2 != k3 };
        if t_holds == f_holds {
            return Some(self.bool(t_holds));
        }
        if t_holds {
            return Some(c);
        }
        let one = self.bool(true);
        self.insts[i as usize].op = Op::Bin(Bin::Xor, c, one);
        *changed = true;
        None
    }

    /// Canonicalizes `Select(Xor(c0, true), t, f) -> (c0, f, t)`.
    pub(super) fn canonicalize_negated_select(&self, c: V) -> Option<V> {
        let V::Inst(ci) = c else { return None };
        let Op::Bin(Bin::Xor, x, y) = self.insts[ci as usize].op else { return None };
        match (self.int_k(x), self.int_k(y)) {
            (None, Some((1, 1))) => Some(x),
            (Some((1, 1)), None) => Some(y),
            _ => None,
        }
    }

    /// `Bitcast(Select(c, a, b)) -> Select(c, uncast(a), uncast(b))` and `Half <-> i16` const bitcasts.
    pub(super) fn fold_bitcast_extra(
        &mut self,
        i: u32,
        ty: Ty,
        from: Ty,
        x: V,
        changed: &mut bool,
    ) -> Option<V> {
        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
        let to_half = matches!(self.types[ty.0 as usize], TypeDef::Half);
        let to_int = self.int_bits(ty);
        if let V::Inst(si) = x
            && let Op::Select(c, ta, fb) = self.insts[si as usize].op
        {
            let uncast = |m: &mut Self, arm: V| -> Option<V> {
                match arm {
                    V::Inst(ai) => match m.insts[ai as usize].op {
                        Op::Cast(Cast::Bitcast, a0) if m.type_of(a0) == ty => Some(a0),
                        _ => None,
                    },
                    V::Const(ci) => {
                        let arm_ty = m.consts[ci as usize].0;
                        match m.consts[ci as usize].1 {
                            Const::Int(bits) if to_float && m.int_bits(arm_ty) == Some(32) => Some(m.f32(bits as u32)),
                            Const::Float(bits) if to_int == Some(32) => Some(m.int_const(ty, i64::from(bits as i32))),
                            Const::Int(bits) if to_half && m.int_bits(arm_ty) == Some(16) => Some(m.f16(bits as u16)),
                            Const::Half(bits) if to_int == Some(16) => Some(m.int_const(ty, i64::from(bits as i16))),
                            _ => None,
                        }
                    }
                    _ => None,
                }
            };
            if let (Some(a0), Some(b0)) = (uncast(self, ta), uncast(self, fb)) {
                self.insts[i as usize].op = Op::Select(c, a0, b0);
                *changed = true;
                return None;
            }
        }
        let V::Const(c) = x else { return None };
        match self.consts[c as usize].1 {
            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => Some(self.f16(bits as u16)),
            Const::Half(bits) if to_int == Some(16) => Some(self.int_const(ty, i64::from(bits as i16))),
            _ => None,
        }
    }

    /// Pack/unpack peepholes for 16-bit half-word pairs packed in `i32`:
    /// - `Trunc(Or(lo, Shl(hi, 16)), i16) -> Trunc(lo, i16)`
    /// - `Trunc(LShr(Or(lo16, Shl(ZExt/SExt(hi: i16), 16)), 16), i16) -> hi`
    pub(super) fn fold_trunc16_pack(&mut self, i: u32, ty: Ty, x: V, changed: &mut bool) -> Option<V> {
        let V::Inst(xi) = x else { return None };
        match self.insts[xi as usize].op {
            Op::Bin(Bin::Or, a, b) => {
                let is_hi_shift = |v: V| {
                    matches!(v, V::Inst(s) if matches!(self.insts[s as usize].op, Op::Bin(Bin::Shl, _, sh) if self.int_k(sh).is_some_and(|k| k.1 >= 16)))
                };
                if is_hi_shift(b) {
                    self.insts[i as usize].op = Op::Cast(Cast::Trunc, a);
                    *changed = true;
                } else if is_hi_shift(a) {
                    self.insts[i as usize].op = Op::Cast(Cast::Trunc, b);
                    *changed = true;
                }
                None
            }
            Op::Bin(Bin::LShr, src, sh) if self.int_k(sh).is_some_and(|k| k.1 == 16) => {
                let V::Inst(oi) = src else { return None };
                let Op::Bin(Bin::Or, a, b) = self.insts[oi as usize].op else { return None };
                let is_lo16 = |v: V| {
                    if let Some((_, k)) = self.int_k(v) {
                        return (k >> 16) == 0;
                    }
                    let V::Inst(vi) = v else { return false };
                    match self.insts[vi as usize].op {
                        Op::Cast(Cast::ZExt, inner) => self.int_bits(self.type_of(inner)).is_some_and(|b| b <= 16),
                        Op::Bin(Bin::And, ax, ay) => self.int_k(ax).or_else(|| self.int_k(ay)).is_some_and(|k| (k.1 >> 16) == 0),
                        _ => false,
                    }
                };
                let shl16_of_i16 = |v: V| -> Option<V> {
                    let V::Inst(si) = v else { return None };
                    let Op::Bin(Bin::Shl, val, s) = self.insts[si as usize].op else { return None };
                    if !self.int_k(s).is_some_and(|k| k.1 == 16) {
                        return None;
                    }
                    let V::Inst(zi) = val else { return None };
                    if let Op::Cast(Cast::ZExt | Cast::SExt, inner) = self.insts[zi as usize].op
                        && self.type_of(inner) == ty
                    {
                        return Some(inner);
                    }
                    None
                };
                if is_lo16(a) && let Some(hi) = shl16_of_i16(b) {
                    return Some(hi);
                }
                if is_lo16(b) && let Some(hi) = shl16_of_i16(a) {
                    return Some(hi);
                }
                None
            }
            _ => None,
        }
    }

    /// Exact DXIL intrinsic call folds:
    /// - `Saturate` (op 7): constant fold (IEEE NaN/`<=0` -> `+0.0`, `>=1` -> `1.0`) and `Sat(Sat(x)) -> Sat(x)`
    /// - `FAbs` (op 6): bitwise sign-bit clear on const, `FAbs(FAbs(x)) -> FAbs(x)`, `FAbs(Sat(x)) -> Sat(x)`
    /// - `IMax`/`IMin`/`UMax`/`UMin` (ops 37..=40): const fold, idempotence, nested const reassociation
    /// - `legacyF16ToF32(ZExt(Bitcast(h: half, i16), i32)) -> FpExt(h, f32)` (op 131)
    pub(super) fn fold_call_exact(&mut self, i: u32, ty: Ty, changed: &mut bool) -> Option<V> {
        let Op::Call(_, ref args) = self.insts[i as usize].op else { return None };
        if args.is_empty() {
            return None;
        }
        let code = self.int_k(args[0])?.1;
        match (code, &args[1..]) {
            (7, &[x]) => {
                if let V::Const(ci) = x
                    && let Const::Float(bits) = self.consts[ci as usize].1
                {
                    let f = f32::from_bits(bits);
                    let r = if f.is_nan() || f <= 0.0 {
                        0.0f32
                    } else if f >= 1.0 {
                        1.0f32
                    } else {
                        f
                    };
                    return Some(self.f32(r.to_bits()));
                }
                if let V::Inst(xi) = x
                    && let Op::Call(_, ref inner) = self.insts[xi as usize].op
                    && inner.first().and_then(|v| self.int_k(*v)).is_some_and(|k| k.1 == 7)
                {
                    return Some(x);
                }
                None
            }
            (6, &[x]) => {
                if let V::Const(ci) = x
                    && let Const::Float(bits) = self.consts[ci as usize].1
                {
                    return Some(self.f32(bits & 0x7FFF_FFFF));
                }
                if let V::Inst(xi) = x
                    && let Op::Call(_, ref inner) = self.insts[xi as usize].op
                    && inner.first().and_then(|v| self.int_k(*v)).is_some_and(|k| matches!(k.1, 6 | 7))
                {
                    return Some(x);
                }
                None
            }
            (37 | 38 | 39 | 40, &[a, b]) => {
                let combine = |bits: u32, x: u64, y: u64| match code {
                    37 => signed(bits, x).max(signed(bits, y)) as u64,
                    38 => signed(bits, x).min(signed(bits, y)) as u64,
                    39 => x.max(y),
                    _ => x.min(y),
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.k(ty, bits, combine(bits, x, y)));
                }
                if a == b {
                    return Some(a);
                }
                let (non_k, bits, k2) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((bits, k))) => (a, bits, k),
                    (Some((bits, k)), None) => (b, bits, k),
                    _ => return None,
                };
                if let V::Inst(ui) = non_k
                    && let Op::Call(_, ref inner) = self.insts[ui as usize].op
                    && inner.len() == 3
                    && inner.first().and_then(|v| self.int_k(*v)).is_some_and(|k| k.1 == code)
                {
                    let (ia, ib) = (inner[1], inner[2]);
                    let inner_k = match (self.int_k(ia), self.int_k(ib)) {
                        (None, Some((_, k1))) => Some((ia, k1)),
                        (Some((_, k1)), None) => Some((ib, k1)),
                        _ => None,
                    };
                    if let Some((base, k1)) = inner_k {
                        let kcomb = self.k(ty, bits, combine(bits, k1, k2));
                        if let Op::Call(_, ref mut cur_args) = self.insts[i as usize].op {
                            cur_args[1] = base;
                            cur_args[2] = kcomb;
                            *changed = true;
                        }
                    }
                }
                None
            }
            (131, &[x]) => {
                if let V::Inst(zi) = x
                    && let Op::Cast(Cast::ZExt, b) = self.insts[zi as usize].op
                    && let V::Inst(bi) = b
                    && let Op::Cast(Cast::Bitcast, h) = self.insts[bi as usize].op
                    && matches!(self.types[self.type_of(h).0 as usize], TypeDef::Half)
                {
                    self.insts[i as usize].op = Op::Cast(Cast::FpExt, h);
                    *changed = true;
                }
                None
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::opt::DEFAULT;
    use super::super::*;

    fn mk_module() -> (Module, Ty, Ty, Ty, Ty, Ty, usize) {
        let mut m = Module::default();
        let i1 = m.int(1);
        let i16t = m.int(16);
        let i32t = m.int(32);
        let f16t = m.half();
        let f32t = m.float();
        let void = m.void();
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        m.function("main", fty, None, true);
        let bb = m.new_block();
        (m, i1, i16t, i32t, f16t, f32t, bb)
    }

    fn decl(m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr: Option<Attr>) -> V {
        let fty = m.func_ty(ret, params);
        m.ptr(fty);
        m.function(name, fty, attr, false)
    }

    fn ret_val(m: &Module, bb: usize) -> V {
        let last = *m.blocks[bb].body.last().unwrap();
        match &m.insts[last as usize].op {
            Op::Call(_, args) => *args.last().unwrap(),
            _ => panic!("expected sink call"),
        }
    }

    #[test]
    fn fptrunc_of_fpext_half_collapses_to_original_half() {
        let (mut m, _, _, _, f16t, f32t, bb) = mk_module();
        let void = m.void();
        let src_fn = decl(&mut m, "src_h", f16t, vec![], None);
        let sink_fn = decl(&mut m, "sink_h", void, vec![f16t], None);
        let h = m.call(bb, src_fn, vec![]);
        let w = m.cast(bb, Cast::FpExt, h, f32t);
        let n = m.cast(bb, Cast::FpTrunc, w, f16t);
        m.call(bb, sink_fn, vec![n]);
        m.terminate(bb, Term::Ret);
        m.optimise(DEFAULT);
        assert_eq!(ret_val(&m, bb), h);
    }

    #[test]
    fn bitcast_select_and_negated_guard_and_bool_select_fold() {
        let (mut m, i1, _, i32t, _, f32t, bb) = mk_module();
        let void = m.void();
        let src_c = decl(&mut m, "src_c", i1, vec![], None);
        let src_f = decl(&mut m, "src_f", f32t, vec![], None);
        let sink_f = decl(&mut m, "sink_f", void, vec![f32t], None);
        let c = m.call(bb, src_c, vec![]);
        let f = m.call(bb, src_f, vec![]);
        let tr = m.bool(true);
        let neg_c = m.bin(bb, Bin::Xor, c, tr);
        let f_bits = m.cast(bb, Cast::Bitcast, f, i32t);
        let one_bits = m.i32(0x3F80_0000);
        let sel_i = m.select(bb, neg_c, one_bits, f_bits);
        let bc = m.cast(bb, Cast::Bitcast, sel_i, f32t);
        m.call(bb, sink_f, vec![bc]);
        m.terminate(bb, Term::Ret);
        m.optimise(DEFAULT);
        let V::Inst(si) = ret_val(&m, bb) else { panic!("expected select") };
        match m.insts[si as usize].op {
            Op::Select(sc, t, fv) => {
                assert_eq!(sc, c, "negated guard should canonicalize to c");
                assert_eq!(t, f, "swapped true arm should be uncast f32");
                assert_eq!(m.float_k(fv), Some(1.0), "swapped false arm should be 1.0f");
            }
            ref other => panic!("expected Select, got {other:?}"),
        }
    }

    #[test]
    fn shift_mask_and_add_sub_reassociation_fold_cleanly() {
        let (mut m, _, _, i32t, _, _, bb) = mk_module();
        let void = m.void();
        let src = decl(&mut m, "src_i", i32t, vec![], None);
        let sink = decl(&mut m, "sink_i", void, vec![i32t], None);
        let x = m.call(bb, src, vec![]);
        // (x + 5) - 5 -> x; ((x >> 16) & 0xFFFF) -> x >> 16; ((x >> 8) >> 8) -> x >> 16
        let five = m.i32(5);
        let eight = m.i32(8);
        let mask16 = m.i32(0xFFFF);
        let a = m.bin(bb, Bin::Add, x, five);
        let b = m.bin(bb, Bin::Sub, a, five);
        let s1 = m.bin(bb, Bin::LShr, b, eight);
        let s2 = m.bin(bb, Bin::LShr, s1, eight);
        let masked = m.bin(bb, Bin::And, s2, mask16);
        m.call(bb, sink, vec![masked]);
        m.terminate(bb, Term::Ret);
        m.optimise(DEFAULT);
        let V::Inst(si) = ret_val(&m, bb) else { panic!("expected LShr") };
        match m.insts[si as usize].op {
            Op::Bin(Bin::LShr, base, sh) => {
                assert_eq!(base, x);
                assert_eq!(m.int_k(sh), Some((32, 16)));
            }
            ref other => panic!("expected LShr(x, 16), got {other:?}"),
        }
    }

    #[test]
    fn saturate_and_fabs_preserve_ieee_nan_and_signed_zero() {
        let (mut m, _, _, i32t, _, f32t, bb) = mk_module();
        let void = m.void();
        let unary = decl(&mut m, "dx.op.unary.f32", f32t, vec![i32t, f32t], Some(Attr::ReadNone));
        let sink = decl(&mut m, "sink_f", void, vec![f32t], None);
        // Saturate(NaN) -> +0.0, FAbs(-0.0) -> +0.0, FAbs(-NaN) -> +NaN
        let (op7, op6) = (m.i32(7), m.i32(6));
        let (nan, neg0, negnan) = (m.f32(0x7FC0_0001), m.f32(0x8000_0000), m.f32(0xFFC0_0001));
        let sat_nan = m.call(bb, unary, vec![op7, nan]);
        let abs_neg0 = m.call(bb, unary, vec![op6, neg0]);
        let sat_neg0 = m.call(bb, unary, vec![op7, neg0]);
        let abs_negnan = m.call(bb, unary, vec![op6, negnan]);
        let s1 = m.call(bb, sink, vec![sat_nan]);
        let s2 = m.call(bb, sink, vec![abs_neg0]);
        let s3 = m.call(bb, sink, vec![sat_neg0]);
        let s4 = m.call(bb, sink, vec![abs_negnan]);
        m.terminate(bb, Term::Ret);
        m.optimise(DEFAULT);
        let arg_bits = |call_v: V| -> u32 {
            let V::Inst(ci) = call_v else { unreachable!() };
            let Op::Call(_, ref args) = m.insts[ci as usize].op else { unreachable!() };
            let V::Const(k) = args[0] else { panic!("expected const fold") };
            let Const::Float(bits) = m.consts[k as usize].1 else { unreachable!() };
            bits
        };
        assert_eq!(arg_bits(s1), 0x0000_0000, "Saturate(NaN) must be +0.0");
        assert_eq!(arg_bits(s2), 0x0000_0000, "FAbs(-0.0) must be +0.0");
        assert_eq!(arg_bits(s3), 0x0000_0000, "Saturate(-0.0) must be +0.0");
        assert_eq!(arg_bits(s4), 0x7FC0_0001, "FAbs(-NaN) must clear only sign bit");
    }

    #[test]
    fn imax_and_umin_reassociate_nested_constants() {
        let (mut m, _, _, i32t, _, _, bb) = mk_module();
        let void = m.void();
        let src = decl(&mut m, "src_i", i32t, vec![], None);
        let bin_op = decl(&mut m, "dx.op.binary.i32", i32t, vec![i32t, i32t, i32t], Some(Attr::ReadNone));
        let sink = decl(&mut m, "sink_i", void, vec![i32t], None);
        let x = m.call(bb, src, vec![]);
        // IMax(IMax(x, -5), 3) -> IMax(x, 3)
        let (op37, m5, three) = (m.i32(37), m.i32((-5i32) as u32), m.i32(3));
        let inner = m.call(bb, bin_op, vec![op37, x, m5]);
        let outer = m.call(bb, bin_op, vec![op37, inner, three]);
        m.call(bb, sink, vec![outer]);
        m.terminate(bb, Term::Ret);
        m.optimise(DEFAULT);
        let V::Inst(ci) = ret_val(&m, bb) else { panic!("expected IMax call") };
        let Op::Call(_, ref args) = m.insts[ci as usize].op else { panic!("expected Call") };
        assert_eq!(args[1], x);
        assert_eq!(m.int_k(args[2]), Some((32, 3)));
    }
}
