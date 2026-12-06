//! Guard-aware reach and waterfall proofs for wave-wide (`structure_wide`) regions.
//!
//! Extracted from `resource.rs` so wave-wide EXEC-guarded descriptor resolution and
//! waterfall proofs stay self-contained without growing `resource.rs`.

use super::*;

/// Immediate dominator per block (Cooper-Harvey-Kennedy on `rpo`), `usize::MAX` for unreachable/entry.
pub(super) fn compute_idom(p: &Program, rpo: &[usize]) -> Vec<usize> {
    let n = p.blocks.len();
    let mut idom = vec![usize::MAX; n];
    if n == 0 || rpo[0] == usize::MAX {
        return idom;
    }
    idom[0] = 0;
    let mut order: Vec<usize> = (0..n).filter(|&b| rpo[b] != usize::MAX).collect();
    order.sort_unstable_by_key(|&b| rpo[b]);
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| -> usize {
        while a != b {
            while rpo[a] > rpo[b] {
                a = idom[a];
            }
            while rpo[b] > rpo[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order {
            if b == 0 {
                continue;
            }
            let mut new_idom = usize::MAX;
            for &pred in &p.blocks[b].preds {
                if idom[pred] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        pred
                    } else {
                        intersect(pred, new_idom, &idom)
                    };
                }
            }
            if new_idom != usize::MAX && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

impl<'a> Tracer<'a> {
    /// The lane boolean for `inst`'s active `EXEC` mask, if `inst` is a vector/EXEC-masked
    /// memory access (`Image`, `Buffer`, or `Flat`; `Smem` ignores `EXEC`) and `lanes` is present.
    pub(super) fn access_exec(&self, inst: &Inst) -> Option<Bool> {
        if !matches!(
            inst.fields,
            Fields::Image { .. } | Fields::Buffer { .. } | Fields::Flat { .. }
        ) {
            return None;
        }
        let lanes = self.lanes?;
        let low = inst.read(Reg::S(EXEC))?;
        let high = if self.p.wave64 {
            Some(inst.read(Reg::S(EXEC + 1))?)
        } else {
            None
        };
        lanes.mask_bits(low, high)
    }

    /// Dominating wave-wide branch predicates along the dominator chain of `at`:
    /// - `forall`: predicates guaranteed to hold for *every* lane of any wave reaching `at`
    ///   (`s_cbranch_execz` taken or `s_cbranch_execnz` fallthrough).
    /// - `exists`: predicates guaranteed to hold for *at least one* lane of any wave reaching `at`
    ///   (`s_cbranch_execz` fallthrough or `s_cbranch_execnz` taken). Tested individually, never
    ///   conjoined with each other, because two distinct `∃` branches can be witnessed by
    ///   different lanes.
    fn dominating_wave_guards(&self, at: usize) -> (Vec<(Bool, bool)>, Vec<(Bool, bool)>) {
        let mut forall = Vec::new();
        let mut exists = Vec::new();
        let Some(lanes) = self.lanes else {
            return (forall, exists);
        };
        let mut cur = at;
        while cur != 0 && cur < self.idom.len() {
            let d = self.idom[cur];
            if d == usize::MAX || d == cur {
                break;
            }
            if self.p.blocks[cur].preds.len() == 1 && self.p.blocks[cur].preds[0] == d {
                if let LaneExit::Branch {
                    when,
                    taken,
                    not_taken,
                } = lanes.exits[d]
                    && taken != not_taken
                    && let Some(any) = lanes.wave_any.get(d).copied().flatten()
                {
                    let want = taken == cur;
                    let is_exists = (any && want) || (!any && !want);
                    if is_exists {
                        exists.push((when, want));
                    } else {
                        forall.push((when, want));
                    }
                }
            }
            cur = d;
        }
        (forall, exists)
    }

    /// Initial lane predicates known to hold for every lane that actually executes `inst`
    /// in block `at`: `lanes.reach[at]`, plus `access_exec(inst)` when `inst` is EXEC-guarded.
    pub(super) fn access_known(&self, inst: &Inst, at: usize) -> Known {
        let mut known = Vec::from_iter(self.lanes.map(|l| (l.reach[at], true)));
        if let Some(exec) = self.access_exec(inst) {
            known.push((exec, true));
        }
        known
    }

    /// `t` as the active lanes that reach the access being traced hold it: through
    /// joins they can have entered by one edge only ([`Self::only_edge`]).
    pub(super) fn live(&self, mut t: Term) -> Term {
        let (Some(at), Some(lanes)) = (self.at.get(), self.lanes) else {
            return t;
        };
        let mut known = vec![(lanes.reach[at], true)];
        if let Some(exec) = self.at_exec.get() {
            known.push((exec, true));
        }
        for _ in 0..MAX_JOINS {
            let Term::Value(v) = t else { break };
            let Some((block, i)) = self.phis[v.0 as usize] else {
                break;
            };
            let Some(j) = self.only_edge(block, &mut known) else {
                break;
            };
            t = self.origin(self.p.blocks[block].phis[i].args[j]);
        }
        t
    }

    /// Checks whether `conds` can hold on a lane reaching `reach`, testing `conds` alone first so
    /// a large outer `reach` BDD (common under `structure_wide`) cannot exhaust `MAX_MEET` when
    /// `conds` is already locally unsatisfiable. Mathematically sound: `¬∃(conds) ⇒ ¬∃(reach ∧ conds)`.
    pub(super) fn meet_under(
        &self,
        lanes: &Structured,
        reach: (Bool, bool),
        conds: &[(Bool, bool)],
    ) -> bool {
        if !self.meet(lanes, conds) {
            return false;
        }
        let mut with_reach = Vec::with_capacity(conds.len() + 1);
        with_reach.push(reach);
        with_reach.extend_from_slice(conds);
        self.meet(lanes, &with_reach)
    }

    /// The one edge into the join `block` that lanes satisfying `known`
    /// can have taken, if the lanes' paths ([`Structured`]) rule out every
    /// other. For a scalar join inside a wave-wide region, also checks each
    /// dominating `∃`-witness independently: a bypass edge taken only when
    /// `when` holds for *all* lanes (`wave_any == false` taken, or `wave_any == true`
    /// fallthrough) cannot be taken by a wave that has a lane witnessing `¬when`.
    ///
    /// None at loop headers and without the lanes' paths.
    pub(super) fn only_edge(&self, block: usize, known: &mut Known) -> Option<usize> {
        let lanes = self.lanes?;
        let preds = &self.p.blocks[block].preds;
        if preds.len() < 2 || preds.iter().any(|&q| self.rpo[q] >= self.rpo[block]) {
            return None;
        }
        let (forall, exists) = match self.at.get() {
            Some(at) if self.at_exec.get().is_none() => self.dominating_wave_guards(at),
            _ => (Vec::new(), Vec::new()),
        };
        let base_len = known.len();
        known.extend_from_slice(&forall);
        let res = self.only_edge_with(lanes, block, preds, known, &exists);
        known.truncate(base_len);
        res
    }

    fn only_edge_with(
        &self,
        lanes: &Structured,
        block: usize,
        preds: &[usize],
        known: &mut Known,
        exists: &[(Bool, bool)],
    ) -> Option<usize> {
        let mut only = None;
        for (j, &q) in preds.iter().enumerate() {
            let n = known.len();
            known.push((lanes.reach[q], true));
            let mut edge_pred = None;
            if let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = lanes.exits[q]
                && taken != not_taken
            {
                let p = (when, taken == block);
                known.push(p);
                edge_pred = Some((p, lanes.wave_any.get(q).copied().flatten()));
            }
            let mut possible = self.meet(lanes, known);
            // If `q -> block` is a wave-wide ∀-edge (`s_cbranch_execz` taken or `execnz` not_taken),
            // taking it requires every lane in the wave to satisfy `edge_pred`. If any dominating
            // ∃-witness of `at` contradicts `edge_pred`, no wave reaching `at` could have taken `q -> block`.
            if possible
                && !exists.is_empty()
                && let Some(((ep_bool, ep_want), Some(any))) = edge_pred
                && ((!any && ep_want) || (any && !ep_want))
            {
                for &w in exists {
                    known.push(w);
                    let ok = self.meet(lanes, known);
                    known.pop();
                    if !ok {
                        possible = false;
                        break;
                    }
                }
                let _ = (ep_bool, ep_want);
            }
            known.truncate(n);
            if possible {
                if only.is_some() {
                    return None;
                }
                only = Some(j);
            }
        }
        only
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn param(root: RootType, user_data: u8, sgprs: u32) -> RootParam {
        RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot: 0,
        }
    }

    fn track_wide(words: &[u32], wide_blocks: &[usize]) -> Result<Resources, ShaderError> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, true, 256)?;
        let wide: HashSet<usize> = wide_blocks.iter().copied().collect();
        let st = crate::structure::structure_wide(&p, &wide)?;
        track(&p, &[param(RootType::Table, 0, 1)], HwStage::Cs, Some(&st))
    }

    #[test]
    fn widened_execz_bypass_prunes_unreachable_sampler_phi() {
        // Block 0 (widened): load texture descriptor s[8:15] from table s0, narrow exec by v0 != 0,
        //   s_cbranch_execz +5 (to block 2, skipping block 1).
        // Block 1: build constant sampler s[0:3] (4 x s_mov_b32).
        // Block 2 (join): image_sample with narrowed exec still active -> active lanes must come from block 1.
        let words = [
            0xBE81_0380, // 0x00: s_mov_b32 s1, 0
            0xF40C_0200,
            0xFA00_0000, // 0x04: s_load_dwordx8 s[8:15], s[0:1], null
            0x7D94_0080, // 0x0c: v_cmp_ne_u32 vcc, 0, v0
            0xBE94_246A, // 0x10: s_and_saveexec_b64 s[20:21], vcc
            0xBF88_0004, // 0x14: s_cbranch_execz +4 (skips 4 dwords -> 0x28)
            // Block 1 (0x18..0x28): build constant sampler s[0:3]
            0xBE80_0381, // 0x18: s_mov_b32 s0, 1
            0xBE81_0382, // 0x1c: s_mov_b32 s1, 2
            0xBE82_0383, // 0x20: s_mov_b32 s2, 3
            0xBE83_0384, // 0x24: s_mov_b32 s3, 4
            // Block 2 (0x28): image_sample v[0:3], v[2:3], s[8:15], s[0:3]
            0xF080_0F08,
            0x0002_0002, // 0x28: image_sample (rsrc=s[8:15] -> 8/4=2, samp=s[0:3] -> 0/4=0)
            S_ENDPGM,
        ];
        let r = track_wide(&words, &[0]).expect("widened active EXEC must prune bypass edge");
        assert!(
            r.descriptors
                .iter()
                .any(|d| d.role == Role::Sampler && d.source == Source::Constant(vec![1, 2, 3, 4])),
            "expected constant sampler from block 1, got {:?}",
            r.descriptors
        );
    }

    #[test]
    fn widened_bypass_does_not_prune_when_active_lane_can_arrive_from_bypass() {
        // Same as above, except block 2 restores full exec BEFORE image_sample, so lanes that
        // skipped block 1 ARE active at image_sample: bypass edge must NOT be pruned.
        let words = [
            0xBE81_0380, // 0x00: s_mov_b32 s1, 0
            0xF40C_0200,
            0xFA00_0000, // 0x04: s_load_dwordx8 s[8:15], s[0:1], null
            0x7D94_0080, // 0x0c: v_cmp_ne_u32 vcc, 0, v0
            0xBE94_246A, // 0x10: s_and_saveexec_b64 s[20:21], vcc
            0xBF88_0004, // 0x14: s_cbranch_execz +4 (to 0x28)
            // Block 1 (0x18..0x28): build constant sampler s[0:3]
            0xBE80_0381, // 0x18: s_mov_b32 s0, 1
            0xBE81_0382, // 0x1c: s_mov_b32 s1, 2
            0xBE82_0383, // 0x20: s_mov_b32 s2, 3
            0xBE83_0384, // 0x24: s_mov_b32 s3, 4
            // Block 2 (0x28): restore full exec BEFORE image_sample
            0xBEFE_0414, // 0x28: s_mov_b64 exec, s[20:21]
            0xF080_0F08,
            0x0002_0002, // 0x2c: image_sample
            S_ENDPGM,
        ];
        let err = track_wide(&words, &[0]).expect_err("must not prune reachable bypass edge");
        assert!(
            matches!(err, ShaderError::Unsupported { what: "a descriptor neither loaded nor built", .. }),
            "unexpected error: {err:?}"
        );
    }

    fn widened_waterfall_words() -> Vec<u32> {
        let body = crate::resource::tests::WATERFALL_FETCHED_WAVE64;
        // Insert an outer widened `s_cbranch_execz` after the per-lane `global_load`s (right
        // before `s_mov_b64 s[20:21], exec`) that skips to `s_endpgm`.
        let split = body
            .iter()
            .position(|&w| w == 0xBE94_047E)
            .expect("s_mov_b64 s[20:21], exec");
        let tail = &body[split..];
        let skip = (tail.len() - 1) as u16;
        let mut words = body[..split].to_vec();
        words.extend_from_slice(&[
            0x7D94_0080,                   // v_cmp_ne_u32 vcc, 0, v0
            0xBE9E_246A,                   // s_and_saveexec_b64 s[30:31], vcc
            0xBF88_0000 | u32::from(skip), // s_cbranch_execz +skip -> s_endpgm
        ]);
        words.extend_from_slice(tail);
        words
    }

    #[test]
    fn widened_outer_branch_preserves_waterfall_proof() {
        let words = widened_waterfall_words();
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, true, 256).unwrap();
        let st = crate::structure::structure_wide(&p, &HashSet::from([0])).unwrap();
        let layout = [param(RootType::Table, 0, 1), param(RootType::Table, 1, 1)];
        let r = track(&p, &layout, HwStage::Cs, Some(&st))
            .expect("waterfall nested in widened region must still prove");
        assert_eq!(r.waterfall.compares.len(), 4);
        assert_eq!(r.waterfall.reads.len(), 8);
    }

    #[test]
    fn widened_waterfall_rejects_unselected_compare() {
        // Drop the last `s_and_b64` combining the 4th `v_cmp_eq_u64` into `selected`: even with
        // `meet_under` testing local unsatisfiability first, an omitted compare must still
        // fail with SELECT.
        let mut words = widened_waterfall_words();
        let and_pos = words
            .iter()
            .rposition(|&w| w == 0x8796_1816) // s_and_b64 s[22:23], s[22:23], s[24:25]
            .expect("find s_and_b64 in WATERFALL_FETCHED_WAVE64");
        words[and_pos] = 0xBF80_0000; // s_nop 0
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, true, 256).unwrap();
        let st = crate::structure::structure_wide(&p, &HashSet::from([0])).unwrap();
        let layout = [param(RootType::Table, 0, 1), param(RootType::Table, 1, 1)];
        let err = track(&p, &layout, HwStage::Cs, Some(&st))
            .expect_err("omitted compare in widened waterfall must still reject");
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "a waterfall loop whose compares do not select the access's lanes",
                    ..
                }
            ),
            "unexpected error: {err:?}"
        );
    }
}
