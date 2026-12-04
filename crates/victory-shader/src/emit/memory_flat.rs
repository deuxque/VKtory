//! Loads of title memory by address that share one view over the title window.
//!
//! [`Lower::memory`] picks a view over the title window by an address's 2 GiB slice (a heap handle
//! with each lane's own index). Console code reads a node's fields with a run of
//! `global_load_dword* v, v[a:a+1], off offset:N` from one register pair; one handle per load gave
//! each its own waterfall loop on RADV (f22a76fc, the frame's costliest ray walker: 376 loops,
//! gpu-time.md "Title memory by address"). Here a run takes one view at its first load's address
//! and reads every load at that byte plus its offset's difference. A lane whose load lies in
//! another slice than the first's takes that load again through its own view, exactly as before,
//! after all loads of the run: fix-ups between the loads would split them into one waterfall each
//! again (probe `<scratch>/gpu3/probe/ba` modes 10 and 11). Every lane reads the same bytes as with
//! one view per load: in the first load's slice, `(lo + off) & MASK` is `(lo + off0) & MASK + (off -
//! off0)`. (Since flatimpl a view reaches 64 KiB past its slice, so the fix-up is all but never
//! taken; it keeps the run exact at a slice's end.)

use super::{Attr, Bin, Lower, V, Why, pred};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg};
use crate::native::NativeProgram;
use crate::resource::MEMORY;
use super::super::shader::FLAT_SLICE_BITS;

/// Whether loads by address in `p` may go through the read-only binding of the views over title
/// memory (vkback writes both bindings of every view): the program never stores by address (no `global_store_*` or `global_atomic_*`; a program with a spilled user-data table,
/// the structure builder, also stores through its root views by address).
/// shortcut: a store through a descriptor (a UAV over title memory) followed by a load by address
/// of the same bytes in the same thread could be reordered by the host compiler; the 14 programs
/// that read by address only store results through typed UAVs and counters (gpu-3 census,
/// `<scratch>/gpu3/sh/native`). A census of every by-address program's UAV ranges against what it
/// walks would prove it.
pub(super) fn memory_reads_read_only(native: &NativeProgram, p: &Program) -> bool {
    !crate::spill::is_spilled(native)
        && !p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            let n = i.name();
            n.starts_with("global_store_") || n.starts_with("global_atomic_")
        })
}

/// Dwords of a `global_load_dword*`.
fn dwords(name: &str) -> Option<u8> {
    match name.strip_prefix("global_load_")? {
        "dword" => Some(1),
        "dwordx2" => Some(2),
        "dwordx3" => Some(3),
        "dwordx4" => Some(4),
        _ => None,
    }
}

/// A load by address in the shape a run takes: (address VGPR, offset, dwords, first result VGPR).
fn plain_load(inst: &Inst) -> Option<(u8, i32, u8, u8)> {
    let Fields::Flat {
        dst: Some(Operand::Vector { reg: dst, .. }),
        addr: Some(Operand::Vector { reg: addr, .. }),
        saddr,
        offset,
        lds: false,
        ..
    } = &inst.fields
    else {
        return None;
    };
    if !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
        return None;
    }
    Some((*addr, i32::from(*offset), dwords(inst.name())?, *dst))
}

/// Groups 4-byte-aligned `(offset, dwords)` load parts into contiguous `1..=4`-dword
/// chunks without over-reading gaps. Returns `(chunks, mapping)` where `mapping[p][k]`
/// gives `(chunk_index, lane_in_chunk)` for dword `k` of `parts[p]`.
fn coalesce_parts(parts: &[(i32, u8)]) -> (Vec<(i32, u8)>, Vec<Vec<(usize, usize)>>) {
    let base = parts[0].0;
    let aligned = parts.iter().all(|&(off, _)| (off - base).rem_euclid(4) == 0);
    if !aligned {
        let chunks = parts.to_vec();
        let mapping = parts
            .iter()
            .enumerate()
            .map(|(idx, &(_, n))| (0..usize::from(n)).map(|k| (idx, k)).collect())
            .collect();
        return (chunks, mapping);
    }

    let mut offs: Vec<i32> = Vec::new();
    for &(off, n) in parts {
        for k in 0..i32::from(n) {
            offs.push(off + k * 4);
        }
    }
    offs.sort_unstable();
    offs.dedup();

    let mut chunks: Vec<(i32, u8)> = Vec::new();
    let mut i = 0;
    while i < offs.len() {
        let start = offs[i];
        let mut len = 1u8;
        while len < 4 && i + usize::from(len) < offs.len() && offs[i + usize::from(len)] == start + i32::from(len) * 4
        {
            len += 1;
        }
        chunks.push((start, len));
        i += usize::from(len);
    }

    let mapping = parts
        .iter()
        .map(|&(off, n)| {
            (0..i32::from(n))
                .map(|k| {
                    let target = off + k * 4;
                    let cidx = chunks
                        .partition_point(|&(c_off, c_n)| c_off + i32::from(c_n) * 4 <= target);
                    let lane = ((target - chunks[cidx].0) / 4) as usize;
                    (cidx, lane)
                })
                .collect()
        })
        .collect();

    (chunks, mapping)
}

impl<'a> Lower<'a> {
    /// The loads by address that share the view of the one at `(b, i)`: it and the
    /// `global_load_*` right after it (only `s_nop` and waits between) that read the same values
    /// of the same kind of address register pair, under the same guard, outside whole-wave
    /// sections. Loads move up to the first one; nothing between them reads or writes memory.
    pub(super) fn flat_load_run(&self, b: usize, i: usize) -> Vec<usize> {
        let insts = &self.x.p.blocks[b].insts;
        let address = |inst: &Inst| {
            let (reg, ..) = plain_load(inst)?;
            Some((inst.read(Reg::V(reg))?, inst.read(Reg::V(reg + 1))?))
        };
        let Some(first) = address(&insts[i]) else {
            return vec![i];
        };
        let guard = self.x.st.guards[b][i];
        let sections = self.sections.get(&b);
        let mut run = vec![i];
        for (j, inst) in insts.iter().enumerate().skip(i + 1) {
            let name = inst.name();
            if name == "s_nop" || name.starts_with("s_waitcnt") {
                continue;
            }
            let member = address(inst) == Some(first)
                && self.scalar.get(&(b, j)).is_some_and(|a| a.param == MEMORY)
                && self.x.st.guards[b][j] == guard
                && sections.is_none_or(|s| !s.contains_key(&j));
            if !member {
                break;
            }
            run.push(j);
        }
        run
    }

    /// Lowers the run of loads `run` (in block `b`, [`Self::flat_load_run`]) at its first load:
    /// one view ([`Self::memory_loads`]), then each load's results written in order.
    pub(super) fn memory_load_run(&mut self, b: usize, run: &[usize]) -> Result<(), Why> {
        let insts: &'a [Inst] = &self.x.p.blocks[b].insts;
        let first = &insts[run[0]];
        let (areg, ..) = plain_load(first).ok_or("a global load")?;
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = first.read(Reg::V(areg + k)).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let guard = self.effect_guard(b, run[0])?;
        let parts: Vec<(i32, u8)> = run
            .iter()
            .map(|&j| plain_load(&insts[j]).map(|(_, off, n, _)| (off, n)).ok_or("a global load"))
            .collect::<Result<_, _>>()?;
        for &j in &run[1..] {
            self.flat_done.insert((b, j));
        }
        let words = self.memory_loads(lo, hi, &parts, guard);
        for (&j, words) in run.iter().zip(words) {
            let inst = &insts[j];
            let (.., dst) = plain_load(inst).ok_or("a global load")?;
            for (k, x) in words.into_iter().enumerate() {
                self.write(inst, Reg::V(dst + k as u8), x, guard);
            }
        }
        Ok(())
    }

    /// Loads of `n` dwords each at title address `lo`, `hi` plus `off`, for each `(off, n)` of
    /// `parts`, through one view at the first coalesced chunk's address: contiguous 4-byte-aligned
    /// parts are merged into up to 4-dword `rawBufferLoad`s without over-reading gaps, all under
    /// `guard`; then, for each later chunk, lanes whose address lies in another 2 GiB slice than
    /// the first chunk's reload it through their own view. Goes on in another block.
    pub(super) fn memory_loads(&mut self, lo: V, hi: V, parts: &[(i32, u8)], guard: Option<V>) -> Vec<Vec<V>> {
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let (iu, align) = (self.s.m.undef(i32t), self.s.m.i32(4));
        let load = |l: &mut Self, h: V, byte: V, n: u8| -> Vec<V> {
            let c = l.cur;
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[h, byte, iu, mask, align]);
            (0..n)
                .map(|k| {
                    let x = l.s.m.extract(c, r, u32::from(k));
                    l.as_int(x)
                })
                .collect()
        };
        let (chunks, mapping) = coalesce_parts(parts);
        let gate = self.begin_guarded(guard);
        let off0 = chunks[0].0;
        let (lo0, hi0) = self.address_plus(lo, hi, off0);
        let (h, byte) = self.memory(lo0, hi0, None, false);
        self.memory_shared += parts.len() as u32 - 1;
        let mut chunk_words = Vec::with_capacity(chunks.len());
        for &(off, n) in &chunks {
            let byte = match off - off0 {
                0 => byte,
                d => {
                    let k = self.s.m.i32(d as u32);
                    self.s.m.bin(self.cur, Bin::Add, byte, k)
                }
            };
            chunk_words.push(load(self, h, byte, n));
        }
        if chunks.len() > 1 {
            let mask = self.s.m.i32((1 << FLAT_SLICE_BITS) - 1);
            let within = self.s.m.bin(self.cur, Bin::And, lo0, mask);
            let slice = self.s.m.i32(1 << FLAT_SLICE_BITS);
            for (k, &(off, n)) in chunks.iter().enumerate().skip(1) {
                let d = off - off0;
                if d == 0 {
                    continue;
                }
                // Off the first chunk's slice: the byte in it is below 0 (wraps) or 2 GiB and up.
                let c = self.cur;
                let kd = self.s.m.i32(d as u32);
                let at = self.s.m.bin(c, Bin::Add, within, kd);
                let off_page = self.s.m.cmp(c, pred::IUGE, at, slice);
                let fix = self.begin_guarded(Some(off_page));
                let (lo_k, hi_k) = self.address_plus(lo, hi, off);
                let (h_k, byte_k) = self.memory(lo_k, hi_k, None, false);
                let own = load(self, h_k, byte_k, n);
                let pairs: Vec<(V, V)> = own.into_iter().zip(chunk_words[k].iter().copied()).collect();
                chunk_words[k] = self.end_guarded(fix, &pairs);
            }
        }
        let zero = self.s.m.i32(0);
        let mut flat_pairs = Vec::new();
        for part_map in &mapping {
            for &(cidx, lane) in part_map {
                flat_pairs.push((chunk_words[cidx][lane], zero));
            }
        }
        let flat = self.end_guarded(gate, &flat_pairs);
        let mut iter = flat.into_iter();
        parts
            .iter()
            .map(|&(_, n)| iter.by_ref().take(usize::from(n)).collect())
            .collect()
    }
}
