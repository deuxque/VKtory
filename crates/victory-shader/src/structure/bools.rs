//! Reduced ordered binary decision diagrams (BDDs) over per-lane [`Atom`]s.
//!
//! Extracted from `structure.rs` so both modules stay under the file-size cap.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::ir::Value;

/// A per-lane boolean: a node of [`Bools`]. Equal functions are equal nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(pub(super) u32);

impl Bool {
    pub const FALSE: Bool = Bool(0);
    pub const TRUE: Bool = Bool(1);
}

/// What a variable of [`Bools`] stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's bit of the compare or carry result in this VALU-written
    /// value, before EXEC masking.
    Lane(Value),
    /// An SCC value, the same in every lane.
    Uniform(Value),
    /// A lane mask joined at a block entry, by its low dword's phi.
    Phi(Value),
    /// `s_wqm` result: some lane of the quad is in the source mask.
    Quad(Value),
    /// A mask the pass cannot see into (loaded, built from scalars, an
    /// EXEC write it does not follow): the lane's bit of the register pair
    /// this value is a dword of.
    Opaque(Value),
    /// A constant mask other than all lanes or none.
    Constant(u64),
}

/// The tables below have small integer keys; SipHash dominated run time.
pub(super) type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
pub(super) type Set<K> = HashSet<K, BuildHasherDefault<Fx>>;

/// FxHash's multiply-rotate step.
#[derive(Default)]
pub(super) struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

const TERMINAL: u32 = u32::MAX;
const MAX_NODES: usize = 1 << 21;
/// Case splits [`Bools::meet`] makes before it gives up.
pub(super) const MAX_MEET: usize = 1 << 16;
/// Conditions [`Meets`] keeps; past that, they are searched anew.
const MAX_MEETS: usize = 1 << 18;

/// Bits of a node number in a slot of [`Bools::unique`] (every node number is below
/// `MAX_NODES`); the hash bits above them tell most other nodes apart without reading them.
const NODE_BITS: u32 = MAX_NODES.trailing_zeros();
const _: () = assert!(MAX_NODES.is_power_of_two() && NODE_BITS < 32);
/// Slots in a fresh `unique` table; it doubles when more than half full.
const UNIQUE_MIN: usize = 1 << 8;

/// The hash of a node (variable, low, high) for [`Bools::unique`]: its low bits pick the
/// first slot to look at, its top bits go into the slot.
#[inline]
fn unique_hash(v: u32, lo: Bool, hi: Bool) -> u64 {
    let k = u64::from(lo.0) | u64::from(hi.0) << NODE_BITS | u64::from(v) << (2 * NODE_BITS);
    let k = (k ^ (k >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    let k = (k ^ (k >> 33)).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    k ^ (k >> 33)
}

/// The slot of node `b` of hash `h` in [`Bools::unique`].
#[inline]
fn unique_slot(h: u64, b: Bool) -> u32 {
    (((h >> (32 + NODE_BITS)) as u32) << NODE_BITS) | b.0
}

/// Slots in a fresh `ite` cache ([`Bools::memo`]), kept small as most shaders never fill it:
/// it grows 4x when an eighth full, up to `MEMO_MAX`.
const MEMO_MIN: usize = 1 << 8;
/// Cap on the lossy `ite` cache (16 bytes a slot, so 16 MiB at most).
const MEMO_MAX: usize = 1 << 20;

/// The slot of `ite(f, g, h)` in a [`Bools::memo`] of `len` slots.
#[inline]
fn memo_slot(f: Bool, g: Bool, h: Bool, len: usize) -> usize {
    let x = (u64::from(f.0) | u64::from(g.0) << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(h.0).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    ((x ^ (x >> 29)) as usize) & (len - 1)
}

/// What [`Bools::meet`] found out about one [`Bools`], for its later calls:
/// the conditions no lane satisfies, and the case splits it took to find
/// that out of each.
#[derive(Debug, Default)]
pub struct Meets {
    pub(super) none: Map<Box<[u32]>, usize>,
}

/// Reduced ordered binary decision diagrams over [`Atom`]s.
#[derive(Debug, Clone)]
pub struct Bools {
    /// (variable, low, high); nodes 0 and 1 are the constants.
    pub(super) nodes: Vec<(u32, Bool, Bool)>,
    /// Every node but the constants, found by its (variable, low, high): an open-addressed
    /// table, at most half full, of node numbers with the top bits of their hash above them
    /// ([`unique_slot`]; 0, which names a constant, is an empty slot).
    unique: Vec<u32>,
    /// The results of [`Self::ite`] lately asked for, `[f, g, h, result]`, an entry by the
    /// hash of its arguments that a later one overwrites (`u32::MAX`: empty). A result it lost
    /// is made again from nodes that are all still in `unique`, so it makes no new node: the
    /// nodes and their numbers are those of a memo that forgets nothing.
    memo: Vec<[u32; 4]>,
    /// Results stored in `memo` since it last grew.
    memo_stored: usize,
    atoms: Vec<Atom>,
    /// Reverse-postorder index of the block that defines each atom.
    born: Vec<usize>,
    ids: Map<Atom, u32>,
    pub(super) overflow: bool,
}

impl Bools {
    pub(super) fn new() -> Self {
        Bools {
            nodes: vec![
                (TERMINAL, Bool::FALSE, Bool::FALSE),
                (TERMINAL, Bool::TRUE, Bool::TRUE),
            ],
            unique: vec![0; UNIQUE_MIN],
            memo: vec![[u32::MAX; 4]; MEMO_MIN],
            memo_stored: 0,
            atoms: Vec::new(),
            born: Vec::new(),
            ids: Map::default(),
            overflow: false,
        }
    }

    /// `Bools::new()` in place, keeping the capacity of every table (never iterated, so
    /// their room changes no result).
    pub(super) fn clear(&mut self) {
        self.nodes.truncate(2);
        self.unique.fill(0);
        self.memo.fill([u32::MAX; 4]);
        self.memo_stored = 0;
        self.atoms.clear();
        self.born.clear();
        self.ids.clear();
        self.overflow = false;
    }

    #[cfg(test)]
    fn same_nodes(&self) -> Self {
        Bools {
            nodes: self.nodes.clone(),
            unique: self.unique.clone(),
            memo: vec![[u32::MAX; 4]; MEMO_MIN],
            memo_stored: 0,
            atoms: self.atoms.clone(),
            born: self.born.clone(),
            ids: self.ids.clone(),
            overflow: self.overflow,
        }
    }

    /// The atom tested at the top of `b` and the results when it is false
    /// and true; `None` for the constants.
    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        (v != TERMINAL).then(|| (self.atoms[v as usize], lo, hi))
    }

    /// The atoms `b` depends on, in variable order.
    pub fn support(&self, b: Bool) -> Vec<Atom> {
        let mut vars = self.vars(b);
        vars.sort_unstable();
        vars.into_iter().map(|v| self.atoms[v as usize]).collect()
    }

    fn vars(&self, b: Bool) -> Vec<u32> {
        let mut seen: Set<Bool> = Set::default();
        let mut have: Set<u32> = Set::default();
        let (mut vars, mut stack) = (Vec::new(), vec![b]);
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = self.nodes[b.0 as usize];
            if v == TERMINAL || !seen.insert(b) {
                continue;
            }
            if have.insert(v) {
                vars.push(v);
            }
            stack.extend([lo, hi]);
        }
        vars
    }

    pub(super) fn atom(&mut self, atom: Atom, born: usize) -> Bool {
        let v = *self.ids.entry(atom).or_insert_with(|| {
            self.atoms.push(atom);
            self.born.push(born);
            (self.atoms.len() - 1) as u32
        });
        self.mk(v, Bool::FALSE, Bool::TRUE)
    }

    fn mk(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        if lo == hi {
            return lo;
        }
        let h = unique_hash(v, lo, hi);
        let tag = unique_slot(h, Bool::FALSE);
        let mask = self.unique.len() - 1;
        let mut at = h as usize & mask;
        loop {
            let slot = self.unique[at];
            if slot == 0 {
                break;
            }
            let b = Bool(slot & ((1 << NODE_BITS) - 1));
            if slot ^ b.0 == tag && self.nodes[b.0 as usize] == (v, lo, hi) {
                return b;
            }
            at = (at + 1) & mask;
        }
        if self.nodes.len() >= MAX_NODES {
            // The caller fails once it sees `overflow`.
            self.overflow = true;
            return Bool::FALSE;
        }
        let b = Bool(self.nodes.len() as u32);
        self.nodes.push((v, lo, hi));
        if 2 * (self.nodes.len() - 2) > self.unique.len() {
            self.remake_unique(2 * self.unique.len());
        } else {
            self.unique[at] = unique_slot(h, b);
        }
        b
    }

    /// `unique` made again, with `slots` slots, from `nodes`.
    fn remake_unique(&mut self, slots: usize) {
        self.unique.clear();
        self.unique.resize(slots, 0);
        let mask = slots - 1;
        for (b, &(v, lo, hi)) in self.nodes.iter().enumerate().skip(2) {
            let h = unique_hash(v, lo, hi);
            let mut at = h as usize & mask;
            while self.unique[at] != 0 {
                at = (at + 1) & mask;
            }
            self.unique[at] = unique_slot(h, Bool(b as u32));
        }
    }

    /// Cofactors of `b` for `v`, which is `b`'s top variable or above it.
    pub(super) fn split(&self, b: Bool, v: u32) -> (Bool, Bool) {
        match self.nodes[b.0 as usize] {
            (bv, lo, hi) if bv == v => (lo, hi),
            _ => (b, b),
        }
    }

    pub(super) fn ite(&mut self, f: Bool, g: Bool, h: Bool) -> Bool {
        if f == Bool::TRUE || g == h {
            return g;
        }
        if f == Bool::FALSE {
            return h;
        }
        if (g, h) == (Bool::TRUE, Bool::FALSE) {
            return f;
        }
        let slot = memo_slot(f, g, h, self.memo.len());
        let e = self.memo[slot];
        if e[0] == f.0 && e[1] == g.0 && e[2] == h.0 {
            return Bool(e[3]);
        }
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(f).min(top(g)).min(top(h));
        let ((f0, f1), (g0, g1), (h0, h1)) = (self.split(f, v), self.split(g, v), self.split(h, v));
        let lo = self.ite(f0, g0, h0);
        let hi = self.ite(f1, g1, h1);
        let r = self.mk(v, lo, hi);
        self.memo_stored += 1;
        if self.memo_stored * 8 > self.memo.len() && self.memo.len() < MEMO_MAX {
            let grown = (self.memo.len() * 4).min(MEMO_MAX);
            let old = std::mem::replace(&mut self.memo, vec![[u32::MAX; 4]; grown]);
            for e in old.into_iter().filter(|e| e[0] != u32::MAX) {
                let at = memo_slot(Bool(e[0]), Bool(e[1]), Bool(e[2]), self.memo.len());
                self.memo[at] = e;
            }
            self.memo_stored = 0;
        }
        let slot = memo_slot(f, g, h, self.memo.len());
        self.memo[slot] = [f.0, g.0, h.0, r.0];
        r
    }

    pub(super) fn and(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, b, Bool::FALSE)
    }

    pub(super) fn or(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, Bool::TRUE, b)
    }

    pub(super) fn not(&mut self, a: Bool) -> Bool {
        self.ite(a, Bool::FALSE, Bool::TRUE)
    }

    pub(super) fn xor(&mut self, a: Bool, b: Bool) -> Bool {
        let nb = self.not(b);
        self.ite(a, nb, b)
    }

    /// Whether some lane can satisfy every `(b, holds)` of `all` at once:
    /// `b` where `holds`, its negation where not. Yes when the search grows
    /// too large to finish.
    pub fn meet(&self, all: &[(Bool, bool)]) -> bool {
        self.meet_seen(all, &mut Meets::default())
    }

    /// [`Self::meet`], which looks up in `seen` what earlier calls on these
    /// `Bools` found out and adds what it finds. The answer is the one
    /// `meet` gives.
    pub fn meet_seen(&self, all: &[(Bool, bool)], seen: &mut Meets) -> bool {
        self.meet_within(all, MAX_MEET, seen)
    }

    /// [`Self::meet_seen`] with `budget` case splits.
    pub(super) fn meet_within(&self, all: &[(Bool, bool)], mut budget: usize, seen: &mut Meets) -> bool {
        let mut work = all
            .iter()
            .map(|&(b, holds)| b.0 << 1 | u32::from(holds))
            .collect();
        self.meet_in(0, &mut work, &mut budget, seen)
    }

    pub(super) fn meet_in(
        &self,
        at: usize,
        work: &mut Vec<u32>,
        budget: &mut usize,
        seen: &mut Meets,
    ) -> bool {
        // Constants either fail or say nothing.
        let mut kept = at;
        for i in at..work.len() {
            let (b, holds) = (work[i] >> 1, work[i] & 1 != 0);
            if b > Bool::TRUE.0 {
                work[kept] = work[i];
                kept += 1;
            } else if (b == Bool::TRUE.0) != holds {
                work.truncate(at);
                return false;
            }
        }
        work.truncate(kept);
        if kept == at || *budget == 0 {
            work.truncate(at);
            return true;
        }
        // As a set: neither order nor repeats change the search.
        work[at..].sort_unstable();
        let mut end = at + 1;
        for i in at + 1..kept {
            if work[i] != work[end - 1] {
                work[end] = work[i];
                end += 1;
            }
        }
        work.truncate(end);
        if let Some(&splits) = seen.none.get(&work[at..]) {
            let within = splits <= *budget;
            *budget = budget.saturating_sub(splits);
            work.truncate(at);
            return !within;
        }
        let before = *budget;
        *budget -= 1;
        let top = |code: u32| self.nodes[(code >> 1) as usize].0;
        let v = work[at..].iter().map(|&c| top(c)).min().expect("not empty");
        let mut found = false;
        for value in [false, true] {
            for i in at..end {
                let (lo, hi) = self.split(Bool(work[i] >> 1), v);
                work.push((if value { hi } else { lo }).0 << 1 | work[i] & 1);
            }
            if self.meet_in(end, work, budget, seen) {
                found = true;
                break;
            }
        }
        if !found && seen.none.len() < MAX_MEETS {
            seen.none.insert(work[at..end].into(), before - *budget);
        }
        work.truncate(at);
        found
    }

    pub(super) fn implies(&mut self, a: Bool, b: Bool) -> bool {
        let nb = self.not(b);
        self.and(a, nb) == Bool::FALSE
    }

    /// `b` with every atom born at reverse-postorder index `from` or later
    /// existentially quantified: what still holds once those are redefined.
    pub(super) fn forget(&mut self, b: Bool, from: usize, memo: &mut Map<Bool, Bool>) -> Bool {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.forget(lo, from, memo);
        let hi = self.forget(hi, from, memo);
        let r = if self.born[v as usize] >= from {
            self.or(lo, hi)
        } else {
            self.mk(v, lo, hi)
        };
        memo.insert(b, r);
        r
    }

    fn restrict(&mut self, b: Bool, v: u32, value: bool, memo: &mut Map<Bool, Bool>) -> Bool {
        let (bv, lo, hi) = self.nodes[b.0 as usize];
        if bv == TERMINAL || bv > v {
            return b;
        }
        if bv == v {
            return if value { hi } else { lo };
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let l = self.restrict(lo, v, value, memo);
        let h = self.restrict(hi, v, value, memo);
        let r = self.mk(bv, l, h);
        memo.insert(b, r);
        r
    }

    /// `b` with each atom that `known` decides replaced by its value.
    pub(super) fn given(&mut self, mut b: Bool, known: Bool) -> Bool {
        let mut memo: Map<Bool, Bool> = Map::default();
        for v in self.vars(b) {
            let x = self.mk(v, Bool::FALSE, Bool::TRUE);
            let nx = self.not(x);
            if self.implies(known, x) {
                memo.clear();
                b = self.restrict(b, v, true, &mut memo);
            } else if self.implies(known, nx) {
                memo.clear();
                b = self.restrict(b, v, false, &mut memo);
            }
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    struct Reference {
        nodes: Vec<(u32, u32, u32)>,
        unique: HashMap<(u32, u32, u32), u32>,
        memo: HashMap<(u32, u32, u32), u32>,
    }

    impl Reference {
        fn new() -> Self {
            Reference {
                nodes: vec![(TERMINAL, 0, 0), (TERMINAL, 1, 1)],
                unique: HashMap::new(),
                memo: HashMap::new(),
            }
        }

        fn mk(&mut self, v: u32, lo: u32, hi: u32) -> u32 {
            if lo == hi {
                return lo;
            }
            if let Some(&b) = self.unique.get(&(v, lo, hi)) {
                return b;
            }
            let b = self.nodes.len() as u32;
            self.nodes.push((v, lo, hi));
            self.unique.insert((v, lo, hi), b);
            b
        }

        fn ite(&mut self, f: u32, g: u32, h: u32) -> u32 {
            if f == 1 || g == h {
                return g;
            }
            if f == 0 {
                return h;
            }
            if (g, h) == (1, 0) {
                return f;
            }
            if let Some(&r) = self.memo.get(&(f, g, h)) {
                return r;
            }
            let top = |b: u32| self.nodes[b as usize].0;
            let v = top(f).min(top(g)).min(top(h));
            let split = |s: &Self, b: u32| match s.nodes[b as usize] {
                (bv, lo, hi) if bv == v => (lo, hi),
                _ => (b, b),
            };
            let ((f0, f1), (g0, g1), (h0, h1)) = (split(self, f), split(self, g), split(self, h));
            let lo = self.ite(f0, g0, h0);
            let hi = self.ite(f1, g1, h1);
            let r = self.mk(v, lo, hi);
            self.memo.insert((f, g, h), r);
            r
        }
    }

    fn same_as_reference(b: &mut Bools, seed: u64, atoms: u32, steps: usize, wipe: usize) {
        let mut state = seed;
        let mut r = Reference::new();
        let mut pool: Vec<Bool> = vec![Bool::FALSE, Bool::TRUE];
        for a in 0..atoms {
            let x = b.atom(Atom::Lane(Value(a)), a as usize);
            assert_eq!(x.0, r.mk(a, 0, 1));
            pool.push(x);
        }
        for step in 1..=steps {
            let mut pick = || pool[next(&mut state) as usize % pool.len()];
            let (f, g, h) = (pick(), pick(), pick());
            let (got, want) = match next(&mut state) % 4 {
                0 => (b.and(f, g), r.ite(f.0, g.0, 0)),
                1 => (b.or(f, g), r.ite(f.0, 1, g.0)),
                2 => {
                    let ng = r.ite(g.0, 0, 1);
                    (b.xor(f, g), r.ite(f.0, ng, g.0))
                }
                _ => (b.ite(f, g, h), r.ite(f.0, g.0, h.0)),
            };
            assert_eq!(got.0, want, "step {step}");
            pool.push(got);
            if step % wipe == 0 {
                b.memo.fill([u32::MAX; 4]);
            }
            if r.nodes.len() > MAX_NODES / 8 {
                break;
            }
        }
        let nodes: Vec<(u32, u32, u32)> =
            b.nodes.iter().map(|&(v, lo, hi)| (v, lo.0, hi.0)).collect();
        assert_eq!(nodes, r.nodes);
        assert!(!b.overflow);
    }

    fn unique_holds_every_node(b: &mut Bools) {
        let count = b.nodes.len();
        for n in 2..count {
            let (v, lo, hi) = b.nodes[n];
            assert_eq!(b.mk(v, lo, hi), Bool(n as u32));
        }
        assert_eq!(b.nodes.len(), count, "a node made again");
        let mut held = vec![false; count];
        for &slot in b.unique.iter().filter(|&&s| s != 0) {
            let n = (slot & ((1 << NODE_BITS) - 1)) as usize;
            let (v, lo, hi) = b.nodes[n];
            let want = unique_slot(unique_hash(v, lo, hi), Bool(n as u32));
            assert_eq!(slot, want, "node {n} mistagged");
            let again = std::mem::replace(&mut held[n], true);
            assert!(!again, "node {n} held twice");
        }
        assert!(!held[0] && !held[1], "a constant held");
        assert!(held[2..].iter().all(|&h| h), "a node not held");
        let (used, slots) = (count - 2, b.unique.len());
        assert!(2 * used <= slots, "{used} nodes in {slots} slots");
    }

    #[test]
    fn nodes_are_numbered_as_with_maps() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0x9E37_79B9_7F4A_7C15, 12, 20_000, usize::MAX);
        assert!(b.nodes.len() > 16 * UNIQUE_MIN, "{} nodes", b.nodes.len());
        assert!(b.memo.len() > MEMO_MIN);
        unique_holds_every_node(&mut b);
    }

    #[test]
    fn a_memo_that_forgets_makes_no_other_node() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0xD1B5_4A32_D192_ED03, 10, 5_000, 7);
        unique_holds_every_node(&mut b);
    }

    #[test]
    fn cleared_is_new() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0xA076_1D64_78BD_642F, 12, 10_000, usize::MAX);
        b.clear();
        assert_eq!(b.nodes.len(), 2);
        assert!(b.unique.iter().all(|&s| s == 0) && b.memo.iter().all(|e| e[0] == u32::MAX));
        same_as_reference(&mut b, 0xE703_7ED1_A0B4_28DB, 9, 4_000, usize::MAX);
        unique_holds_every_node(&mut b);
        let mut fresh = Bools::new();
        same_as_reference(&mut fresh, 0xE703_7ED1_A0B4_28DB, 9, 4_000, usize::MAX);
        assert_eq!(b.nodes, fresh.nodes);
    }

    #[test]
    fn same_nodes_keeps_the_numbering() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0x8EBC_6AF0_9C88_C6E3, 8, 3_000, usize::MAX);
        let mut c = b.same_nodes();
        unique_holds_every_node(&mut c);
        let n = b.nodes.len() as u32;
        let (x, y) = (Bool(n - 1), Bool(n - 2));
        assert_eq!(b.xor(x, y), c.xor(x, y));
        assert_eq!(b.nodes, c.nodes);
    }
}
