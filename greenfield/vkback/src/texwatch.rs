//! Live: which textures filled from title memory must be filled again, from the writes the PE
//! side reports (no per-frame polling, no hashing).
//!
//! The D3D12 path (`victory-gpu` texture.rs) detiles a texture again when a page of its memory
//! was written since the last detiling: the kernel's write watch, or, for views and umem memory,
//! the guards (64 KiB blocks made read-only, a fault handler that notes the first write). Here the
//! PE side keeps those guards over the ranges we ask for ([`GUARD_REQUESTS`], fetched through
//! `OP_LIVE_GUARDS`) and pushes what was written into the event stream (`vicrec::event::WRITTEN`):
//! guard faults, the kernel's writes (file reads, DirectStorage into addresses), remappings, and
//! DirectStorage's writes into physical pages (reported at the pool window's address).
//!
//! A written range is matched twice: by title address (the texture's own view), and by backing
//! address through umem (`TitleMemory::backing`: the page's place in its buffer object), so a write
//! through another view of the same pages (the pool window) finds the texture too. Not by `locate`'s
//! device address: in sparse-window mode every view has its own (bias + title address).
//!
//! A refill that is refused or fails (part of the texture's memory is not umem's at that moment:
//! the title holds a prefix of the chain; a staging buffer could not be made) keeps the texture on
//! the list: it is tried again by [`crate::backoff`]'s rule ([`TexWatch::refused`]), and at most
//! once a present however often its memory is reported written. Before 2026-11-28 the texture
//! left the dirty set with the failed try and waited for the next write report, which often never
//! matched (the pool-window writes are matched by backing address, and the backing ranges were
//! those of the last fill that worked): stale textures (audit A1).
use crate::fx::HashMap;
use std::collections::BTreeSet;
use std::sync::Mutex;

/// Matching unit: the console's page, the guards' block.
pub const PAGE: u64 = 64 << 10;
/// Set in a request's length: stop guarding the range (the texture went).
pub const UNGUARD: u64 = 1 << 63;

/// Ranges (title address, length | [`UNGUARD`]) the PE side is to guard, taken by `OP_LIVE_GUARDS`.
pub static GUARD_REQUESTS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Takes up to `max` requests.
pub fn take_requests(max: usize) -> Vec<(u64, u64)> {
    let mut r = umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner());
    let n = r.len().min(max);
    r.drain(..n).collect()
}

struct Entry {
    title: (u64, u64),
    dev: Vec<(u64, u64)>,
}

#[derive(Default)]
pub struct TexWatch {
    by_title: HashMap<u64, Vec<u64>>,
    by_dev: HashMap<u64, Vec<u64>>,
    of: HashMap<u64, Entry>,
    /// Textures to fill again, in id order.
    pub dirty: BTreeSet<u64>,
    /// Textures whose last refill was refused or failed, and when each is tried again.
    retry: crate::backoff::Backoff,
    /// Refills refused or failed, of those the ones put off although written again (at most one
    /// try a present), and textures filled after such refusals (counters).
    pub put_off: (u64, u64, u64),
    /// Guard requests not yet published ([`TexWatch::publish`]).
    pub outbox: Vec<(u64, u64)>,
    /// Ranges reported written, textures marked by them, and of those the ones only the backing
    /// match found (written through another view; counters).
    pub reports: (u64, u64, u64),
    /// Textures shown without what their memory holds now, since when and how ([`Stale`]): the
    /// measure of row 5's garbage while pages arrive (texture-seconds, [`TexWatch::stale_report`]).
    stale: HashMap<u64, (std::time::Instant, Stale)>,
    /// Texture-seconds that ended, per [`Stale`] state (counters).
    stale_secs: [f64; 3],
    /// Fills from the mapped part of a texture's memory, zeros for the rest ([`TexWatch::partial`]; counter), and
    /// reads of one skipped because its mapped backing fingerprint did not change and nothing was written (counter).
    pub partial_fills: u64,
    pub partial_skipped: u64,
    /// Partly filled textures: fingerprint of their mapped `(title_offset, backing_addr, len)` runs at that fill.
    partial_held: HashMap<u64, u64>,
    /// Textures made dirty by their retry's time alone, no write reported since ([`TexWatch::tick`]), and those
    /// written while they waited (`take_dirty` hurried them: their next try is for a write).
    timer: std::collections::HashSet<u64>,
    hurried: std::collections::HashSet<u64>,
    /// Row 5 parity question: partly filled textures since their first partial fill, and whether a slot named
    /// them then; how long until a fill found all of their memory (ms: < 50, < 250, < 1000, < 5000, more), of
    /// those completed at a retry due by time alone (no write or page-map report) and those named; partly filled
    /// textures that went (destroyed, let go, superseded) before that (unnamed, named at their partial fill).
    partial_at: HashMap<u64, (std::time::Instant, bool)>,
    pub partial_done: [u64; 5],
    pub partial_done_timer: u64,
    pub partial_done_named: u64,
    pub partial_never: [u64; 2],
}

/// How a texture shows something other than what its memory holds now.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stale {
    /// No contents at all: its first fill was refused, the image holds what its memory held before
    /// (the arena's last tenant: uninitialized for the title).
    Empty = 0,
    /// An older fill: a refill was refused (part of its memory not mapped).
    Old = 1,
    /// Filled from the pages that are mapped, zeros for the others (victory-gpu's partly mapped
    /// texture, texture.rs `fill`): right where the title can read it, read again as pages come.
    Partial = 2,
}

/// Presents between two reads of a partly mapped texture while no write to it is reported, as
/// victory-gpu's `PARTIAL_EVERY` (texture.rs: 30). A write report brings it to the next present
/// (`Backoff::hurry`, victory-gpu's `VICTORY_PARTIAL_WRITTEN=1`, always on on its author's branch).
pub const PARTIAL_EVERY: u64 = 30;

fn pages(start: u64, len: u64) -> std::ops::Range<u64> {
    start / PAGE..(start + len.max(1)).div_ceil(PAGE)
}

fn unlink(map: &mut HashMap<u64, Vec<u64>>, start: u64, len: u64, id: u64) {
    for p in pages(start, len) {
        if let Some(v) = map.get_mut(&p) {
            v.retain(|&x| x != id);
            if v.is_empty() {
                map.remove(&p);
            }
        }
    }
}

impl TexWatch {
    /// Watches texture `id`: title memory `title` (address, length), its backing ranges `dev`.
    pub fn add(&mut self, id: u64, title: (u64, u64), dev: Vec<(u64, u64)>) {
        self.remove(id);
        for p in pages(title.0, title.1) {
            self.by_title.entry(p).or_default().push(id);
        }
        for &(a, n) in &dev {
            for p in pages(a, n) {
                self.by_dev.entry(p).or_default().push(id);
            }
        }
        self.outbox.push(title);
        self.of.insert(id, Entry { title, dev });
    }

    pub fn watched(&self, id: u64) -> bool {
        self.of.contains_key(&id)
    }

    pub fn len(&self) -> usize {
        self.of.len()
    }

    pub fn is_empty(&self) -> bool {
        self.of.is_empty()
    }

    /// The backing ranges changed (the texture was filled again after a remapping).
    pub fn set_dev(&mut self, id: u64, dev: Vec<(u64, u64)>) {
        let Some(e) = self.of.get_mut(&id) else { return };
        if e.dev == dev {
            return;
        }
        for &(a, n) in &e.dev {
            unlink(&mut self.by_dev, a, n, id);
        }
        for &(a, n) in &dev {
            for p in pages(a, n) {
                self.by_dev.entry(p).or_default().push(id);
            }
        }
        e.dev = dev;
    }

    /// No longer watched (destroyed, or written by the GPU: host-rendered from then on).
    pub fn remove(&mut self, id: u64) {
        let Some(e) = self.of.remove(&id) else { return };
        unlink(&mut self.by_title, e.title.0, e.title.1, id);
        for &(a, n) in &e.dev {
            unlink(&mut self.by_dev, a, n, id);
        }
        self.dirty.remove(&id);
        self.retry.done(id);
        self.stale_clear(id);
        self.partial_held.remove(&id);
        self.timer.remove(&id);
        self.hurried.remove(&id);
        if let Some((_, named)) = self.partial_at.remove(&id) {
            self.partial_never[usize::from(named)] += 1;
        }
        self.outbox.push((e.title.0, e.title.1 | UNGUARD));
    }

    /// `id` shows `how` from now on (kept since its first moment while the state stays the same).
    pub fn stale_mark(&mut self, id: u64, how: Stale) {
        let now = std::time::Instant::now();
        match self.stale.get(&id) {
            Some(&(_, h)) if h == how => {}
            Some(&(at, h)) => {
                self.stale_secs[h as usize] += now.duration_since(at).as_secs_f64();
                self.stale.insert(id, (now, how));
            }
            None => {
                self.stale.insert(id, (now, how));
            }
        }
    }

    /// `id` shows what its memory holds (filled), or is gone.
    pub fn stale_clear(&mut self, id: u64) {
        if let Some((at, h)) = self.stale.remove(&id) {
            self.stale_secs[h as usize] += at.elapsed().as_secs_f64();
        }
    }

    /// Texture-seconds per [`Stale`] state since the start (those still going counted up to now),
    /// and the textures in each state now.
    pub fn stale_report(&self) -> ([f64; 3], [usize; 3]) {
        let (mut secs, mut now) = (self.stale_secs, [0usize; 3]);
        for &(at, h) in self.stale.values() {
            secs[h as usize] += at.elapsed().as_secs_f64();
            now[h as usize] += 1;
        }
        (secs, now)
    }

    /// `id` was filled from the mapped part of its memory: read again in [`PARTIAL_EVERY`] presents,
    /// sooner when its memory is reported written (a page mapped there is reported as a write).
    /// `held`: backing fingerprint of the mapped runs at this fill ([`TexWatch::partial_unchanged`]).
    /// `named`: a slot names it now.
    pub fn partial(&mut self, id: u64, held: u64, named: bool) {
        if !self.of.contains_key(&id) {
            return;
        }
        self.partial_at.entry(id).or_insert((std::time::Instant::now(), named));
        self.partial_held.insert(id, held);
        self.partial_fills += 1;
        self.stale_mark(id, Stale::Partial);
        self.retry.after(id, PARTIAL_EVERY);
    }

    /// The present counter is at `now`: the refused textures whose next try is due are dirty again.
    pub fn tick(&mut self, now: u64) {
        let due = self.retry.due(now);
        for id in due.into_iter().filter(|id| self.of.contains_key(id)) {
            self.dirty.insert(id);
            if !self.hurried.remove(&id) {
                self.timer.insert(id);
            }
        }
    }

    /// `id` was filled with all of its memory there: if it had been partly filled, how long that took (counters).
    /// `timer`: this fill came at a retry due by time alone.
    pub fn partial_complete(&mut self, id: u64, timer: bool) {
        let Some((at, named)) = self.partial_at.remove(&id) else { return };
        let ms = at.elapsed().as_millis();
        let b = [50, 250, 1000, 5000].iter().position(|&l| ms < l).unwrap_or(4);
        self.partial_done[b] += 1;
        self.partial_done_timer += u64::from(timer);
        self.partial_done_named += u64::from(named);
    }

    /// Whether `id` is partly filled now.
    pub fn is_partial(&self, id: u64) -> bool {
        self.stale.get(&id).is_some_and(|&(_, h)| h == Stale::Partial)
    }

    /// Partly filled textures now that `named` says a slot names.
    pub fn partial_named_now(&self, named: impl Fn(u64) -> bool) -> usize {
        self.stale.iter().filter(|e| e.1 .1 == Stale::Partial && named(*e.0)).count()
    }

    /// Whether `id` is dirty only because its retry was due (no write reported since); forgets it.
    pub fn by_timer(&mut self, id: u64) -> bool {
        !self.timer.is_empty() && self.timer.remove(&id)
    }

    /// Whether partly filled `id` still has the same mapped backing fingerprint `held` as at its
    /// last fill (then nothing new to read: it waits [`PARTIAL_EVERY`] presents again, counted).
    pub fn partial_unchanged(&mut self, id: u64, held: u64) -> bool {
        if self.partial_held.get(&id) != Some(&held) {
            return false;
        }
        self.partial_skipped += 1;
        self.retry.after(id, PARTIAL_EVERY);
        true
    }

    /// The refill of `id` was refused or failed for a cause that can pass: it is tried again
    /// later (`backoff`: after 1, 2, 4 ... 64 presents). The tries that failed so far; 0 for a
    /// texture that is not watched (nothing brings it back).
    pub fn refused(&mut self, id: u64) -> u32 {
        if !self.of.contains_key(&id) {
            return 0;
        }
        self.put_off.0 += 1;
        self.retry.failed(id)
    }

    /// `id` was filled: no retry is owed. The tries that had failed before, if any.
    pub fn filled(&mut self, id: u64) -> Option<u32> {
        self.stale_clear(id);
        self.partial_held.remove(&id);
        self.hurried.remove(&id);
        let tries = self.retry.done(id)?;
        self.put_off.2 += 1;
        Some(tries)
    }

    /// Textures waiting for another try.
    pub fn refused_now(&self) -> usize {
        self.retry.len()
    }

    /// Ranges (CPU address, length) were written. `locate(addr)` gives the backing address of a
    /// CPU address and the bytes that follow it in the same piece. Returns textures newly dirty.
    pub fn written(&mut self, ranges: &[(u64, u64)], locate: impl Fn(u64) -> Option<(u64, u64)>) -> usize {
        let before = self.dirty.len();
        for &(start, len) in ranges {
            if len == 0 {
                continue;
            }
            self.reports.0 += 1;
            for p in pages(start, len) {
                if let Some(v) = self.by_title.get(&p) {
                    self.dirty.extend(v.iter().copied());
                    if !self.timer.is_empty() {
                        for id in v {
                            self.timer.remove(id);
                        }
                    }
                }
            }
            if self.by_dev.is_empty() {
                continue;
            }
            let by_title = self.dirty.len();
            let mut at = start;
            while at < start + len {
                let Some((dev, remaining)) = locate(at) else {
                    // Not umem memory: on to the next page.
                    at = (at / PAGE + 1) * PAGE;
                    continue;
                };
                let n = remaining.max(1).min(start + len - at);
                for p in pages(dev, n) {
                    if let Some(v) = self.by_dev.get(&p) {
                        self.dirty.extend(v.iter().copied());
                        if !self.timer.is_empty() {
                            for id in v {
                                self.timer.remove(id);
                            }
                        }
                    }
                }
                at += n;
            }
            self.reports.2 += (self.dirty.len() - by_title) as u64;
        }
        let n = self.dirty.len() - before;
        self.reports.1 += n as u64;
        n
    }

    /// The textures to fill now. One refused within this present waits for its next try (written
    /// again meanwhile: that try comes with the next present at the latest).
    pub fn take_dirty(&mut self) -> Vec<u64> {
        let all = std::mem::take(&mut self.dirty);
        if self.retry.is_empty() {
            return all.into_iter().collect();
        }
        let mut out = Vec::with_capacity(all.len());
        for id in all {
            if self.retry.waits(id) {
                self.retry.hurry(id);
                self.hurried.insert(id);
                self.put_off.1 += 1;
            } else {
                out.push(id);
            }
        }
        out
    }

    /// Hands the guard requests to the PE side.
    pub fn publish(&mut self) {
        if self.outbox.is_empty() {
            return;
        }
        umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner()).append(&mut self.outbox);
    }
}

/// Parses a `WRITTEN` event's payload: (address u64, length u64) pairs.
pub fn parse_written(p: &[u8]) -> Vec<(u64, u64)> {
    p.chunks_exact(16).map(|c| (u64::from_le_bytes(c[..8].try_into().unwrap()), u64::from_le_bytes(c[8..].try_into().unwrap()))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_at_the_title_address_marks_the_texture() {
        let mut w = TexWatch::default();
        w.add(7, (0x10_0000, 0x2_0000), vec![]);
        w.add(8, (0x20_0000, 0x1000), vec![]);
        assert_eq!(w.written(&[(0x11_0010, 4)], |_| None), 1);
        assert_eq!(w.take_dirty(), vec![7]);
        assert_eq!(w.written(&[(0x30_0000, 4)], |_| None), 0);
    }

    #[test]
    fn a_write_through_another_view_marks_the_texture_by_backing_address() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![(0xdead_0000, 0x1_0000)]);
        // The pool window at 0x9000_0000 shows the same pages.
        let locate = |a: u64| (0x9000_0000..0x9001_0000).contains(&a).then(|| (0xdead_0000 + (a - 0x9000_0000), 0x9001_0000 - a));
        assert_eq!(w.written(&[(0x9000_8000, 0x100)], locate), 1);
        assert_eq!(w.take_dirty(), vec![1]);
    }

    #[test]
    fn removed_textures_are_not_marked_and_are_unguarded() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![(0x5000_0000, 0x1_0000)]);
        w.written(&[(0x10_0000, 1)], |_| None);
        w.remove(1);
        assert!(w.dirty.is_empty());
        assert_eq!(w.written(&[(0x10_0000, 1)], |_| Some((0x5000_0000, 0x1_0000))), 0);
        assert_eq!(w.outbox, vec![(0x10_0000, 0x1_0000), (0x10_0000, 0x1_0000 | UNGUARD)]);
    }

    #[test]
    fn device_ranges_follow_a_refill() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![(0x5000_0000, 0x1_0000)]);
        w.set_dev(1, vec![(0x6000_0000, 0x1_0000)]);
        let at = |d: u64| move |_a: u64| Some((d, 0x1_0000));
        assert_eq!(w.written(&[(0x7000_0000, 1)], at(0x5000_0000)), 0);
        assert_eq!(w.written(&[(0x7000_0000, 1)], at(0x6000_0000)), 1);
    }

    /// Audit A1: a refused refill is not dropped; it comes back by itself, later each time, and
    /// a write report does not bring it back more than once a present.
    #[test]
    fn a_refused_refill_stays_on_the_list_and_is_tried_again() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        w.written(&[(0x10_0000, 1)], |_| None);
        assert_eq!(w.take_dirty(), vec![1]);
        assert_eq!(w.refused(1), 1);
        // The same present: written again (every Execute asks), not tried again.
        w.written(&[(0x10_0000, 1)], |_| None);
        assert!(w.take_dirty().is_empty());
        assert!(w.dirty.is_empty(), "a waiting texture must not keep the dirty set non-empty");
        // The next present: tried again without any report.
        w.tick(1);
        assert_eq!(w.take_dirty(), vec![1]);
        assert_eq!(w.refused(1), 2);
        w.tick(2);
        assert!(w.take_dirty().is_empty());
        w.tick(3);
        assert_eq!(w.take_dirty(), vec![1]);
        // Filled at last: no further try, and counted.
        assert_eq!(w.filled(1), Some(2));
        w.tick(100);
        assert!(w.take_dirty().is_empty());
        assert_eq!(w.put_off, (2, 1, 1));
        assert_eq!(w.refused_now(), 0);
    }

    #[test]
    fn a_write_report_brings_a_long_wait_to_the_next_present() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        for _ in 0..7 {
            w.refused(1);
        }
        w.tick(1);
        assert!(w.take_dirty().is_empty());
        w.written(&[(0x10_0000, 1)], |_| None);
        assert!(w.take_dirty().is_empty());
        w.tick(2);
        assert_eq!(w.take_dirty(), vec![1]);
    }

    #[test]
    fn a_removed_or_unwatched_texture_owes_no_retry() {
        let mut w = TexWatch::default();
        assert_eq!(w.refused(9), 0);
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        w.refused(1);
        w.remove(1);
        w.tick(10);
        assert!(w.take_dirty().is_empty() && w.refused_now() == 0);
        assert_eq!(w.filled(1), None);
    }

    /// A partly filled texture comes back after PARTIAL_EVERY presents, at once when written, and a
    /// full fill ends its stale time.
    #[test]
    fn a_partly_filled_texture_is_read_again_later_or_when_written() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        w.partial(1, 0x8000, false);
        w.tick(PARTIAL_EVERY - 1);
        assert!(w.take_dirty().is_empty());
        w.tick(PARTIAL_EVERY);
        assert_eq!(w.take_dirty(), vec![1]);
        assert!(w.by_timer(1) && w.partial_unchanged(1, 0x8000) && !w.partial_unchanged(1, 0x1_0000));
        w.partial(1, 0x8000, false);
        w.written(&[(0x10_0000, 1)], |_| None);
        assert!(w.take_dirty().is_empty());
        w.tick(PARTIAL_EVERY + 1);
        assert_eq!(w.take_dirty(), vec![1]);
        assert!(!w.by_timer(1), "brought by a write, not by the timer");
        assert_eq!(w.stale_report().1, [0, 0, 1]);
        w.filled(1);
        assert_eq!(w.stale_report().1, [0, 0, 0]);
        assert_eq!(w.partial_fills, 2);
    }

    #[test]
    fn partial_unchanged_detects_in_place_remap_fingerprint_change() {
        let mut w = TexWatch::default();
        let base = 0x5_0000_0000u64;
        w.add(1, (base, 8 * PAGE), vec![]);
        let fp1 = crate::tmem::fingerprint_runs(base, 8 * PAGE, |a| (a == base).then_some((0x2000_0000, PAGE)));
        let fp2 = crate::tmem::fingerprint_runs(base, 8 * PAGE, |a| (a == base).then_some((0x2001_0000, PAGE)));
        w.partial(1, fp1, true);
        w.tick(PARTIAL_EVERY);
        assert_eq!(w.take_dirty(), vec![1]);
        assert!(w.by_timer(1));
        assert!(w.partial_unchanged(1, fp1));
        assert_eq!(w.partial_skipped, 1);
        // After an in-place page swap (same 64 KiB total mapped bytes), timer retry must refill.
        assert!(!w.partial_unchanged(1, fp2));
        w.partial_complete(1, true);
        w.filled(1);
        assert_eq!(w.partial_done_timer, 1);
        assert_eq!(w.partial_done_named, 1);
    }

    #[test]
    fn payload_round_trip() {
        let mut p = vec![];
        for (a, n) in [(1u64, 2u64), (0x7fff_0000, 0x1_0000)] {
            p.extend_from_slice(&a.to_le_bytes());
            p.extend_from_slice(&n.to_le_bytes());
        }
        assert_eq!(parse_written(&p), vec![(1, 2), (0x7fff_0000, 0x1_0000)]);
    }
}
