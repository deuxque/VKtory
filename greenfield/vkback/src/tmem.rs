//! Title memory on the GPU through umem: ranges are committed at the title's
//! own addresses (so the CPU address is the title address), filled from the
//! capture (sparse restore) and reached by buffer device address.
use frame::scan::Scan;
use std::collections::BTreeMap;
use std::sync::Arc;
use umem::{Block, Memory};

const PAGE: u64 = 64 << 10;

pub struct TitleMemory {
    pub m: Arc<Memory>,
    blocks: Vec<Block>,
    /// Committed ranges (start -> end).
    committed: BTreeMap<u64, u64>,
    /// CPU writes (MEMORY/SAME events) after the restore, applied as the replay reaches their sequence number.
    pending: Vec<(u64, u64, Vec<u8>)>,
    next: usize,
    pub applied_bytes: u64,
}

/// Merges ranges, aligned out to 64 KiB.
pub fn merge(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = ranges.iter().filter(|r| r.1 > 0).map(|&(a, n)| (a & !(PAGE - 1), (a + n + PAGE - 1) & !(PAGE - 1))).collect();
    v.sort();
    let mut out: Vec<(u64, u64)> = vec![];
    for (s, e) in v {
        match out.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

#[inline]
fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(27)
}

#[inline]
fn fold_run(h: u64, off: u64, backing: u64, len: u64) -> u64 {
    let h = if h == 0 { 0xcbf2_9ce4_8422_2325 } else { h };
    mix(mix(mix(h, off), backing), len)
}

/// Zero-allocation fingerprint of the currently mapped `(title_offset, backing_addr, len)` runs
/// across `[addr, addr + len)`. Contiguous runs (adjacent in both title offset and backing address)
/// are coalesced so split vs. merged lookups hash identically, while gaps, offset moves, or
/// in-place backing-page swaps (`CopyPageMappingsBatchX`) produce distinct fingerprints.
/// Returns `0` when no page in `[addr, addr + len)` is mapped.
pub(crate) fn fingerprint_runs(addr: u64, len: u64, mut backing: impl FnMut(u64) -> Option<(u64, u64)>) -> u64 {
    const TEX_PAGE: u64 = crate::texwatch::PAGE;
    let mut h = 0u64;
    let mut run: Option<(u64, u64, u64)> = None;
    let mut at = 0u64;
    while at < len {
        let Some((b, remaining)) = backing(addr + at) else {
            at = ((addr + at) / TEX_PAGE + 1) * TEX_PAGE - addr;
            continue;
        };
        let n = remaining.max(1).min(len - at);
        match run {
            Some((off, bs, rl)) if off + rl == at && bs + rl == b => {
                run = Some((off, bs, rl + n));
            }
            prev => {
                if let Some((off, bs, rl)) = prev {
                    h = fold_run(h, off, bs, rl);
                }
                run = Some((at, b, n));
            }
        }
        at += n;
    }
    if let Some((off, bs, rl)) = run {
        h = fold_run(h, off, bs, rl);
        if h == 0 { 1 } else { h }
    } else {
        0
    }
}

impl TitleMemory {
    pub fn new(m: Arc<Memory>) -> TitleMemory {
        TitleMemory { m, blocks: vec![], committed: BTreeMap::new(), pending: vec![], next: 0, applied_bytes: 0 }
    }

    pub fn is_committed(&self, addr: u64, len: u64) -> bool {
        match self.committed.range(..=addr).next_back() {
            Some((_, &e)) => addr + len.max(1) <= e,
            None => false,
        }
    }

    /// Collects the CPU writes of (from_seq, to_seq] that hit committed memory.
    pub fn collect_writes(&mut self, scan: &Scan, from_seq: u64, to_seq: u64) -> Result<(u64, usize), String> {
        use std::os::unix::fs::FileExt;
        use vicrec::event::{Parsed, Reader};
        let same = std::fs::File::open(scan.folder.join("same.bin")).ok();
        let mut r = Reader::open(&scan.folder.join("events.bin")).map_err(|e| e.to_string())?;
        let committed = self.committed.clone();
        let mut out: Vec<(u64, u64, Vec<u8>)> = vec![];
        let mut bytes = 0u64;
        let mut buf = Vec::new();
        let clip = |addr: u64, data: &[u8], seq: u64, out: &mut Vec<(u64, u64, Vec<u8>)>, bytes: &mut u64| {
            let end = addr + data.len() as u64;
            // committed ranges overlapping [addr, end)
            for (&s, &e) in committed.range(..end).rev().take(64) {
                if e <= addr {
                    break;
                }
                let (a, b) = (addr.max(s), end.min(e));
                if a < b {
                    out.push((seq, a, data[(a - addr) as usize..(b - addr) as usize].to_vec()));
                    *bytes += b - a;
                }
            }
        };
        r.for_each(|e| {
            if e.seq > to_seq {
                return false;
            }
            if e.seq <= from_seq {
                return true;
            }
            match e.parse() {
                Parsed::Memory { addr, data } => clip(addr, data, e.seq, &mut out, &mut bytes),
                Parsed::Same { addr, len, offset, .. } => {
                    if let Some(f) = &same {
                        buf.resize(len as usize, 0);
                        if f.read_exact_at(&mut buf, offset).is_ok() {
                            clip(addr, &buf, e.seq, &mut out, &mut bytes);
                        }
                    }
                }
                _ => {}
            }
            true
        })
        .map_err(|e| e.to_string())?;
        out.sort_by_key(|x| x.0);
        let n = out.len();
        self.pending = out;
        self.next = 0;
        Ok((bytes, n))
    }

    /// Whether CPU writes up to `seq` are still waiting to be applied.
    pub fn pending_until(&self, seq: u64) -> bool {
        self.pending.get(self.next).is_some_and(|w| w.0 <= seq)
    }

    /// Applies the collected CPU writes up to `seq` (called before a submit).
    pub fn apply_until(&mut self, seq: u64) -> u64 {
        let mut n = 0;
        while let Some((s, a, d)) = self.pending.get(self.next) {
            if *s > seq {
                break;
            }
            unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), *a as *mut u8, d.len()) };
            n += d.len() as u64;
            self.next += 1;
        }
        self.applied_bytes += n;
        n
    }

    /// (buffer, offset in it, device address) of a title address.
    pub fn locate(&self, addr: u64) -> Option<umem::GpuLocation> {
        self.m.locate(addr as usize)
    }

    /// `locate` for a range of `len` bytes: `remaining` reaches as far as the range stays one GPU range
    /// (`Memory::span_of`: the sparse window, or the mappings that follow in the same buffer object). Pool views are
    /// mapped 64 KiB at a time, so `locate`'s mapping ends long before the bytes behind it stop being the title's next bytes; a buffer view bound with that length
    /// read 0 past the first 64 KiB (vk36: 3.58M views cut, the culling's instance table among them).
    pub fn locate_span(&self, addr: u64, len: u64) -> Option<umem::GpuLocation> {
        // Every caller sets up a read (or write) of these bytes for the work being recorded (map-order counter).
        crate::maporder::check(addr, len, crate::maporder::SPAN);
        self.m.locate_span(addr as usize, len)
    }

    pub fn device_address(&self, addr: u64) -> Option<u64> {
        self.locate(addr).map(|l| l.device_address)
    }

    /// (backing address, bytes left in the mapping) of a title address (`Memory::backing_of`): the same value for
    /// every view of the same pages, in sparse-window mode too. The identity `texwatch` matches writes by.
    pub fn backing(&self, addr: u64) -> Option<(u64, u64)> {
        self.m.backing_of(addr as usize)
    }

    /// The backing ranges (address, length) of title memory [addr, addr + len), joined where they continue;
    /// None when part of it is not umem memory.
    pub fn backing_ranges(&self, addr: u64, len: u64) -> Option<Vec<(u64, u64)>> {
        let mut out: Vec<(u64, u64)> = vec![];
        let mut at = 0u64;
        while at < len {
            let (b, remaining) = self.backing(addr + at)?;
            let n = remaining.max(1).min(len - at);
            match out.last_mut() {
                Some((s, l)) if *s + *l == b => *l += n,
                _ => out.push((b, n)),
            }
            at += n;
        }
        Some(out)
    }

    /// `backing_ranges` of the parts of [addr, addr + len) that are umem memory now, the rest left out (looked for
    /// page by page, 64 KiB): what the write matching can know of a texture whose refill was refused because part
    /// of it is missing (`texwatch`).
    pub fn backing_held(&self, addr: u64, len: u64) -> Vec<(u64, u64)> {
        const PAGE: u64 = crate::texwatch::PAGE;
        let mut out: Vec<(u64, u64)> = vec![];
        let mut at = 0u64;
        while at < len {
            let Some((b, remaining)) = self.backing(addr + at) else {
                at = ((addr + at) / PAGE + 1) * PAGE - addr;
                continue;
            };
            let n = remaining.max(1).min(len - at);
            match out.last_mut() {
                Some((s, l)) if *s + *l == b => *l += n,
                _ => out.push((b, n)),
            }
            at += n;
        }
        out
    }

    /// Fingerprint of the mapped `(title_offset, backing_addr, len)` runs of `[addr, addr + len)`
    /// for [`crate::texwatch::TexWatch::partial_unchanged`], with zero heap allocations.
    pub fn backing_fingerprint(&self, addr: u64, len: u64) -> u64 {
        fingerprint_runs(addr, len, |a| self.backing(a))
    }
}

impl Drop for TitleMemory {
    fn drop(&mut self) {
        for b in self.blocks.drain(..) {
            let _ = self.m.decommit(&b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_runs_empty_is_zero() {
        assert_eq!(fingerprint_runs(0x5_0000_0000, 0x8_0000, |_| None), 0);
        assert_eq!(fingerprint_runs(0x5_0000_0000, 0, |_| Some((0x1000_0000, PAGE))), 0);
    }

    #[test]
    fn fingerprint_runs_coalesces_contiguous_and_separates_gaps() {
        let base = 0x5_0000_0000u64;
        let split = fingerprint_runs(base, 2 * PAGE, |a| {
            let off = a - base;
            Some((0x1000_0000 + off, PAGE))
        });
        let merged = fingerprint_runs(base, 2 * PAGE, |a| {
            let off = a - base;
            Some((0x1000_0000 + off, 2 * PAGE - off))
        });
        assert_ne!(split, 0);
        assert_eq!(split, merged, "contiguous split vs merged lookups must match");

        // Page 0 and page 2 mapped to contiguous backing with an unmapped hole at page 1
        // must not coalesce into the same fingerprint as pages 0 and 1 mapped contiguously.
        let with_hole = fingerprint_runs(base, 3 * PAGE, |a| match a - base {
            0 => Some((0x1000_0000, PAGE)),
            x if x == 2 * PAGE => Some((0x1000_0000 + PAGE, PAGE)),
            _ => None,
        });
        assert_ne!(split, with_hole, "unmapped hole between pages must change fingerprint");
    }

    #[test]
    fn fingerprint_runs_distinguishes_offset_and_backing_for_same_byte_count() {
        let base = 0x5_0000_0000u64;
        // Same 64 KiB mapped count: page 0 at backing B1 vs page 0 swapped in place to backing B2.
        let p0_b1 = fingerprint_runs(base, 8 * PAGE, |a| (a == base).then_some((0x2000_0000, PAGE)));
        let p0_b2 = fingerprint_runs(base, 8 * PAGE, |a| (a == base).then_some((0x2001_0000, PAGE)));
        assert_ne!(p0_b1, p0_b2, "in-place backing-page swap with identical byte sum must change fingerprint");

        // Same 64 KiB mapped count and same backing B1, moved from page 0 to page 1.
        let p1_b1 = fingerprint_runs(base, 8 * PAGE, |a| (a == base + PAGE).then_some((0x2000_0000, PAGE)));
        assert_ne!(p0_b1, p1_b1, "moving mapped page to a different title offset must change fingerprint");
    }
}
