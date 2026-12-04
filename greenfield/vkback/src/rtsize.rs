//! Memory report census (`UMEM_MEMREPORT`) of the GPU-written textures (render target, depth, UAV) in the arena:
//! our image's size next to the title's, their title address, the memory two of them share (by title address and by
//! the device memory behind it), and what umem has under them (committed, backed). Says how much VRAM binding them in
//! place over their title memory could save and which of them share memory (rtsize, 2026-12-01; memory-placement.md).

use crate::{img_bytes, ResourceDesc, VulkanBackend};
use crate::fx::HashMap;

/// One GPU-written texture of the census.
struct Target {
    /// Title address (0: no memory) or none: made without one.
    address: Option<u64>,
    /// The title's bytes: the console layout's data planes (`frame::texture::console_layout`), none without one.
    title: Option<u64>,
    /// Our image's memory (its arena piece: RADV's memory requirements) and `img_bytes`' estimate.
    ours: u64,
    estimate: u64,
    desc: ResourceDesc,
    /// The frame it was last a render or depth target in (`Targets::bound_in`).
    bound: Option<u64>,
}

/// Every pair of `spans` (start, length, owner) of two owners that overlap: the bytes each pair shares, summed over
/// its spans. Spans of one owner do not pair.
fn pairs(mut spans: Vec<(u64, u64, usize)>) -> HashMap<(usize, usize), u64> {
    spans.sort_unstable();
    let mut out: HashMap<(usize, usize), u64> = HashMap::default();
    for (i, &(s, l, a)) in spans.iter().enumerate() {
        let e = s + l;
        for &(s2, l2, b) in spans[i + 1..].iter().take_while(|r| r.0 < e) {
            if a != b {
                *out.entry((a.min(b), a.max(b))).or_default() += e.min(s2 + l2) - s2;
            }
        }
    }
    out
}

/// Bytes `ranges` (start, length) cover, each byte once.
fn union_len(ranges: &[(u64, u64)]) -> u64 {
    let mut v = ranges.to_vec();
    v.sort_unstable();
    let (mut total, mut end) = (0u64, 0u64);
    for (s, l) in v {
        let e = s + l;
        if e > end {
            total += e - s.max(end);
            end = e;
        }
    }
    total
}

const fn mb(b: u64) -> u64 {
    b >> 20
}

/// "N pairs X MB", and how many of them (and MB) `f` holds for, per label.
fn pair_line(p: &HashMap<(usize, usize), u64>, parts: &[(&str, &dyn Fn(usize, usize) -> bool)]) -> String {
    let mut s = format!("{} pairs {} MB", p.len(), mb(p.values().sum()));
    for (label, f) in parts {
        let (n, b) = p.iter().filter(|(k, _)| f(k.0, k.1)).fold((0, 0), |(n, s), (_, &b)| (n + 1, s + b));
        s += &format!(", {label} {n} ({} MB)", mb(b));
    }
    s
}

/// Alignment checked for an in-place optimal target in the census (64 KiB, RADV's 2D tile alignment).
const IN_PLACE_ALIGN: u64 = 64 << 10;

/// Why a GPU-written target did not fit in place in the census (`in_place_fit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NoFit {
    /// No umem memory mapped at the target's title address.
    NoMemory,
    /// RADV's memory requirement exceeds the title's data-plane size (or console layout unknown).
    Size,
    /// The contiguous single-chunk run at the address is shorter than RADV's memory requirement.
    Run,
    /// The chunk offset is not 64 KiB-aligned.
    Align,
}

/// Whether target `t` at `address` fits in place: `mem` gives `(chunk_offset, run_bytes)` from
/// `umem::Memory::memory_of`.
fn in_place_fit(t: &Target, address: u64, mem: &impl Fn(u64) -> Option<(u64, u64)>) -> Result<(), NoFit> {
    let (off, run) = mem(address).ok_or(NoFit::NoMemory)?;
    if t.title.is_none_or(|s| t.ours > s) {
        return Err(NoFit::Size);
    }
    if run < t.ours {
        return Err(NoFit::Run);
    }
    if off % IN_PLACE_ALIGN != 0 {
        return Err(NoFit::Align);
    }
    Ok(())
}

/// The census's in-place part: what fits, colour and depth apart, and why the others do not (rtinplace stage 0).
fn fit_line(all: &[Target], ranges: &[(usize, u64, u64)], mem: impl Fn(u64) -> Option<(u64, u64)>) -> String {
    let mut fit = [(0u32, 0u64); 2];
    let mut no: HashMap<(NoFit, bool), (u32, u64)> = HashMap::default();
    let mut size_only = (0u32, 0u64);
    for &(k, a, _) in ranges {
        let t = &all[k];
        let depth = t.desc.flags & 2 != 0;
        match in_place_fit(t, a, &mem) {
            Ok(()) => {
                fit[depth as usize].0 += 1;
                fit[depth as usize].1 += t.ours;
            }
            Err(e) => {
                let n = no.entry((e, depth)).or_default();
                n.0 += 1;
                n.1 += t.ours;
                if e == NoFit::Size && mem(a).is_some_and(|(off, run)| run >= t.ours && off % IN_PLACE_ALIGN == 0) {
                    size_only.0 += 1;
                    size_only.1 += t.ours;
                }
            }
        }
    }
    let mut s = format!("in place: fit colour {} ({} MB) depth {} ({} MB); not", fit[0].0, mb(fit[0].1), fit[1].0, mb(fit[1].1));
    for e in [NoFit::NoMemory, NoFit::Size, NoFit::Run, NoFit::Align] {
        let (c, d) = (no.get(&(e, false)).copied().unwrap_or_default(), no.get(&(e, true)).copied().unwrap_or_default());
        s += &format!(" {e:?} colour {} ({} MB) depth {} ({} MB),", c.0, mb(c.1), d.0, mb(d.1));
    }
    s + &format!(" size alone {} ({} MB)", size_only.0, mb(size_only.1))
}

impl VulkanBackend {
    /// Pairs of GPU-written textures with the same description over one physical page at different title
    /// addresses, and their shared MB. The stats line shows these too (the census needs UMEM_MEMREPORT).
    pub(crate) fn shared_same_desc(&self) -> (u64, u64) {
        let Some(tm) = self.tm.as_ref() else { return (0, 0) };
        let mut groups: Vec<(ResourceDesc, Vec<(u64, u64, usize)>)> = Vec::new();
        let mut owners: Vec<u64> = Vec::new();
        for (id, img) in &self.images {
            if img.desc.flags & 7 == 0 || !self.arena_of.contains_key(&img.image) {
                continue;
            }
            let Some(a) = self.targets.own(*id).filter(|&a| a != 0) else { continue };
            let len = frame::texture::console_layout(&img.desc).map(|l| l.size).unwrap_or_else(|| img_bytes(img));
            let mut pieces = vec![];
            tm.m.pieces(a, len, &mut pieces);
            if pieces.is_empty() {
                continue;
            }
            let index = owners.len();
            owners.push(a);
            if let Some((_, spans)) = groups.iter_mut().find(|(d, _)| *d == img.desc) {
                spans.extend(pieces.iter().map(|p| (p.backing, p.len, index)));
            } else {
                groups.push((img.desc, pieces.iter().map(|p| (p.backing, p.len, index)).collect()));
            }
        }
        let mut count = 0u64;
        let mut bytes = 0u64;
        for (_, spans) in groups {
            for ((a, b), n) in pairs(spans) {
                if owners[a] != owners[b] {
                    count += 1;
                    bytes += n;
                }
            }
        }
        (count, mb(bytes))
    }

    /// The census line (memory report, every few seconds: never per frame).
    pub(crate) fn rtsize_report(&self) -> String {
        let started = std::time::Instant::now();
        let all: Vec<Target> = self
            .images
            .iter()
            .filter(|(_, i)| i.desc.flags & 7 != 0)
            .filter_map(|(&id, i)| {
                let piece = self.arena_of.get(&i.image)?;
                let title = frame::texture::console_layout(&i.desc).map(|l| l.size);
                Some(Target { address: self.targets.own(id), title, ours: piece.2, estimate: img_bytes(i), desc: i.desc, bound: self.targets.bound_in(id) })
            })
            .collect();
        let sum = |f: &dyn Fn(&Target) -> Option<u64>| all.iter().filter_map(f).sum::<u64>();
        let (ours, est, title) = (sum(&|t| Some(t.ours)), sum(&|t| Some(t.estimate)), sum(&|t| t.title));
        let no_layout = all.iter().filter(|t| t.title.is_none()).count();
        let (larger, larger_b) = all.iter().filter_map(|t| t.title.filter(|&s| t.ours > s).map(|s| t.ours - s)).fold((0, 0), |(n, b), d| (n + 1, b + d));
        // Ours within the title's bytes: the size, at least, fits in place (alignment not looked at).
        let fits: u64 = all.iter().filter(|t| t.title.is_some_and(|s| t.ours <= s)).map(|t| t.ours).sum();
        let (smaller, smaller_b) = all.iter().filter_map(|t| t.title.filter(|&s| t.ours < s).map(|s| s - t.ours)).fold((0, 0), |(n, b), d| (n + 1, b + d));
        let count = |f: &dyn Fn(&Target) -> bool| {
            let v: Vec<&Target> = all.iter().filter(|t| f(t)).collect();
            format!("{} ({} MB ours)", v.len(), mb(v.iter().map(|t| t.ours).sum()))
        };
        let (none, zero) = (count(&|t| t.address.is_none()), count(&|t| t.address == Some(0)));
        // Title ranges: the texture's own address, the title's size (ours where the layout is unknown).
        let ranges: Vec<(usize, u64, u64)> = all.iter().enumerate().filter_map(|(k, t)| t.address.filter(|&a| a != 0).map(|a| (k, a, t.title.unwrap_or(t.ours)))).collect();
        let raw: u64 = ranges.iter().map(|r| r.2).sum();
        let same_desc = |a: usize, b: usize| all[a].desc == all[b].desc;
        let same_frame = |a: usize, b: usize| all[a].bound.is_some() && all[a].bound == all[b].bound;
        let by_title = pairs(ranges.iter().map(|&(k, a, l)| (a, l, k)).collect());
        let title_line = pair_line(&by_title, &[("same start and size", &|a, b| all[a].address == all[b].address && all[a].title == all[b].title), ("same description", &same_desc)]);
        let mem = self.tm.as_ref().map(|t| {
            let flat: Vec<(u64, u64)> = ranges.iter().map(|&(_, a, l)| (a, l)).collect();
            let u = t.m.under(&flat);
            let committed: u64 = u.committed.iter().sum();
            // The same pairs by the device memory behind the title ranges: two textures over one physical byte,
            // through the same title address or through two views of the same pages.
            let mut spans = vec![];
            let mut pieces = vec![];
            for &(k, a, l) in &ranges {
                pieces.clear();
                t.m.pieces(a, l, &mut pieces);
                spans.extend(pieces.iter().map(|p| (p.backing, p.len, k)));
            }
            let by_mem = pairs(spans);
            let mem_line = pair_line(&by_mem, &[
                ("at different title addresses", &|a, b| all[a].address != all[b].address),
                ("same description", &same_desc),
                ("same description at different title addresses", &|a, b| same_desc(a, b) && all[a].address != all[b].address),
                ("both targets in the same frame", &same_frame),
            ]);
            let fit_line = fit_line(&all, &ranges, |a| t.m.memory_of(a as usize).map(|(_, off, run, _)| (off, run)));
            let k = |v: [u64; 3]| format!("VRAM {} GTT {} GTT-WC {}", mb(v[0]), mb(v[1]), mb(v[2]));
            format!(
                "; under them: title addresses {} MB, committed {} (not committed {} MB), backed {}; sharing device memory: {mem_line}; {fit_line}",
                mb(union_len(&flat)),
                k(u.committed),
                mb(union_len(&flat).saturating_sub(committed)),
                k(u.backed)
            )
        }).unwrap_or_default();
        let rt = self.rtplace_report();
        format!(
            "GPU-written arena images {}: ours {} MB (estimate {} MB), title's {} MB (data planes; no console layout {no_layout}); ours larger for {larger} (+{} MB; the others fit by size, {} MB ours), smaller for {smaller} (-{} MB); with a title address {} ({} MB title), at 0 {zero}, none {none}; sharing title addresses: {title_line}{mem}{rt}; census {} us",
            all.len(),
            mb(ours),
            mb(est),
            mb(title),
            mb(larger_b),
            mb(fits),
            mb(smaller_b),
            ranges.len(),
            mb(raw),
            started.elapsed().as_micros()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{pairs, union_len};

    #[test]
    fn every_overlapping_pair_counts_once_with_its_bytes() {
        // Owner 0 holds 1 and 2 (2 in two spans) and, in a second span, 10 bytes of 3; 1 and 2 share nothing.
        let p = pairs(vec![(0, 100, 0), (10, 20, 1), (40, 10, 2), (60, 10, 2), (100, 50, 3), (100, 10, 0)]);
        assert_eq!(p.len(), 3);
        assert_eq!((p[&(0, 1)], p[&(0, 2)], p[&(0, 3)]), (20, 20, 10));
        assert_eq!(union_len(&[(0, 100), (10, 20), (100, 50)]), 150);
    }

    #[test]
    fn in_place_checks_size_then_run_then_alignment() {
        use super::{in_place_fit, NoFit, Target};
        let t = |title: Option<u64>| Target { address: Some(0x10000), title, ours: 0x20000, estimate: 0, desc: crate::ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format: 10, samples: 1, quality: 0, layout: 0, flags: 1 }, bound: None };
        let mem = |off: u64, run: u64| move |_a: u64| Some((off, run));
        assert_eq!(in_place_fit(&t(Some(0x20000)), 0x10000, &mem(0x30000, 0x20000)), Ok(()));
        assert_eq!(in_place_fit(&t(Some(0x1ffff)), 0x10000, &mem(0x30000, 0x20000)), Err(NoFit::Size));
        assert_eq!(in_place_fit(&t(None), 0x10000, &mem(0x30000, 0x20000)), Err(NoFit::Size));
        assert_eq!(in_place_fit(&t(Some(0x20000)), 0x10000, &mem(0x30000, 0x1ffff)), Err(NoFit::Run));
        assert_eq!(in_place_fit(&t(Some(0x20000)), 0x10000, &mem(0x31000, 0x20000)), Err(NoFit::Align));
        assert_eq!(in_place_fit(&t(Some(0x20000)), 0x10000, &|_| None), Err(NoFit::NoMemory));
    }

    #[test]
    fn apart_spans_share_nothing() {
        assert!(pairs(vec![(0, 10, 0), (20, 10, 1)]).is_empty());
        assert_eq!(union_len(&[(0, 10), (20, 10)]), 20);
    }
}
