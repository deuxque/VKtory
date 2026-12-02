//! Live texture residency, the D3D12 path's budget (resource.rs `room`, `let_go_idle`): when
//! textures filled from title memory may be made, which idle ones are let go, and making them
//! again when a slot or a copy names them; and what holds the card's memory (`mem_report`).

#[path = "vramline.rs"]
mod vramline;
use crate::{img_bytes, residency, VulkanBackend};
use ash::vk;
use umem::switches::{Kind, Switch};

/// `VKB_POOL_TRIM_MS` (debug, cmdpool-fault 2026-11-29): how often `trim_pool` gives the command pool's
/// free list back; 0 = at every `retire`, the stress mode for the device loss of dstor/runs/m2 (a GPU
/// read of command-buffer memory the trim had destroyed). Safe to change mid-run: the trim only drops
/// buffers already freed. Removal: once that loss is explained and fixed, back to the plain 1 s.
pub static TRIM_MS: Switch = Switch::new("VKB_POOL_TRIM_MS", Kind::Num, 1000);

/// How `ensure_image_or` ended: a slot refused for want of room waits for room
/// (`refused_slots`), one whose image could not be made is tried again (`slotwrite::Exit::Retry`).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Ensured {
    Made,
    /// The card or the PC is over its line (or the texture is not one let go or refused).
    NoRoom,
    /// The image could not be made (noted).
    Failed,
}

impl VulkanBackend {
    /// Makes the image of a texture let go or refused, if there is room (or `force`: a copy needs
    /// it). False if it has none.
    pub(crate) fn ensure_image(&mut self, id: u64, force: bool) -> bool {
        self.ensure_image_or(id, force) == Ensured::Made
    }

    /// `ensure_image`, telling a refusal for want of room from a creation that failed.
    pub(crate) fn ensure_image_or(&mut self, id: u64, force: bool) -> Ensured {
        if self.images.contains_key(&id) {
            return Ensured::Made;
        }
        let Some(&(d, k)) = self.lazy.get(&id) else { return Ensured::NoRoom };
        if !force && self.texture_place() == crate::srclife::Place::None {
            return Ensured::NoRoom;
        }
        match self.make_image(&d, id, Some(k)) {
            Ok(i) => {
                self.image_made(id, i);
                self.lazy.remove(&id);
                Ensured::Made
            }
            Err(e) => {
                self.note("image creation failed", || format!("{id:#x}: {e}"));
                Ensured::Failed
            }
        }
    }

    /// How far the card's memory and the PC's (GTT) stand from their lines, in bytes (negative:
    /// under), and the VRAM budget: the D3D12 path's `room`. In use counts the render-target
    /// reserve (3 GiB less the render targets' bytes, `targets_room_kept`) and, on both lines, not the
    /// free space in the image arena's blocks of that heap (`past_line`). The VRAM line leaves a quarter of the budget or 4 GiB free
    /// (74 % of a 16 GB card), the GTT line a tenth or 2 GiB, whichever is more. GTT has a line too: with
    /// every kind forced to GTT (`UMEM_PLACE=gtt`, before placement by attribute) the title's memory was GTT (about 11.7 of the stock TTM limit's 16 GB) and
    /// command submission fails past it. `None`: no budget known.
    pub(crate) fn over_line(&self) -> Option<(i64, i64, u64)> {
        let tm = self.tm.as_ref()?;
        // VRAM keeps a quarter of the budget or 4 GiB free (was a tenth or 2 GiB, as GTT still does): at 14.0 of
        // 16.3 GB the compositor could no longer pin its framebuffer (kernel -ENOMEM) and the desktop froze
        // (manual-prison-2320, 2026-11-28). Interim until the line covers all our VRAM (queue row 5, vram-2).
        let v = tm.m.budget(umem::Kind::Vram);
        let g = gtt_budget(tm);
        if v.heap_budget == 0 {
            return None;
        }
        // The bytes of render targets, depth and UAV textures, summed over every image at most once
        // a second (the sum per call was 1.4 % of the renderer in the world, p28). Safe to be that
        // stale: it only shrinks the 3 GB kept for targets (a heuristic of the D3D12 path's
        // `room`); targets made within the second shift the line by their size at most.
        let targets = match self.target_bytes.get() {
            (Some(at), b) if at.elapsed() < std::time::Duration::from_secs(1) => b,
            _ => {
                let b: u64 = self.images.iter().filter(|(_, i)| i.desc.flags & 7 != 0).map(|(_, i)| img_bytes(i)).sum();
                self.target_bytes.set((Some(std::time::Instant::now()), b));
                b
            }
        };
        let kept = (3u64 << 30).saturating_sub(targets);
        // Each line takes the free bytes of its own heap's blocks: GTT blocks hold the textures spilled there
        // (srclife.rs), and their free space cannot take a texture made in VRAM, nor the card's a spilled one.
        let vram_free = self.arena.free_where(|ty| self.device_local(ty));
        let gtt_free = self.arena.free_where(|ty| !self.device_local(ty));
        let ov = past_line(v.heap_usage, kept, vram_free, vramline::line(v.heap_budget, true).line);
        let og = if g.heap_budget == 0 {
            i64::MIN / 2
        } else {
            past_line(g.heap_usage, 0, gtt_free, vramline::line(g.heap_budget, false).line)
        };
        Some((ov, og, v.heap_budget))
    }

    /// Whether textures filled from title memory may be made now (under both lines). Asked at most
    /// every 100 ms. `VKB_TEXTURE_ROOM=0`: always.
    pub(crate) fn room_for_textures(&mut self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| crate::envc!("VKB_TEXTURE_ROOM").is_ok_and(|v| v == "0")) {
            return true;
        }
        if self.room_at.0.elapsed().as_millis() < 100 {
            return self.room_at.1;
        }
        // The card's line alone: a texture made now goes into VRAM (`texture_place`), which takes no GTT. Asking for
        // GTT's line too refused VRAM textures whenever GTT was full, and GTT holds mostly title memory (13.3 of
        // 15.4 GB in GTT with 0.5 GB of it textures), so a full GTT refused textures with the card under its line.
        let room = self.over_line().is_none_or(|(v, _, _)| v < 0);
        // Room again: the refused slots are forgotten in Live's slot cache and written again from
        // title memory at the next Execute (`retry_slots`; not before: each refusal is a write,
        // tex-r25 refused 3 million). victory-gpu sends a slot only when the title writes it
        // (`descriptor::sent`); without the retry they stayed null (heapsync/hs4: grass, trees).
        if room && !self.room_at.1 {
            let refused: Vec<u64> = self.refused_slots.drain().collect();
            self.uncache.extend_from_slice(&refused);
            self.retry_slots.extend(refused);
        }
        self.room_at = (std::time::Instant::now(), room);
        room
    }

    /// The D3D12 path's `let_go_idle` with its keep rule (`vram_keep`), at each present, for the
    /// card's line and GTT's apart (`let_go_from`). Only images of textures filled from title memory
    /// that no slot names, idle 4 frames, in the memory of the line, and:
    /// - under the line less 2 % of the budget: none go;
    /// - up to the line plus 5 %: those idle 5 s, oldest first, until 5 % under the line;
    /// - beyond: those idle 1.5 s, the same way.
    ///
    /// They are retired once the GPU is past them and made again from title memory when a slot or
    /// a copy names them (`ensure_image`). `VKB_TEXTURE_SWEEP=0`: none go.
    pub(crate) fn let_go_idle(&mut self) {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| crate::envc!("VKB_TEXTURE_SWEEP").is_ok_and(|v| v == "0")) || self.unnamed.is_empty() {
            return;
        }
        let Some((ov, og, budget)) = self.over_line() else { return };
        let pct = (budget / 100) as i64;
        // Each line lets go textures of its own memory: one in VRAM gives nothing back to GTT. With both lines in
        // one `max`, a full GTT (title memory) let go VRAM textures the card had room for, and they were made
        // again at their next use (the churn of a session: 381,786 let go, 1,175,026 refills refused).
        let t0 = crate::tick::Tick::now();
        let swept = self.let_go_from(ov, pct, false) | self.let_go_from(og, pct, true) | self.back_to_vram(ov, pct);
        if !swept {
            return;
        }
        self.texw.publish();
        self.room_at.0 = std::time::Instant::now() - std::time::Duration::from_secs(1);
        self.pf("tex: let go idle (sweep)", t0);
    }

    /// `let_go_idle` for one line: `over` bytes past it, the textures in GTT (`gtt`) or in VRAM. Whether it ran.
    fn let_go_from(&mut self, over: i64, pct: i64, gtt: bool) -> bool {
        if over < -2 * pct {
            return false;
        }
        let ms = if over <= 5 * pct { 5000 } else { 1500 };
        self.let_go(over + 5 * pct, ms, gtt)
    }

    /// Textures spilled to GTT come back to VRAM when the card has room again: with the card more than 7 % of
    /// its budget under its line, idle GTT textures (5 s) are let go, at most 64 MB every 30th present and never
    /// past 5 % under the line, and made again in VRAM at their next use (`texture_place`). Before each line freed
    /// its own memory, letting them go for the card's line did this by accident.
    fn back_to_vram(&mut self, ov: i64, pct: i64) -> bool {
        if ov >= -7 * pct || self.life.gtt.is_empty() || !self.frame_no.is_multiple_of(30) {
            return false;
        }
        self.let_go((-ov - 5 * pct).min(64 << 20), 5000, true)
    }

    /// Texture `id` has image `img` now: every image of a texture goes in here, so its idle entry is filed
    /// under the memory it is in (`idle.rs`). Live only: nothing sweeps outside the live renderer.
    pub(crate) fn image_made(&mut self, id: u64, img: crate::Img) {
        self.images.insert(id, img);
        if self.live {
            self.unnamed_now(id);
        }
    }

    /// `id` is unnamed from now on (no slot names it), filed under its image's memory (`idle.rs`).
    pub(crate) fn unnamed_now(&mut self, id: u64) {
        let gtt = self.images.get(&id).is_some_and(|i| self.life.gtt.contains_key(&i.image));
        let mem = if gtt { crate::idle::Mem::Gtt } else { crate::idle::Mem::Vram };
        self.unnamed.insert(id, std::time::Instant::now(), self.frame_no, mem);
    }

    /// Lets go up to `to_free` bytes of textures in GTT (`gtt`) or VRAM that no slot names, idle `ms` and 4
    /// frames, oldest first. Whether it ran. Walks only the entries of that memory idle `ms` or longer, oldest
    /// first, and stops once enough is freed (`idle.rs`): no scan and sort of every unnamed texture.
    fn let_go(&mut self, mut to_free: i64, ms: u64, gtt: bool) -> bool {
        let frame = self.frame_no;
        let mem = if gtt { crate::idle::Mem::Gtt } else { crate::idle::Mem::Vram };
        let Some(cut) = std::time::Instant::now().checked_sub(std::time::Duration::from_millis(ms)) else { return true };
        let mut after = None;
        while to_free > 0 {
            let Some((n, id, f)) = self.unnamed.next_idle(mem, after, cut) else { break };
            after = Some(n);
            if frame.saturating_sub(f) < 4 {
                continue;
            }
            if self.images.get(&id).is_some_and(|i| self.life.gtt.contains_key(&i.image) != gtt) {
                continue;
            }
            self.unnamed.remove(id);
            if !self.evictable(id) || self.naming.contains_key(&id) {
                continue;
            }
            let Some(img) = self.images.remove(&id) else { continue };
            to_free -= img_bytes(&img) as i64;
            let key = self.tex_key_of(id);
            self.lazy.insert(id, (img.desc, key));
            let views = self.take_views(img.image);
            self.retire_image(img, views, "image let go idle while descriptors show it");
            if self.texw.watched(id) {
                self.texw.remove(id);
            }
            self.tex_keys.remove(&id);
            self.fill_info.remove(&id);
            self.img_slots.remove(&id);
            self.let_go.0 += 1;
        }
        true
    }
}

impl VulkanBackend {
    /// Live: what holds GPU memory (diagnostics): images by their own or arena memory, their
    /// approximate bytes (top mip, all layers, x4/3 with mips), images retired and not yet freed,
    /// arena blocks and their free bytes.
    pub fn mem_report(&self) -> String {
        let approx = img_bytes;
        let (mut own, mut own_b, mut ar, mut ar_b) = (0u64, 0u64, 0u64, 0u64);
        // Of the arena's images: GPU-written ones (render target, depth, UAV: desc flags & 7), count and bytes; the
        // rest are copies of title textures (prison30 VRAM breakdown, 2026-11-29).
        let (mut ar_t, mut ar_t_b) = (0u64, 0u64);
        // Linear textures bound in place over title memory (imgmake.rs) have no memory of their own: a null `mem`.
        let (mut inp, mut inp_b) = (0u64, 0u64);
        for i in self.images.values() {
            if i.mem == vk::DeviceMemory::null() && !self.arena_of.contains_key(&i.image) {
                inp += 1;
                inp_b += approx(i);
            } else if self.arena_of.contains_key(&i.image) {
                ar += 1;
                ar_b += approx(i);
                if i.desc.flags & 7 != 0 {
                    ar_t += 1;
                    ar_t_b += approx(i);
                }
            } else { own += 1; own_b += approx(i); }
        }
        let retired = self.retired.iter().filter(|r| r.2.is_some()).count();
        let retired_b: u64 = self.retired.iter().filter_map(|r| r.2.as_ref()).map(approx).sum();
        let (blocks, free) = self.arena.usage();
        let (empty, largest) = self.arena.empty_and_largest();
        let gtt_free = self.arena.free_where(|ty| !self.device_local(ty));
        let heaps = self.tm.as_ref().map(|t| {
            let (v, g) = (t.m.budget(umem::Kind::Vram), residency::gtt_budget(t));
            let (vl, gl) = (vramline::line(v.heap_budget, true), vramline::line(g.heap_budget, false));
            format!(
                "; VRAM {}/{} MB, GTT {}/{} MB (use/budget); reserves: VRAM keep {} MB, line {} MB ({}%), GTT keep {} MB, line {} MB ({}%); refused both {}, refused slots {}",
                v.heap_usage >> 20, v.heap_budget >> 20, g.heap_usage >> 20, g.heap_budget >> 20,
                vl.keep >> 20, vl.line >> 20, vl.pct,
                gl.keep >> 20, gl.line >> 20, gl.pct,
                self.life.refused_both, self.refused_slots.len(),
            )
        }).unwrap_or_default();
        let kept_b: u64 = self.kept_shown.values().map(|(_, i)| approx(i)).sum();
        let temps: u64 = self.inflight_temps.iter().flat_map(|(_, b)| b.iter()).map(|b| b.size).sum();
        let report = umem::memreport::summary();
        let report = if report.is_empty() { report } else { format!("; device memory by owner: {report}") };
        // Placement census (row 5a, with UMEM_MEMREPORT): placed textures live now by 256 MiB of title address,
        // GPU-written (render target, depth, UAV: desc flags & 7) and sampled, in MB. Says which objects sit in which
        // of the title's view spaces (victory-hle viewspace.rs).
        let report = if report.is_empty() { report } else {
            let mut by: std::collections::BTreeMap<u64, [u64; 2]> = Default::default();
            for (&(at, id), &end) in &self.placed_at {
                let written = self.placed_keys.get(&id).and_then(|(_, w)| {
                    let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                    frame::d3d::ResourceDesc::parse(&b)
                }).is_some_and(|d| d.flags & 7 != 0);
                by.entry(at >> 28).or_default()[usize::from(!written)] += end.saturating_sub(at);
            }
            let parts: Vec<String> = by.iter().map(|(b, [w, r])| format!("{:#x}: written {} sampled {}", b << 28, w >> 20, r >> 20)).collect();
            format!("{report}; placed textures by address (MB): {}; {}", parts.join(", "), self.rtsize_report())
        };
        format!("images own memory {own} (~{} MB), bound in place over title memory {inp} (~{} MB), in the arena {ar} (~{} MB; GPU-written {ar_t} ~{} MB, texture copies {} ~{} MB); retired, not freed yet {retired} (~{} MB); kept for the slots showing them {} (~{} MB); depth twins {}; temporary buffers ~{} MB; arena blocks {blocks} ({} MB free, {} MB of it in GTT blocks, {empty} empty, largest free range {} MB){heaps}; CPU uploads {} ({} MB); copies of views not on 4 bytes: {} held ({} KB), {} made, {} written back{report}", own_b >> 20, inp_b >> 20, ar_b >> 20, ar_t_b >> 20, ar - ar_t, (ar_b - ar_t_b) >> 20, retired_b >> 20, self.kept_shown.len(), kept_b >> 20, self.twins.len(), temps >> 20, free >> 20, gtt_free >> 20, largest >> 20, self.cpu_uploads.0, self.cpu_uploads.1 >> 20, self.exact.usage().0, self.exact.usage().1 >> 10, self.exact_copies, self.exact_backs)
    }

    /// Gives the command pool's free list back once a second (`retire`).
    pub(crate) fn trim_pool(&mut self) {
        // Freed command buffers go to the pool's free list with their command-stream memory, which
        // RADV places in VRAM here and keeps at the largest size each buffer reached (probe
        // <scratch>/vram/probe/cbmem.c: 128 buffers of 20k fills hold 171 MB after vkFreeCommandBuffers,
        // 11 MB after vkTrimCommandPool). Not proven yet: which share of the VRAM no allocation of ours
        // names (2.8 GB after 211 world s in vram/m1, growing with the streaming) this is; a run with and
        // without the trim proves it (vram.md). Once a second: a buffer made fresh costs ~30 us against
        // 0.4 us recycled (cbcost.c), so only the buffers of the next second are made fresh. Every pool
        // call is on the renderer thread (the submission thread only submits), as the trim needs.
        if self.pool_trimmed.elapsed() >= std::time::Duration::from_millis(TRIM_MS.get()) {
            self.pool_trimmed = std::time::Instant::now();
            self.sentinel_check();
            // Once a second in the latency trace: the pool's command buffers (made fresh, reused,
            // freed into the pool since the last line; recording, pending, kept, on the free list).
            let st = self.vk.ledger.take_stats();
            let (rec, pending) = self.vk.ledger.counts();
            let (spare, free) = self.vk.ledger.kept();
            crate::lat::ev_text("cbpool", &format!("fresh={} reused={} pooled={} rec={rec} pending={pending} spare={spare} poolfree={free}", st[0], st[1], st[2]));
            // With every buffer recycled (cbpool.rs) the free list holds only the overflow past
            // `cbpool::SPARE_ALL`; nothing there, nothing to trim.
            if free == 0 {
                return;
            }
            let t0 = crate::tick::Tick::now();
            umem::bindlog_line(format_args!("pool trim free={free}"));
            unsafe { self.d.dev.trim_command_pool(self.d.pool, vk::CommandPoolTrimFlags::empty()) };
            self.vk.ledger.trimmed();
            self.pf("retire: command pool trimmed (free list memory)", t0);
        }
    }
}

/// Bytes past a line (negative: under): a heap's `usage` plus `kept` (the VRAM line's render-target
/// reserve), less `free`, the free bytes inside the image arena's blocks of that heap, against `line`.
/// Those bytes are allocated but not in use: the next texture of that heap goes there before a new block
/// is made (`arena::Arena::alloc`, first fit over the blocks of its memory type), and blocks are not freed
/// while the game runs, so a line counting them as used stays passed after its textures went, and the
/// let-go sweep cannot bring it back under. The D3D12 path takes the same off the card's use
/// (resource.rs `evict_unused`: "free space in the heaps of textures takes the card's memory but is not
/// in use", `placement::free_bytes`); it has no GTT line.
pub(crate) fn past_line(usage: u64, kept: u64, free: u64, line: u64) -> i64 {
    vramline::past_by(usage, kept, free, line)
}

/// umem's GTT budget, with `heap_budget` cut at `VKB_GTT_BUDGET_GB` when set. The driver's GTT budget follows the
/// PC's free memory: it moved from 14.6 to 15.9 GB between runs on 2026-11-27 (streaming.md), which moved the GTT
/// line and switched the let-go sweep off, so A/B arms measured different texture churn. Owner: the streaming
/// work. Reason: A/B runs at one line. Remove when the GTT line no longer follows the driver's moving budget (a line
/// of vkback's own) or no A/B needs it. A user-space cut only, never kernel tuning.
pub(crate) fn gtt_budget(tm: &crate::tmem::TitleMemory) -> umem::Budget {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| crate::envc!("VKB_GTT_BUDGET_GB").ok().and_then(|v| v.parse::<f64>().ok()).map(|gb| (gb * (1u64 << 30) as f64) as u64));
    let mut g = tm.m.budget(umem::Kind::GttCached);
    if let Some(c) = cap {
        g.heap_budget = g.heap_budget.min(c);
    }
    g
}

#[cfg(test)]
mod tests {
    use super::past_line;

    const GB: u64 = 1 << 30;

    #[test]
    fn free_arena_bytes_are_not_counted_as_used() {
        // A heap past its line by 1 GB of use, with 1.5 GB of that free inside the arena's blocks: under.
        assert_eq!(past_line(14 * GB, 0, 0, 13 * GB), GB as i64);
        assert_eq!(past_line(14 * GB, 0, 3 * GB / 2, 13 * GB), -(GB as i64 / 2));
        // The reserve counts on top of use, before the free bytes come off.
        assert_eq!(past_line(10 * GB, 3 * GB, GB, 13 * GB), -(GB as i64));
    }

    #[test]
    fn textures_let_go_bring_the_line_back_under() {
        // Blocks are not freed: letting a texture go leaves `usage` as it was and adds its bytes to `free`.
        let (usage, line) = (14 * GB, 13 * GB);
        let before = past_line(usage, 0, GB / 4, line);
        let after = past_line(usage, 0, GB / 4 + 2 * GB, line);
        assert!(before > 0 && after < 0, "{before} -> {after}");
    }

    #[test]
    fn more_free_than_used_saturates() {
        assert_eq!(past_line(GB, 0, 2 * GB, 13 * GB), -(13 * GB as i64));
    }
}
