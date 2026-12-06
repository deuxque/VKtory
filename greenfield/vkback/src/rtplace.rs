//! Stage 2A: opt-in in-place binding of eligible optimal color render targets and UAV color
//! textures over their `umem` VRAM chunks (`VKB_RT_IN_PLACE=1`, default off).
//!
//! Only active when `umem` uses plain unexported DRM-mapped chunks (`chunk_handle().is_empty()`), so
//! RADV enables DCC without requiring dedicated allocations. Every bound in-place image pins its
//! backing `umem` chunk (`umem::Memory::pin_memory`) until the `VkImage` is destroyed after GPU
//! retirement (`retire()` -> `rtplace_freed()`).
//!
//! Aliasing & layout state machine (vkd3d-proton model):
//! - Creation over an overlapping live/retired-in-flight physical span (`pinned`) skips the
//!   creation-time `UNDEFINED -> GENERAL` barrier (`RtState::Uninitialized`) to avoid clobbering an
//!   active alias's metadata.
//! - Enhanced `barrier_groups` `TextureBarrier` with `LayoutBefore == UNDEFINED` (`u32::MAX`) or
//!   `DISCARD` (`flags & 1 != 0`) queues `UNDEFINED -> GENERAL` (`discard_barriers`).
//! - Legacy `ResBarrier::Aliasing { before, after }`: `after != 0` activates `after` immediately;
//!   wildcard `after == 0` marks overlapping live aliases `PendingAliasDiscard` until activated by
//!   full clear, `CopyResource`, or defensive first-use (`note_uses` / UAV `slot_read`).

use crate::*;

/// `D3D12_BARRIER_LAYOUT_UNDEFINED` (`0xFFFF_FFFF`).
pub(crate) const D3D12_LAYOUT_UNDEFINED: u32 = u32::MAX;
/// `D3D12_TEXTURE_BARRIER_FLAG_DISCARD` (`0x1`).
pub(crate) const D3D12_TEXTURE_BARRIER_DISCARD: u32 = 1;

/// Why a candidate GPU-written color texture was not bound in place (diagnostics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SkipReason {
    Disabled = 0,
    ExportedChunks = 1,
    NotColorGpu = 2,
    MultiSample = 3,
    TexBack = 4,
    NoAddress = 5,
    SizeExceedsTitle = 6,
    NotVramOrUnmapped = 7,
    RunAlignOrMemType = 8,
}

const SKIP_NAMES: [&str; 9] = [
    "disabled",
    "exported",
    "not_color_gpu",
    "msaa",
    "texback",
    "no_addr",
    "size",
    "not_vram",
    "run_align",
];

/// Outcome of attempting to bind an image in place over `umem` VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BindOutcome {
    Fallback,
    /// Bound in place. `deferred_init == true` means another live/in-flight image overlaps the
    /// physical span, so the caller must skip `record_setup`'s initial `UNDEFINED -> GENERAL`.
    Bound { deferred_init: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RtState {
    Uninitialized,
    PendingAliasDiscard,
    Initialized,
}

#[derive(Clone, Debug)]
struct PinnedRt {
    spans: Vec<umem::PinnedSpan>,
    sparse: bool,
}

#[derive(Clone, Debug)]
struct RtEntry {
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    spans: Vec<umem::PinnedSpan>,
    state: RtState,
}

/// Pure eligibility check for Stage 2A color RTs & UAV color textures (`flags & 5 != 0`, non-depth).
pub(crate) fn check_desc_eligible(enabled: bool, plain_chunks: bool, desc: &ResourceDesc, is_depth: bool, texback: bool) -> Result<(), SkipReason> {
    if !enabled {
        return Err(SkipReason::Disabled);
    }
    if !plain_chunks {
        return Err(SkipReason::ExportedChunks);
    }
    // Color RT (flag 1) or UAV color texture (flag 4); depth (flag 2 or depth format) excluded.
    if desc.flags & 5 == 0 || desc.flags & 2 != 0 || is_depth {
        return Err(SkipReason::NotColorGpu);
    }
    if desc.samples > 1 {
        return Err(SkipReason::MultiSample);
    }
    if texback {
        return Err(SkipReason::TexBack);
    }
    Ok(())
}

/// Pure memory-fit check for Stage 2A color targets (VRAM chunk, single-chunk run, alignment, mem_type_bits).
pub(crate) fn check_mem_fit(
    kind: umem::Kind,
    mem_ty: u32,
    off: u64,
    run: u64,
    req: vk::MemoryRequirements,
    title_size: Option<u64>,
) -> Result<(), SkipReason> {
    if title_size.is_none_or(|t| req.size > t) {
        return Err(SkipReason::SizeExceedsTitle);
    }
    if kind != umem::Kind::Vram {
        return Err(SkipReason::NotVramOrUnmapped);
    }
    if req.memory_type_bits & (1 << mem_ty) == 0 || !off.is_multiple_of(req.alignment.max(1)) || run < req.size {
        return Err(SkipReason::RunAlignOrMemType);
    }
    Ok(())
}

/// Whether an enhanced `GroupBarrier::Texture` requests an `UNDEFINED` / `DISCARD` transition.
pub(crate) fn barrier_needs_discard(layout_before: u32, flags: u32) -> bool {
    layout_before == D3D12_LAYOUT_UNDEFINED || (flags & D3D12_TEXTURE_BARRIER_DISCARD) != 0
}

fn spans_overlap(a: umem::PinnedSpan, b: umem::PinnedSpan) -> bool {
    a.chunk_id == b.chunk_id && a.off < b.off + b.len && b.off < a.off + a.len
}

fn any_span_overlaps(a: &[umem::PinnedSpan], b: &[umem::PinnedSpan]) -> bool {
    a.iter().any(|&sa| b.iter().any(|&sb| spans_overlap(sa, sb)))
}

/// Resolves the title address for an in-place RT bind.
/// `TexKey::Placed` always wins over any caller-supplied fallback address, and `0` is treated as absent.
pub(crate) fn resolve_bind_addr(key: Option<frame::texture::TexKey>, explicit_addr: Option<u64>) -> Option<u64> {
    match key {
        Some(frame::texture::TexKey::Placed { address, .. }) => Some(address),
        _ => explicit_addr,
    }
    .filter(|&a| a != 0)
}

#[derive(Default)]
pub(crate) struct RtPlace {
    pub(crate) enabled: bool,
    /// Live, `kept_shown`, and retired-in-flight in-place image -> physical span & pinned chunk.
    pinned: HashMap<vk::Image, PinnedRt>,
    /// Live D3D12 resource id -> image, span, and layout initialization state.
    by_id: HashMap<u64, RtEntry>,
    /// Descriptor slot index -> live in-place resource id for UAV slots (ensures UAV writes
    /// never hit an `Uninitialized` or `PendingAliasDiscard` image).
    uav_slots: fx::FxMap<u32, u64>,
    /// Queued `UNDEFINED -> GENERAL` transitions, flushed outside any render pass before the next op.
    pending_discard: Vec<(vk::Image, vk::ImageAspectFlags)>,
    pub(crate) made: u64,
    pub(crate) made_bytes: u64,
    pub(crate) sparse_made: u64,
    pub(crate) sparse_made_bytes: u64,
    pub(crate) cpu_mapped: u64,
    pub(crate) gpu_only: u64,
    pub(crate) deferred_init: u64,
    pub(crate) discard_barriers: u64,
    pub(crate) alias_activate_barriers: u64,
    pub(crate) first_use_no_transition: u64,
    pub(crate) skips: [u64; 9],
}

impl RtPlace {
    /// `VKB_RT_IN_PLACE` (ab, default 0): 1 = bind eligible optimal color RTs & UAV color textures
    /// in place over `umem` VRAM.
    pub(crate) fn new() -> Self {
        let enabled = crate::envc!("VKB_RT_IN_PLACE").is_ok_and(|v| v.trim() == "1");
        Self { enabled, ..Default::default() }
    }

    pub(crate) fn gone_id(&mut self, id: u64) {
        self.by_id.remove(&id);
        if !self.uav_slots.is_empty() {
            self.uav_slots.retain(|_, v| *v != id);
        }
    }

    /// True if any live, `kept_shown`, or retired-in-flight in-place image overlaps any span in `spans`.
    pub(crate) fn overlaps_live(&self, spans: &[umem::PinnedSpan]) -> bool {
        self.pinned.values().any(|p| any_span_overlaps(&p.spans, spans))
    }

    fn queue_discard(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags) {
        if !self.pending_discard.iter().any(|&(i, _)| i == image) {
            self.pending_discard.push((image, aspect));
        }
    }

    /// Processes enhanced `barrier_groups` and queues `UNDEFINED -> GENERAL` transitions for any
    /// matching in-place target with `LayoutBefore == UNDEFINED` or `DISCARD`.
    pub(crate) fn on_barrier_groups(&mut self, groups: &[frame::d3d::BarrierGroup]) {
        if self.by_id.is_empty() {
            return;
        }
        for g in groups {
            for b in &g.barriers {
                if let frame::d3d::GroupBarrier::Texture { resource, layout, flags, .. } = *b
                    && barrier_needs_discard(layout[0], flags)
                    && let Some(e) = self.by_id.get_mut(&resource)
                {
                    let (img, aspect) = (e.image, e.aspect);
                    e.state = RtState::Initialized;
                    self.queue_discard(img, aspect);
                    self.discard_barriers += 1;
                }
            }
        }
    }

    /// Processes legacy `ResBarrier::Aliasing { before, after }`:
    /// - `after != 0`: immediately queues `UNDEFINED -> GENERAL` for `after` (handles RTV & UAV).
    /// - `after == 0` (wildcard): marks overlapping live aliases `PendingAliasDiscard`.
    pub(crate) fn on_legacy_barriers(&mut self, barriers: &[frame::d3d::ResBarrier]) {
        if self.by_id.is_empty() {
            return;
        }
        for b in barriers {
            let frame::d3d::ResBarrier::Aliasing { before, after } = *b else { continue };
            if after != 0 {
                if let Some(e) = self.by_id.get_mut(&after) {
                    let (img, aspect) = (e.image, e.aspect);
                    e.state = RtState::Initialized;
                    self.queue_discard(img, aspect);
                    self.alias_activate_barriers += 1;
                }
            } else if before != 0
                && let Some(src_spans) = self.by_id.get(&before).map(|e| e.spans.clone())
            {
                for (&id, e) in &mut self.by_id {
                    if id != before && any_span_overlaps(&src_spans, &e.spans) {
                        e.state = RtState::PendingAliasDiscard;
                    }
                }
            } else {
                for e in self.by_id.values_mut() {
                    e.state = RtState::PendingAliasDiscard;
                }
            }
        }
    }

    /// Activates an in-place target before a full-subresource clear or `CopyResource` if it is
    /// `Uninitialized` or `PendingAliasDiscard`.
    pub(crate) fn activate(&mut self, id: u64) {
        if let Some(e) = self.by_id.get_mut(&id)
            && e.state != RtState::Initialized
        {
            let (img, aspect) = (e.image, e.aspect);
            e.state = RtState::Initialized;
            self.queue_discard(img, aspect);
            self.alias_activate_barriers += 1;
        }
    }

    /// Defensive first-use check before an op uses `ids` as attachments (or a UAV slot is read):
    /// if still `Uninitialized` or `PendingAliasDiscard`, increments `first_use_no_transition`,
    /// queues a defensive `UNDEFINED -> GENERAL` barrier, and marks `Initialized`.
    pub(crate) fn note_uses(&mut self, ids: &[u64]) {
        if self.by_id.is_empty() {
            return;
        }
        for &id in ids {
            if let Some(e) = self.by_id.get_mut(&id)
                && e.state != RtState::Initialized
            {
                let (img, aspect) = (e.image, e.aspect);
                e.state = RtState::Initialized;
                self.queue_discard(img, aspect);
                self.first_use_no_transition += 1;
            }
        }
    }

    pub(crate) fn report(&self) -> String {
        if !self.enabled {
            return String::new();
        }
        let skips: Vec<String> = SKIP_NAMES
            .iter()
            .zip(self.skips)
            .filter(|(_, n)| *n != 0)
            .map(|(name, n)| format!("{name} {n}"))
            .collect();
        let skip_str = if skips.is_empty() { String::new() } else { format!(", skips [{}]", skips.join(", ")) };
        format!(
            "; rt_in_place: made {} ({} MB; sparse {} ({} MB); cpu_mapped {}, gpu_only {}), pinned {}, deferred_init {}, discard_barriers {}, alias_activate_barriers {}, first_use_no_transition {}{skip_str}",
            self.made,
            self.made_bytes >> 20,
            self.sparse_made,
            self.sparse_made_bytes >> 20,
            self.cpu_mapped,
            self.gpu_only,
            self.pinned.len(),
            self.deferred_init,
            self.discard_barriers,
            self.alias_activate_barriers,
            self.first_use_no_transition
        )
    }
}

impl VulkanBackend {
    /// Whether `make_image` should set `VK_IMAGE_CREATE_ALIAS_BIT` on this image.
    pub(crate) fn rtplace_needs_alias_bit(&self, desc: &ResourceDesc, is_depth: bool) -> bool {
        self.live && self.rtplace.enabled && desc.flags & 5 != 0 && desc.flags & 2 == 0 && !is_depth
    }

    /// Attempts to bind an optimal color RT or UAV color texture directly over its `umem` VRAM
    /// chunk (Stage 2A), falling back to multi-chunk opaque sparse binding (`SPARSE_BINDING_BIT`,
    /// Stage 2B) when the target spans multiple chunks (`run < req.size`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn try_bind_rt_in_place(
        &mut self,
        id: u64,
        desc: &ResourceDesc,
        is_depth: bool,
        ci: &vk::ImageCreateInfo<'_>,
        image: &mut vk::Image,
        req: &mut vk::MemoryRequirements,
        key: Option<frame::texture::TexKey>,
        explicit_addr: Option<u64>,
    ) -> Result<BindOutcome, String> {
        if !self.live {
            return Ok(BindOutcome::Fallback);
        }
        let plain_chunks = self.tm.as_ref().is_some_and(|t| t.m.chunk_handle().is_empty());
        if let Err(r) = check_desc_eligible(self.rtplace.enabled, plain_chunks, desc, is_depth, crate::texback::is_wanted(desc)) {
            if self.rtplace.enabled && desc.flags & 5 != 0 && desc.flags & 2 == 0 {
                self.rtplace.skips[r as usize] += 1;
            }
            return Ok(BindOutcome::Fallback);
        }
        let Some(address) = resolve_bind_addr(key, explicit_addr) else {
            self.rtplace.skips[SkipReason::NoAddress as usize] += 1;
            return Ok(BindOutcome::Fallback);
        };
        let title_size = frame::texture::console_layout(desc).map(|l| l.size);
        let Some(tm) = self.tm.as_ref() else {
            self.rtplace.skips[SkipReason::NotVramOrUnmapped as usize] += 1;
            return Ok(BindOutcome::Fallback);
        };
        let Some((mem, off, run, mem_ty, kind, chunk_id, cpu_mapped)) = tm.m.pin_memory(address as usize, req.size) else {
            self.rtplace.skips[SkipReason::NotVramOrUnmapped as usize] += 1;
            return Ok(BindOutcome::Fallback);
        };
        let (spans, sparse, cpu_mapped, bound_size) = match check_mem_fit(kind, mem_ty, off, run, *req, title_size) {
            Ok(()) => {
                if unsafe { self.d.dev.bind_image_memory(*image, mem, off) }.is_err() {
                    tm.m.unpin_chunk(chunk_id, off, req.size);
                    self.rtplace.skips[SkipReason::RunAlignOrMemType as usize] += 1;
                    return Ok(BindOutcome::Fallback);
                }
                (vec![umem::PinnedSpan { chunk_id, off, len: req.size }], false, cpu_mapped, req.size)
            }
            Err(SkipReason::RunAlignOrMemType)
                if kind == umem::Kind::Vram
                    && run < req.size
                    && off.is_multiple_of(req.alignment.max(1))
                    && (req.memory_type_bits & (1 << mem_ty)) != 0
                    && title_size.is_some_and(|t| req.size <= t) =>
            {
                tm.m.unpin_chunk(chunk_id, off, req.size);
                // Stage 2B: recreate with SPARSE_BINDING (ALIAS already set; SPARSE_ALIASED requires
                // SPARSE_RESIDENCY per VUID-VkImageCreateInfo-flags-00969 so is omitted here).
                let mut sparse_ci = *ci;
                sparse_ci.flags |= vk::ImageCreateFlags::SPARSE_BINDING;
                let Ok(sparse_img) = (unsafe { self.d.dev.create_image(&sparse_ci, None) }) else {
                    self.rtplace.skips[SkipReason::RunAlignOrMemType as usize] += 1;
                    return Ok(BindOutcome::Fallback);
                };
                let req2 = unsafe { self.d.dev.get_image_memory_requirements(sparse_img) };
                let bound = if title_size.is_some_and(|t| req2.size <= t) {
                    tm.m.bind_sparse_image_spans(sparse_img, address as usize, req2)
                } else {
                    None
                };
                let Some((spans, sparse_cpu)) = bound else {
                    unsafe { self.d.dev.destroy_image(sparse_img, None) };
                    self.rtplace.skips[SkipReason::RunAlignOrMemType as usize] += 1;
                    return Ok(BindOutcome::Fallback);
                };
                unsafe { self.d.dev.destroy_image(*image, None) };
                *image = sparse_img;
                *req = req2;
                (spans, true, sparse_cpu, req2.size)
            }
            Err(r) => {
                tm.m.unpin_chunk(chunk_id, off, req.size);
                self.rtplace.skips[r as usize] += 1;
                return Ok(BindOutcome::Fallback);
            }
        };
        let deferred_init = self.rtplace.overlaps_live(&spans);
        let state = if deferred_init {
            self.rtplace.deferred_init += 1;
            RtState::Uninitialized
        } else {
            RtState::Initialized
        };
        self.rtplace.pinned.insert(*image, PinnedRt { spans: spans.clone(), sparse });
        self.rtplace.by_id.insert(id, RtEntry { image: *image, aspect: vk::ImageAspectFlags::COLOR, spans, state });
        self.rtplace.made += 1;
        self.rtplace.made_bytes += bound_size;
        if sparse {
            self.rtplace.sparse_made += 1;
            self.rtplace.sparse_made_bytes += bound_size;
        }
        if cpu_mapped {
            self.rtplace.cpu_mapped += 1;
        } else {
            self.rtplace.gpu_only += 1;
        }
        Ok(BindOutcome::Bound { deferred_init })
    }

    pub(crate) fn rtplace_barrier_groups(&mut self, groups: &[frame::d3d::BarrierGroup]) {
        self.rtplace.on_barrier_groups(groups);
    }

    pub(crate) fn rtplace_legacy_barriers(&mut self, barriers: &[frame::d3d::ResBarrier]) {
        self.rtplace.on_legacy_barriers(barriers);
    }

    pub(crate) fn rtplace_activate(&mut self, id: u64) {
        self.rtplace.activate(id);
    }

    pub(crate) fn rtplace_note_uses(&mut self, ids: &[u64]) {
        self.rtplace.note_uses(ids);
    }

    /// Tracks UAV descriptor slots pointing at live in-place images so `slot_read_at` activates
    /// `Uninitialized` / `PendingAliasDiscard` UAV images before a compute dispatch writes them.
    pub(crate) fn rtplace_uav_slot(&mut self, index: u32, uav: Option<u64>) {
        if !self.rtplace.enabled {
            return;
        }
        match uav.filter(|id| self.rtplace.by_id.contains_key(id)) {
            Some(id) => {
                self.rtplace.uav_slots.insert(index, id);
                self.slot_flags.set(index, slotcache::FLAG_HOOK);
            }
            None => {
                if !self.rtplace.uav_slots.is_empty() {
                    self.rtplace.uav_slots.remove(&index);
                }
            }
        }
    }

    pub(crate) fn rtplace_uav_read(&mut self, index: u32) {
        if let Some(&id) = self.rtplace.uav_slots.get(&index) {
            self.rtplace.note_uses(&[id]);
        }
    }

    /// Emits queued `UNDEFINED -> GENERAL` barriers for in-place targets outside any render pass.
    pub(crate) fn flush_rtplace_discards(&mut self, cb: vk::CommandBuffer) {
        if self.rtplace.pending_discard.is_empty() {
            return;
        }
        self.end_pass(cb);
        let barriers: Vec<vk::ImageMemoryBarrier2> = self
            .rtplace
            .pending_discard
            .drain(..)
            .map(|(image, aspect)| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(aspect)
                            .level_count(vk::REMAINING_MIP_LEVELS)
                            .layer_count(vk::REMAINING_ARRAY_LAYERS),
                    )
            })
            .collect();
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barriers)) };
        self.sync_stats.barriers += 1;
    }

    /// Ensures any pending/in-flight sparse bind for `image` has finished before `vkDestroyImage`.
    pub(crate) fn rtplace_before_destroy(&self, image: vk::Image) {
        if self.rtplace.pinned.get(&image).is_some_and(|p| p.sparse)
            && let Some(tm) = self.tm.as_ref()
        {
            tm.m.wait_sparse_image(image);
        }
    }

    /// Teardown: ensures all pending/in-flight sparse image binds have finished before `Drop`
    /// destroys any images.
    pub(crate) fn rtplace_wait_all_sparse(&self) {
        if let Some(tm) = self.tm.as_ref() {
            for (&img, p) in &self.rtplace.pinned {
                if p.sparse {
                    tm.m.wait_sparse_image(img);
                }
            }
        }
    }

    /// Unpins the backing `umem` chunk spans after `vkDestroyImage` has run past GPU retirement.
    pub(crate) fn rtplace_freed(&mut self, image: vk::Image) {
        if let Some(p) = self.rtplace.pinned.remove(&image)
            && let Some(tm) = self.tm.as_ref()
        {
            tm.m.unpin_spans(&p.spans);
        }
    }

    /// Teardown: unpins any remaining chunks before `self.tm` drops.
    pub(crate) fn rtplace_clear(&mut self) {
        if let Some(tm) = self.tm.as_ref() {
            for (_, p) in self.rtplace.pinned.drain() {
                tm.m.unpin_spans(&p.spans);
            }
        } else {
            self.rtplace.pinned.clear();
        }
        self.rtplace.by_id.clear();
        self.rtplace.uav_slots.clear();
        self.rtplace.pending_discard.clear();
    }

    pub(crate) fn rtplace_report(&self) -> String {
        self.rtplace.report()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;

    fn color_desc(flags: u32, samples: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 1280,
            height: 720,
            depth_or_array: 1,
            mips: 1,
            format: 10,
            samples,
            quality: 0,
            layout: 0,
            flags,
        }
    }

    fn span(chunk_id: u32, off: u64, end: u64) -> umem::PinnedSpan {
        umem::PinnedSpan { chunk_id, off, len: end - off }
    }

    fn insert_rt(rp: &mut RtPlace, id: u64, raw_img: u64, chunk_id: u32, off: u64, end: u64, state: RtState) {
        insert_rt_spans(rp, id, raw_img, vec![span(chunk_id, off, end)], false, state);
    }

    fn insert_rt_spans(rp: &mut RtPlace, id: u64, raw_img: u64, spans: Vec<umem::PinnedSpan>, sparse: bool, state: RtState) {
        let img = vk::Image::from_raw(raw_img);
        rp.pinned.insert(img, PinnedRt { spans: spans.clone(), sparse });
        rp.by_id.insert(id, RtEntry { image: img, aspect: vk::ImageAspectFlags::COLOR, spans, state });
    }

    #[test]
    fn eligibility_enforces_stage2a_predicates_including_uav() {
        let rt_desc = color_desc(1, 1);
        let uav_desc = color_desc(4, 1);
        assert_eq!(check_desc_eligible(false, true, &rt_desc, false, false), Err(SkipReason::Disabled));
        assert_eq!(check_desc_eligible(true, false, &rt_desc, false, false), Err(SkipReason::ExportedChunks));
        assert_eq!(check_desc_eligible(true, true, &color_desc(0, 1), false, false), Err(SkipReason::NotColorGpu));
        assert_eq!(check_desc_eligible(true, true, &color_desc(2, 1), false, false), Err(SkipReason::NotColorGpu));
        assert_eq!(check_desc_eligible(true, true, &color_desc(3, 1), false, false), Err(SkipReason::NotColorGpu));
        assert_eq!(check_desc_eligible(true, true, &color_desc(6, 1), false, false), Err(SkipReason::NotColorGpu));
        assert_eq!(check_desc_eligible(true, true, &rt_desc, true, false), Err(SkipReason::NotColorGpu));
        assert_eq!(check_desc_eligible(true, true, &color_desc(1, 4), false, false), Err(SkipReason::MultiSample));
        assert_eq!(check_desc_eligible(true, true, &rt_desc, false, true), Err(SkipReason::TexBack));
        assert_eq!(check_desc_eligible(true, true, &rt_desc, false, false), Ok(()));
        assert_eq!(check_desc_eligible(true, true, &uav_desc, false, false), Ok(()));
    }

    #[test]
    fn memory_fit_requires_vram_size_run_alignment_and_memtype() {
        let req = vk::MemoryRequirements { size: 0x20000, alignment: 0x10000, memory_type_bits: 1 };
        assert_eq!(check_mem_fit(umem::Kind::Vram, 0, 0x10000, 0x40000, req, Some(0x20000)), Ok(()));
        assert_eq!(check_mem_fit(umem::Kind::GttCached, 0, 0x10000, 0x40000, req, Some(0x20000)), Err(SkipReason::NotVramOrUnmapped));
        let big = vk::MemoryRequirements { size: 0x20001, ..req };
        assert_eq!(check_mem_fit(umem::Kind::Vram, 0, 0x10000, 0x40000, big, Some(0x20000)), Err(SkipReason::SizeExceedsTitle));
        assert_eq!(check_mem_fit(umem::Kind::Vram, 0, 0x10000, 0x1ffff, req, Some(0x20000)), Err(SkipReason::RunAlignOrMemType));
        assert_eq!(check_mem_fit(umem::Kind::Vram, 0, 0x11000, 0x40000, req, Some(0x20000)), Err(SkipReason::RunAlignOrMemType));
        assert_eq!(check_mem_fit(umem::Kind::Vram, 1, 0x10000, 0x40000, req, Some(0x20000)), Err(SkipReason::RunAlignOrMemType));
    }

    #[test]
    fn overlaps_live_catches_active_and_retired_in_flight_spans() {
        let mut rp = RtPlace { enabled: true, ..Default::default() };
        insert_rt(&mut rp, 1, 0x101, 7, 0x10000, 0x30000, RtState::Initialized);
        assert!(rp.overlaps_live(&[span(7, 0x20000, 0x40000)]));
        assert!(!rp.overlaps_live(&[span(7, 0x30000, 0x40000)]));
        assert!(!rp.overlaps_live(&[span(8, 0x10000, 0x30000)]));

        // After `gone_id`, the image is retired-in-flight (still in `pinned`): overlap must still be detected!
        rp.gone_id(1);
        assert!(rp.overlaps_live(&[span(7, 0x20000, 0x40000)]));

        // Only after GPU retirement removes it from `pinned` is the span free.
        rp.pinned.remove(&vk::Image::from_raw(0x101));
        assert!(!rp.overlaps_live(&[span(7, 0x20000, 0x40000)]));
    }

    #[test]
    fn multi_span_overlaps_live_catches_second_and_third_chunk_active_and_retired() {
        let mut rp = RtPlace { enabled: true, ..Default::default() };
        let multi = vec![span(1, 0x0, 0x20000), span(2, 0x10000, 0x30000), span(3, 0x0, 0x10000)];
        insert_rt_spans(&mut rp, 10, 0x201, multi, true, RtState::Initialized);
        assert!(rp.overlaps_live(&[span(2, 0x20000, 0x40000)]), "overlap on 2nd chunk");
        assert!(rp.overlaps_live(&[span(9, 0x0, 0x10000), span(3, 0x0, 0x10000)]), "overlap on 3rd chunk");
        assert!(!rp.overlaps_live(&[span(2, 0x30000, 0x40000), span(4, 0x0, 0x10000)]));

        // Retired-in-flight still blocks overlap on 2nd/3rd chunk.
        rp.gone_id(10);
        assert!(rp.overlaps_live(&[span(2, 0x20000, 0x40000)]));
        assert!(rp.overlaps_live(&[span(3, 0x0, 0x10000)]));
        rp.pinned.remove(&vk::Image::from_raw(0x201));
        assert!(!rp.overlaps_live(&[span(2, 0x20000, 0x40000)]));
    }

    #[test]
    fn wildcard_aliasing_marks_multi_span_alias_when_only_second_chunk_overlaps() {
        let mut rp = RtPlace { enabled: true, ..Default::default() };
        insert_rt_spans(&mut rp, 1, 0x301, vec![span(10, 0x0, 0x20000), span(20, 0x0, 0x20000)], true, RtState::Initialized);
        insert_rt_spans(&mut rp, 2, 0x302, vec![span(30, 0x0, 0x20000), span(20, 0x10000, 0x30000)], true, RtState::Initialized);
        insert_rt_spans(&mut rp, 3, 0x303, vec![span(40, 0x0, 0x20000)], false, RtState::Initialized);

        rp.on_legacy_barriers(&[frame::d3d::ResBarrier::Aliasing { before: 1, after: 0 }]);
        assert_eq!(rp.by_id[&1].state, RtState::Initialized);
        assert_eq!(rp.by_id[&2].state, RtState::PendingAliasDiscard, "2nd chunk overlap must mark PendingAliasDiscard");
        assert_eq!(rp.by_id[&3].state, RtState::Initialized, "disjoint target must stay Initialized");
    }

    #[test]
    fn legacy_aliasing_activates_explicit_after_and_defers_wildcard() {
        let mut rp = RtPlace { enabled: true, ..Default::default() };
        insert_rt(&mut rp, 1, 0x101, 3, 0x0, 0x20000, RtState::Initialized);
        insert_rt(&mut rp, 2, 0x102, 3, 0x10000, 0x30000, RtState::Initialized);
        insert_rt(&mut rp, 3, 0x103, 3, 0x40000, 0x60000, RtState::Initialized);

        // Explicit `after = 2`: activates immediately and queues UNDEFINED -> GENERAL.
        rp.on_legacy_barriers(&[frame::d3d::ResBarrier::Aliasing { before: 1, after: 2 }]);
        assert_eq!(rp.pending_discard, vec![(vk::Image::from_raw(0x102), vk::ImageAspectFlags::COLOR)]);
        assert_eq!(rp.alias_activate_barriers, 1);
        assert_eq!(rp.by_id[&2].state, RtState::Initialized);
        rp.pending_discard.clear();

        // Wildcard `after = 0, before = 1`: marks overlapping id 2 PendingAliasDiscard, leaves disjoint id 3 alone.
        rp.on_legacy_barriers(&[frame::d3d::ResBarrier::Aliasing { before: 1, after: 0 }]);
        assert!(rp.pending_discard.is_empty(), "wildcard aliasing must defer transition");
        assert_eq!(rp.by_id[&1].state, RtState::Initialized);
        assert_eq!(rp.by_id[&2].state, RtState::PendingAliasDiscard);
        assert_eq!(rp.by_id[&3].state, RtState::Initialized);

        // Activating clear/copy on id 2 queues UNDEFINED -> GENERAL and transitions to Initialized.
        rp.activate(2);
        assert_eq!(rp.pending_discard, vec![(vk::Image::from_raw(0x102), vk::ImageAspectFlags::COLOR)]);
        assert_eq!(rp.by_id[&2].state, RtState::Initialized);
        assert_eq!(rp.alias_activate_barriers, 2);
    }

    #[test]
    fn defensive_first_use_queues_barrier_and_counts_once() {
        let mut rp = RtPlace { enabled: true, ..Default::default() };
        insert_rt(&mut rp, 1, 0x101, 1, 0x0, 0x10000, RtState::Initialized);
        insert_rt(&mut rp, 2, 0x102, 1, 0x0, 0x10000, RtState::Uninitialized);

        rp.note_uses(&[1, 2]);
        assert_eq!(rp.first_use_no_transition, 1);
        assert_eq!(rp.pending_discard, vec![(vk::Image::from_raw(0x102), vk::ImageAspectFlags::COLOR)]);
        assert_eq!(rp.by_id[&2].state, RtState::Initialized);

        // Subsequent use does not re-queue or double-count.
        rp.pending_discard.clear();
        rp.note_uses(&[2]);
        assert_eq!(rp.first_use_no_transition, 1);
        assert!(rp.pending_discard.is_empty());
    }

    #[test]
    fn placed_address_cannot_be_hijacked_by_explicit_or_earlier_call() {
        let placed = frame::texture::TexKey::Placed {
            address: 0x9_2000_0000,
            desc: [0; 14],
        };
        // Even if a caller passes a non-matching explicit address, TexKey::Placed always wins.
        assert_eq!(resolve_bind_addr(Some(placed), Some(0x9_1000_0000)), Some(0x9_2000_0000));
        assert_eq!(resolve_bind_addr(Some(placed), None), Some(0x9_2000_0000));
        // Object key uses the explicit address passed directly to that call (no shared side-channel state).
        assert_eq!(resolve_bind_addr(Some(frame::texture::TexKey::Object(1)), Some(0x9_3000_0000)), Some(0x9_3000_0000));
        assert_eq!(resolve_bind_addr(Some(frame::texture::TexKey::Object(1)), Some(0)), None);
        assert_eq!(resolve_bind_addr(Some(frame::texture::TexKey::Object(1)), None), None);
    }
}
