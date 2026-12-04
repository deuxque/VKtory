//! Stage 1: opt-in in-place binding of eligible optimal color render targets over their `umem`
//! title memory (`VKB_RT_IN_PLACE=1`, default off).
//!
//! Only active when `umem` uses plain unexported DRM-mapped chunks (`chunk_handle().is_empty()`), so
//! RADV enables DCC without requiring dedicated allocations. Every bound in-place RT pins its
//! backing `umem` chunk (`umem::Memory::pin_memory`) until the `VkImage` is destroyed after GPU
//! retirement (`retire()` -> `rtplace_freed()`). Enhanced `TextureBarrier`s with
//! `LayoutBefore == UNDEFINED` (`u32::MAX`) or `DISCARD` (`flags & 1 != 0`) emit a real
//! `oldLayout = UNDEFINED -> GENERAL` `vk::ImageMemoryBarrier2` so RADV re-initializes metadata on
//! aliased pages.

use crate::*;

/// `D3D12_BARRIER_LAYOUT_UNDEFINED` (`0xFFFF_FFFF`).
pub(crate) const D3D12_LAYOUT_UNDEFINED: u32 = u32::MAX;
/// `D3D12_TEXTURE_BARRIER_FLAG_DISCARD` (`0x1`).
pub(crate) const D3D12_TEXTURE_BARRIER_DISCARD: u32 = 1;

/// Why an eligible color target was not bound in place (diagnostics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SkipReason {
    Disabled = 0,
    ExportedChunks = 1,
    NotColorRt = 2,
    MultiSample = 3,
    TexBack = 4,
    NoAddress = 5,
    SizeExceedsTitle = 6,
    NotVramOrUnmapped = 7,
    RunAlignOrMemType = 8,
}

/// Pure eligibility check for Stage 1 color RTs (independent of Vulkan/umem handles for unit testing).
pub(crate) fn check_desc_eligible(enabled: bool, plain_chunks: bool, desc: &ResourceDesc, is_depth: bool, texback: bool) -> Result<(), SkipReason> {
    if !enabled {
        return Err(SkipReason::Disabled);
    }
    if !plain_chunks {
        return Err(SkipReason::ExportedChunks);
    }
    // Color RT only (flag 1 set, depth flag 2 clear, not a depth format).
    if desc.flags & 1 == 0 || desc.flags & 2 != 0 || is_depth {
        return Err(SkipReason::NotColorRt);
    }
    if desc.samples > 1 {
        return Err(SkipReason::MultiSample);
    }
    if texback {
        return Err(SkipReason::TexBack);
    }
    Ok(())
}

/// Pure memory-fit check for Stage 1 color RTs (VRAM chunk, single-chunk run, alignment, mem_type_bits).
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

#[derive(Default)]
pub(crate) struct RtPlace {
    pub(crate) enabled: bool,
    /// Title address stashed by `create_object` right before calling `make_image`.
    pub(crate) next_addr: Option<u64>,
    /// Live / retired-in-flight in-place RT image -> `(umem_chunk_id, req_size)`.
    pinned: HashMap<vk::Image, (u32, u64)>,
    /// D3D12 resource id -> `(vk::Image, aspect, transitioned_or_used)`.
    by_id: HashMap<u64, (vk::Image, vk::ImageAspectFlags, bool)>,
    /// Queued `UNDEFINED -> GENERAL` transitions from `barrier_groups`, flushed before the next op.
    pending_discard: Vec<(vk::Image, vk::ImageAspectFlags)>,
    pub(crate) made: u64,
    pub(crate) made_bytes: u64,
    pub(crate) discard_barriers: u64,
    pub(crate) first_use_no_transition: u64,
    pub(crate) skips: [u64; 9],
}

impl RtPlace {
    /// `VKB_RT_IN_PLACE` (ab, default 0): 1 = bind eligible optimal color RTs in place over `umem` VRAM.
    pub(crate) fn new() -> Self {
        let enabled = crate::envc!("VKB_RT_IN_PLACE").is_ok_and(|v| v.trim() == "1");
        Self { enabled, ..Default::default() }
    }

    pub(crate) fn gone_id(&mut self, id: u64) {
        self.by_id.remove(&id);
    }

    /// Processes enhanced `barrier_groups` and queues `UNDEFINED -> GENERAL` transitions for any
    /// matching in-place RT with `LayoutBefore == UNDEFINED` or `DISCARD`.
    pub(crate) fn on_barrier_groups(&mut self, groups: &[frame::d3d::BarrierGroup]) {
        if self.by_id.is_empty() {
            return;
        }
        for g in groups {
            for b in &g.barriers {
                if let frame::d3d::GroupBarrier::Texture { resource, layout, flags, .. } = *b
                    && barrier_needs_discard(layout[0], flags)
                    && let Some(&mut (img, aspect, ref mut seen)) = self.by_id.get_mut(&resource)
                {
                    *seen = true;
                    if !self.pending_discard.iter().any(|&(i, _)| i == img) {
                        self.pending_discard.push((img, aspect));
                    }
                    self.discard_barriers += 1;
                }
            }
        }
    }

    /// Records first-use diagnostic when an in-place RT is used as an attachment before any
    /// `barrier_groups` `UNDEFINED`/`DISCARD` transition was observed for it.
    pub(crate) fn note_uses(&mut self, ids: &[u64]) {
        if self.by_id.is_empty() {
            return;
        }
        for &id in ids {
            if let Some(&mut (_, _, ref mut seen)) = self.by_id.get_mut(&id)
                && !*seen
            {
                *seen = true;
                self.first_use_no_transition += 1;
            }
        }
    }

    pub(crate) fn report(&self) -> String {
        if !self.enabled {
            return String::new();
        }
        format!(
            "; rt_in_place: made {} ({} MB), pinned {}, discard_barriers {}, first_use_no_transition {}",
            self.made,
            self.made_bytes >> 20,
            self.pinned.len(),
            self.discard_barriers,
            self.first_use_no_transition
        )
    }
}

impl VulkanBackend {
    /// Attempts to bind an optimal color RT `image` directly over its `umem` VRAM chunk.
    /// Returns `Ok(true)` if bound in place (caller must NOT allocate arena/own memory and must
    /// skip initial clear), or `Ok(false)` to fall back to the arena.
    pub(crate) unsafe fn try_bind_rt_in_place(
        &mut self,
        id: u64,
        desc: &ResourceDesc,
        is_depth: bool,
        image: vk::Image,
        req: vk::MemoryRequirements,
        key: Option<frame::texture::TexKey>,
    ) -> Result<bool, String> {
        let addr = self.rtplace.next_addr.take().or(match key {
            Some(frame::texture::TexKey::Placed { address, .. }) => Some(address),
            _ => None,
        });
        if !self.live {
            return Ok(false);
        }
        let plain_chunks = self.tm.as_ref().is_some_and(|t| t.m.chunk_handle().is_empty());
        if let Err(r) = check_desc_eligible(self.rtplace.enabled, plain_chunks, desc, is_depth, crate::texback::is_wanted(desc)) {
            if self.rtplace.enabled && desc.flags & 1 != 0 {
                self.rtplace.skips[r as usize] += 1;
            }
            return Ok(false);
        }
        let Some(address) = addr.filter(|&a| a != 0) else {
            self.rtplace.skips[SkipReason::NoAddress as usize] += 1;
            return Ok(false);
        };
        let title_size = frame::texture::console_layout(desc).map(|l| l.size);
        let Some(tm) = self.tm.as_ref() else {
            self.rtplace.skips[SkipReason::NotVramOrUnmapped as usize] += 1;
            return Ok(false);
        };
        let Some((mem, off, run, mem_ty, kind, chunk_id)) = tm.m.pin_memory(address as usize) else {
            self.rtplace.skips[SkipReason::NotVramOrUnmapped as usize] += 1;
            return Ok(false);
        };
        if let Err(r) = check_mem_fit(kind, mem_ty, off, run, req, title_size) {
            tm.m.unpin_chunk(chunk_id);
            self.rtplace.skips[r as usize] += 1;
            return Ok(false);
        }
        if unsafe { self.d.dev.bind_image_memory(image, mem, off) }.is_err() {
            tm.m.unpin_chunk(chunk_id);
            self.rtplace.skips[SkipReason::RunAlignOrMemType as usize] += 1;
            return Ok(false);
        }
        self.rtplace.pinned.insert(image, (chunk_id, req.size));
        self.rtplace.by_id.insert(id, (image, vk::ImageAspectFlags::COLOR, false));
        self.rtplace.made += 1;
        self.rtplace.made_bytes += req.size;
        Ok(true)
    }

    pub(crate) fn rtplace_barrier_groups(&mut self, groups: &[frame::d3d::BarrierGroup]) {
        self.rtplace.on_barrier_groups(groups);
    }

    pub(crate) fn rtplace_note_uses(&mut self, ids: &[u64]) {
        self.rtplace.note_uses(ids);
    }

    /// Emits queued `UNDEFINED -> GENERAL` barriers for in-place RTs outside any render pass.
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

    /// Unpins the backing `umem` chunk after `vkDestroyImage` has run past GPU retirement.
    pub(crate) fn rtplace_freed(&mut self, image: vk::Image) {
        if let Some((chunk_id, _)) = self.rtplace.pinned.remove(&image)
            && let Some(tm) = self.tm.as_ref()
        {
            tm.m.unpin_chunk(chunk_id);
        }
    }

    /// Teardown: unpins any remaining chunks before `self.tm` drops.
    pub(crate) fn rtplace_clear(&mut self) {
        if let Some(tm) = self.tm.as_ref() {
            for (_, (chunk_id, _)) in self.rtplace.pinned.drain() {
                tm.m.unpin_chunk(chunk_id);
            }
        } else {
            self.rtplace.pinned.clear();
        }
        self.rtplace.by_id.clear();
        self.rtplace.pending_discard.clear();
    }

    pub(crate) fn rtplace_report(&self) -> String {
        self.rtplace.report()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn eligibility_enforces_stage1_predicates() {
        let ok_desc = color_desc(1, 1);
        assert_eq!(check_desc_eligible(false, true, &ok_desc, false, false), Err(SkipReason::Disabled));
        assert_eq!(check_desc_eligible(true, false, &ok_desc, false, false), Err(SkipReason::ExportedChunks));
        assert_eq!(check_desc_eligible(true, true, &color_desc(0, 1), false, false), Err(SkipReason::NotColorRt));
        assert_eq!(check_desc_eligible(true, true, &color_desc(3, 1), false, false), Err(SkipReason::NotColorRt));
        assert_eq!(check_desc_eligible(true, true, &ok_desc, true, false), Err(SkipReason::NotColorRt));
        assert_eq!(check_desc_eligible(true, true, &color_desc(1, 4), false, false), Err(SkipReason::MultiSample));
        assert_eq!(check_desc_eligible(true, true, &ok_desc, false, true), Err(SkipReason::TexBack));
        assert_eq!(check_desc_eligible(true, true, &ok_desc, false, false), Ok(()));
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
    fn barrier_groups_queues_discard_and_tracks_first_use() {
        use ash::vk::Handle as _;
        let mut rp = RtPlace { enabled: true, ..Default::default() };
        let img1 = vk::Image::from_raw(0x101);
        let img2 = vk::Image::from_raw(0x102);
        rp.by_id.insert(1, (img1, vk::ImageAspectFlags::COLOR, false));
        rp.by_id.insert(2, (img2, vk::ImageAspectFlags::COLOR, false));

        // Non-discard barrier on id 1 queues nothing.
        let g_noop = [frame::d3d::BarrierGroup {
            kind: 1,
            barriers: vec![frame::d3d::GroupBarrier::Texture {
                resource: 1,
                sync: [0, 0],
                access: [0, 0],
                layout: [0, 1],
                subresources: [0; 6],
                flags: 0,
            }],
        }];
        rp.on_barrier_groups(&g_noop);
        assert!(rp.pending_discard.is_empty());
        assert_eq!(rp.discard_barriers, 0);

        // LayoutBefore == UNDEFINED on id 1 queues discard and marks seen.
        let g_undef = [frame::d3d::BarrierGroup {
            kind: 1,
            barriers: vec![frame::d3d::GroupBarrier::Texture {
                resource: 1,
                sync: [0, 0],
                access: [0, 0],
                layout: [D3D12_LAYOUT_UNDEFINED, 1],
                subresources: [0; 6],
                flags: 0,
            }],
        }];
        rp.on_barrier_groups(&g_undef);
        assert_eq!(rp.pending_discard, vec![(img1, vk::ImageAspectFlags::COLOR)]);
        assert_eq!(rp.discard_barriers, 1);

        // Using id 1 (transitioned) does not increment first_use_no_transition; id 2 (untransitioned) does.
        rp.note_uses(&[1, 2]);
        assert_eq!(rp.first_use_no_transition, 1);
        // Subsequent use of id 2 does not double-count.
        rp.note_uses(&[2]);
        assert_eq!(rp.first_use_no_transition, 1);
    }
}
