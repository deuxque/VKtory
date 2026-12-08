//! Precise sync: epochs between barrier points, the barriers between them, and the command
//! buffers that carry an epoch's prologue (descriptor copies and ExecuteIndirect argument clamps).
//! Moved out of lib.rs (rule 4) with the clamp prologue of direct mode.

use crate::{VulkanBackend, STAGE_SIZE};
use ash::vk;

/// Whether `execute_indirect` records `clamp.comp` into an out-of-line epoch clamp prologue.
/// Per-op debug mode (`!batch`) submits only `self.cb` in `sync_op`, so it must clamp inline
/// inside `cb` instead of deferring into `self.clamp_pro` (submitted only at `end_list`).
#[inline]
pub(crate) fn use_clamp_prologue(precise: bool, batch: bool) -> bool {
    precise && batch
}

/// Pure state for an epoch's clamp-prologue splitting and epoch-prologue insertion.
/// Shared between `VulkanBackend` and unit tests so submission-order invariants are tested
/// directly against production sequencing logic.
#[derive(Default, Debug, Clone)]
pub(crate) struct EpochClampState {
    /// Index in `ended` where this epoch's first command buffer starts (`close_epoch` inserts
    /// the epoch prologue here, ahead of any split bodies or clamp prologues).
    pub(crate) epoch_start: usize,
    /// True once the active body CB has recorded commands that must run before a new clamp
    /// prologue (an inlined epoch barrier or any recorded op).
    pub(crate) cb_dirty: bool,
    /// True if any shader/transfer write ran in the current body before a clamp prologue opened.
    pub(crate) body_wrote: bool,
    /// True if any shader/transfer write ran after the currently open clamp prologue took its place.
    pub(crate) wrote_after_pro: bool,
    /// True if at least one clamp prologue was opened in this epoch.
    pub(crate) had_clamps: bool,
    /// True while `execute_indirect` is recording its own inner `draw_call` / `dispatch_call`.
    pub(crate) in_indirect: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClampAction {
    /// Reuse the currently open clamp prologue (no intervening writes).
    Reuse,
    /// Open a new clamp prologue.
    Open {
        /// Finalize the previously open clamp prologue (already in `ended` before current `body`).
        close_prev: bool,
        /// End and push the current `body` CB before pushing the new clamp prologue, then open a fresh `body`.
        flush_body: bool,
        /// Emit a leading `SHADER_WRITE | TRANSFER_WRITE -> COMPUTE_SHADER` barrier at the start of the new clamp prologue.
        leading_barrier: bool,
    },
}

impl EpochClampState {
    pub(crate) fn reset_epoch(&mut self, ended_len: usize, cb_dirty: bool) {
        self.epoch_start = ended_len;
        self.cb_dirty = cb_dirty;
        self.body_wrote = false;
        self.wrote_after_pro = false;
        self.had_clamps = false;
    }

    pub(crate) fn note_op(&mut self, is_indirect_header: bool, writes_mem: bool, has_open_clamp: bool) {
        if is_indirect_header {
            return;
        }
        self.cb_dirty = true;
        if writes_mem && !self.in_indirect {
            if has_open_clamp {
                self.wrote_after_pro = true;
            } else {
                self.body_wrote = true;
            }
        }
    }

    pub(crate) fn plan_clamp(&mut self, has_open_clamp: bool) -> ClampAction {
        if has_open_clamp && !self.wrote_after_pro {
            return ClampAction::Reuse;
        }
        let close_prev = has_open_clamp;
        let flush_body = close_prev || self.cb_dirty;
        let leading_barrier = if close_prev { self.wrote_after_pro } else { self.body_wrote };
        self.cb_dirty = false;
        self.body_wrote = false;
        self.wrote_after_pro = false;
        self.had_clamps = true;
        ClampAction::Open { close_prev, flush_body, leading_barrier }
    }
}

/// Consolidate staged writes to one buffer before issuing its Vulkan copy. Each byte must
/// occur in at most one destination region. The later queued write supplies bytes they share,
/// as it does when writes are applied directly through `queue_write_raw`.
pub(crate) fn disjoint_staged_regions(regions: &mut Vec<vk::BufferCopy>) -> &[vk::BufferCopy] {
    let end = |r: &vk::BufferCopy| r.dst_offset + r.size;
    if regions.windows(2).all(|pair| end(&pair[0]) <= pair[1].dst_offset) {
        return regions;
    }

    let mut by_start: Vec<_> = (0..regions.len()).collect();
    by_start.sort_unstable_by_key(|&i| regions[i].dst_offset);
    if by_start.windows(2).all(|pair| end(&regions[pair[0]]) <= regions[pair[1]].dst_offset) {
        return regions;
    }

    let writes = regions.clone();
    regions.clear();
    // At every boundary, the highest original index among active writes is the last writer.
    let mut active = std::collections::BinaryHeap::<usize>::new();
    let mut next = 0;
    let mut at = writes[by_start[0]].dst_offset;
    loop {
        while let Some(&i) = by_start.get(next).filter(|&&i| writes[i].dst_offset <= at) {
            active.push(i);
            next += 1;
        }
        while active.peek().is_some_and(|&i| end(&writes[i]) <= at) {
            active.pop();
        }
        let next_start = by_start.get(next).map(|&i| writes[i].dst_offset);
        let Some(&latest) = active.peek() else {
            let Some(start) = next_start else { break };
            at = start;
            continue;
        };
        let write = &writes[latest];
        let stop = next_start.map_or(end(write), |start| start.min(end(write)));
        let src = write.src_offset + (at - write.dst_offset);
        match regions.last_mut() {
            Some(r) if end(r) == at && r.src_offset + r.size == src => r.size += stop - at,
            _ => regions.push(vk::BufferCopy { src_offset: src, dst_offset: at, size: stop - at }),
        }
        at = stop;
    }
    regions
}

impl VulkanBackend {
    /// Stages and write accesses of an op class (the source scope of a later barrier).
    pub(crate) fn class_scope(class: &str) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        match class {
            "op: dispatch" => (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_WRITE),
            "op: draw" => (vk::PipelineStageFlags2::ALL_GRAPHICS, vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
            "op: clear" | "op: copy" => (vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::ALL_GRAPHICS, vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
            // indirect: the draw/dispatch it issues registers itself
            _ => (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
        }
    }

    /// A barrier from everything recorded since the last one to every later command.
    pub(crate) fn barrier_since(&mut self, cb: vk::CommandBuffer) {
        let (src, acc) = self.since;
        if !src.intersects(vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::ALL_COMMANDS) {
            self.sync_stats.narrow_barriers += 1;
        }
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(if src.is_empty() { vk::PipelineStageFlags2::TOP_OF_PIPE } else { src })
            .src_access_mask(acc)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT | vk::AccessFlags2::INDIRECT_COMMAND_READ)];
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
        self.sync_stats.barriers += 1;
        self.since = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
    }

    /// Precise sync. Descriptor writes are hoisted to the start of the current epoch (one copy batch,
    /// executed before the epoch's first op) unless an op of the epoch already read the slot: then a new
    /// epoch starts. Between ops, a global barrier only where the title put one (D3D12 barriers are
    /// required for UAV and state hazards), around copies, after internal writes, and between two
    /// draws/clears on the same image (which D3D12 orders by itself).
    pub(crate) fn pre_op_precise(&mut self, cb: vk::CommandBuffer, class: &'static str) -> vk::CommandBuffer {
        // VKB_TLCAP (tlcap.rs): the op's slot reads and target-less draws, while a mark records.
        self.tlcap_op(cb, class);
        self.sync_stats.ops += 1;
        let mut cb = cb;
        let is_copy = class == "op: copy";
        if is_copy && !self.need_barrier && !self.after_barrier {
            self.sync_stats.copy_barriers += 1;
        }
        if is_copy || std::mem::take(&mut self.after_barrier) {
            self.need_barrier = true;
        }
        // A barrier point (or a descriptor conflict) starts a new epoch; its prologue holds the barrier,
        // the epoch's descriptor copies and its indirect-argument clamps.
        if self.conflict || self.need_barrier {
            if self.conflict && !self.need_barrier {
                self.sync_stats.conflict_epochs += 1;
            }
            self.conflict = false;
            self.end_pass(cb);
            if self.direct && self.pending.is_empty() && self.epoch_copies.is_empty() {
                // Nothing to hoist: the barrier goes in line, in the same command buffer.
                self.inline_epoch(cb);
            } else {
                cb = self.flush_epoch(cb);
            }
        }
        if !self.pending.is_empty() {
            let total: u64 = self.pending.iter().map(|w| u64::from(w.len)).sum();
            if self.stage_head + total > STAGE_SIZE {
                self.note("descriptor staging ring overflow (writes dropped)", || format!("{total} bytes"));
                self.pending.clear();
            }
            for w in std::mem::take(&mut self.pending) {
                let at = self.stage_head;
                unsafe { std::ptr::copy_nonoverlapping(w.data.as_ptr(), self.stage.ptr.add(at as usize), w.len as usize) };
                self.stage_head += u64::from(w.len);
                match self.epoch_copies.last_mut() {
                    Some((b, l)) if *b == w.buf && l.src_offset + l.size == at && l.dst_offset + l.size == w.off => l.size += u64::from(w.len),
                    _ => self.epoch_copies.push((w.buf, vk::BufferCopy { src_offset: at, dst_offset: w.off, size: u64::from(w.len) })),
                }
            }
        }
        let (atts_buf, atts_len) = collect_atts(class, &self.rec.targets, self.rec.depth_target, &mut self.clear_att);
        let atts = &atts_buf[..atts_len];
        // Note uses BEFORE flushing discards so any defensive UNDEFINED -> GENERAL barrier queued
        // here is emitted outside any render pass and before the current op executes.
        self.rtplace_note_uses(atts);
        self.flush_rtplace_discards(cb);
        let continuing = class == "op: draw" && self.same_pass();
        if continuing {
            // Same pass: Vulkan keeps primitive order for attachment writes, as D3D12 does.
            self.sync_stats.merged_draws += 1;
        } else if atts.iter().any(|a| self.att_written.contains(a)) {
            self.sync_stats.attachment_barriers += 1;
            self.att_written.clear();
            self.end_pass(cb);
            // Attachment to attachment (draws, clears): only the graphics/transfer stages.
            let st = vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::ALL_TRANSFER;
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(st)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(st)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
            self.sync_stats.barriers += 1;
        }
        self.att_written.extend(atts.iter().copied());
        let (st, acc) = Self::class_scope(class);
        self.since.0 |= st;
        let writes_mem = acc.intersects(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE);
        self.epoch_clamp.note_op(class == crate::INDIRECT_CLASS, writes_mem, self.clamp_pro.is_some());
        self.since.1 |= acc;
        if class != crate::INDIRECT_CLASS {
            self.body_ops += 1;
        }
        if is_copy {
            self.after_barrier = true;
        }
        // Drained, not taken: both sets keep their capacity from op to op.
        self.epoch_reads.extend(self.cur_reads.drain());
        cb
    }

    /// Precise with direct descriptors: a new epoch without a new command buffer (the barrier
    /// against everything recorded since the last one, in line).
    pub(crate) fn inline_epoch(&mut self, cb: vk::CommandBuffer) {
        self.close_clamps();
        self.sync_stats.epochs += 1;
        if !self.since.0.is_empty() {
            self.barrier_since(cb);
        }
        self.epoch_reads.clear();
        self.att_written.clear();
        self.need_barrier = false;
        self.body_ops = 0;
        self.epoch_clamp.reset_epoch(self.ended.len(), true);
    }

    /// Precise: closes the epoch of `body` (its prologue: barrier, descriptor copies, barrier; then
    /// the body) and opens a new one.
    pub(crate) fn flush_epoch(&mut self, body: vk::CommandBuffer) -> vk::CommandBuffer {
        self.close_epoch(body);
        let cb = self.vk.new_cb();
        self.bound.0 = vk::CommandBuffer::null();
        self.cb = Some(cb);
        self.ts(cb);
        self.cb_gen += 1;
        self.mark(cb, "other (list start, non-op commands)");
        self.epoch_clamp.reset_epoch(self.ended.len(), false);
        cb
    }

    pub(crate) fn close_epoch(&mut self, body: vk::CommandBuffer) {
        self.close_clamps();
        self.sync_stats.epochs += 1;
        self.end_pass(body);
        let copies = std::mem::take(&mut self.epoch_copies);
        let body_ops = std::mem::take(&mut self.body_ops);
        let epoch_start = self.epoch_clamp.epoch_start;
        let had_clamps = self.epoch_clamp.had_clamps;
        debug_assert!(epoch_start <= self.ended.len());
        unsafe {
            self.mark(body, "end");
            self.ts(body);
            self.vk.end(body);
            // An empty epoch with nothing to copy or clamp needs no prologue: the next one's barrier
            // covers everything recorded since the last barrier (`since`).
            if body_ops == 0 && copies.is_empty() && !had_clamps {
                self.sync_stats.skipped_prologues += 1;
                self.ended.push(body);
            } else {
                let pro = self.vk.new_cb();
                self.ts(pro);
                self.cb_gen += 1;
                self.mark(pro, "sync: epoch prologue (barriers, descriptor copies)");
                // Prologue k runs after body k-1: order it (and earlier unsynchronised work) first.
                let ran = !self.since.0.is_empty();
                if ran {
                    self.barrier_since(pro);
                }
                if !copies.is_empty() {
                    let mut by_buf: Vec<(vk::Buffer, Vec<vk::BufferCopy>)> = vec![];
                    for (b, c) in copies {
                        match by_buf.iter_mut().find(|x| x.0 == b) {
                            Some(x) => x.1.push(c),
                            None => by_buf.push((b, vec![c])),
                        }
                    }
                    for (buf, mut regions) in by_buf {
                        self.vk.cmd_copy_buffer(pro, self.stage.buf, buf, disjoint_staged_regions(&mut regions));
                        self.since.0 |= vk::PipelineStageFlags2::COPY;
                        self.since.1 |= vk::AccessFlags2::TRANSFER_WRITE;
                    }
                    self.barrier_since(pro);
                }
                self.mark(pro, "end");
                self.ts(pro);
                self.vk.end(pro);
                self.ended.insert(epoch_start, pro);
                self.ended.push(body);
            }
        }
        self.epoch_reads.clear();
        self.att_written.clear();
        self.need_barrier = false;
        self.epoch_clamp.reset_epoch(self.ended.len(), false);
    }

    /// Precise mode (direct and staged): returns the command buffer that holds ExecuteIndirect
    /// argument clamps with the clamp pipeline bound. Consecutive indirect ops with no intervening
    /// shader/transfer writes share one clamp prologue; an intervening write splits a fresh clamp
    /// prologue (with a leading write->compute barrier) after the current body.
    pub(crate) fn clamp_prologue(&mut self, cb: vk::CommandBuffer) -> vk::CommandBuffer {
        match self.epoch_clamp.plan_clamp(self.clamp_pro.is_some()) {
            ClampAction::Reuse => self.clamp_pro.unwrap(),
            ClampAction::Open { close_prev, flush_body, leading_barrier } => unsafe {
                if flush_body {
                    self.end_pass(cb);
                }
                if close_prev {
                    self.close_clamps();
                }
                if flush_body {
                    self.mark(cb, "end");
                    self.ts(cb);
                    self.vk.end(cb);
                    self.ended.push(cb);
                }
                let pro = self.vk.new_cb();
                if leading_barrier {
                    self.clamp_lead_barrier(pro);
                }
                self.vk.cmd_bind_pipeline(pro, vk::PipelineBindPoint::COMPUTE, self.clamp.0);
                // Its place in submission order is taken now; it is ended before the list is.
                self.ended.push(pro);
                if flush_body {
                    let body = self.vk.new_cb();
                    self.bound.0 = vk::CommandBuffer::null();
                    self.cb = Some(body);
                    self.ts(body);
                    self.cb_gen += 1;
                    self.mark(body, "other (list start, non-op commands)");
                }
                self.clamp_pro = Some(pro);
                self.sync_stats.clamp_prologues += 1;
                pro
            },
        }
    }

    /// `VKB_CLAMP_VERIFY=1` (gpu-hints #5): an indirect dispatch whose arguments a draw or dispatch
    /// of its epoch may have written after the epoch's clamp prologue read them gets a check right
    /// before it, in a command buffer of its own (as `clamp_prologue`, so the body's bindings and push
    /// constants stay untouched): clamp.comp in verify mode compares the record as it is now with the
    /// prologue's copy and reports a difference (clampreport.rs, why 64). Writes nothing the op reads.
    /// Owner up-ports-2; removal: once the count is answered (kept as a debug switch while the
    /// clamp's placement is open).
    pub(crate) fn verify_clamp(&mut self, cb: vk::CommandBuffer, pc: &[u8; 32]) {
        let mut v = *pc;
        let kind = u32::from_le_bytes(v[16..20].try_into().unwrap()) | 16;
        v[16..20].copy_from_slice(&kind.to_le_bytes());
        unsafe {
            self.end_pass(cb);
            self.mark(cb, "end");
            self.ts(cb);
            self.vk.end(cb);
            self.ended.push(cb);
            let check = self.vk.new_cb();
            // Everything before it (the epoch's writes) done and visible to its reads.
            self.barrier_all(check);
            self.vk.cmd_bind_pipeline(check, vk::PipelineBindPoint::COMPUTE, self.clamp.0);
            self.vk.cmd_push_constants(check, self.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, &v);
            self.vk.cmd_dispatch(check, 1, 1, 1);
            self.vk.end(check);
            self.ended.push(check);
            let body = self.vk.new_cb();
            self.bound.0 = vk::CommandBuffer::null();
            self.cb = Some(body);
            self.ts(body);
            self.cb_gen += 1;
            self.mark(body, "other (list start, non-op commands)");
            self.epoch_clamp.cb_dirty = false;
        }
        self.sync_stats.clamp_verifies += 1;
    }

    /// Ends the open clamp prologue (at a barrier point or the list's end): one barrier makes its
    /// clamps' writes visible to the indirect reads of the epoch's ops.
    pub(crate) fn close_clamps(&mut self) {
        let Some(pro) = self.clamp_pro.take() else { return };
        self.clamp_barrier(pro);
        self.vk.end(pro);
    }

    /// Same-epoch shader/transfer writes before a clamp prologue reads/writes the argument buffer.
    pub(crate) fn clamp_lead_barrier(&mut self, cb: vk::CommandBuffer) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
        self.sync_stats.barriers += 1;
    }

    /// Clamp writes (compute) before indirect argument reads.
    pub(crate) fn clamp_barrier(&mut self, cb: vk::CommandBuffer) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)];
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
        self.sync_stats.barriers += 1;
    }
}

#[inline]
fn collect_atts(class: &str, targets: &[frame::backend::TargetRef], depth: Option<frame::backend::TargetRef>, clear_att: &mut Option<u64>) -> ([u64; 9], usize) {
    let mut buf = [0u64; 9];
    let mut len = 0usize;
    match class {
        "op: draw" => {
            for t in targets.iter().take(8) {
                buf[len] = t.resource;
                len += 1;
            }
            if let Some(d) = depth {
                buf[len] = d.resource;
                len += 1;
            }
        }
        "op: clear" => {
            if let Some(a) = clear_att.take() {
                buf[0] = a;
                len = 1;
            }
        }
        _ => {}
    }
    (buf, len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collect_atts_matches_vec_order_for_0_1_8_rtvs_and_dsv() {
        let mk = |r: u64, depth: bool| frame::backend::TargetRef { handle: r, resource: r, desc: None, depth };
        let dsv = Some(mk(99, true));

        // 0 RTVs, no DSV
        let mut clr = Some(777);
        let (b, n) = collect_atts("op: draw", &[], None, &mut clr);
        assert_eq!(&b[..n], &[] as &[u64]);
        assert_eq!(clr, Some(777));

        // 0 RTVs + DSV
        let (b, n) = collect_atts("op: draw", &[], dsv, &mut clr);
        assert_eq!(&b[..n], &[99]);

        // 1 RTV + DSV
        let (b, n) = collect_atts("op: draw", &[mk(10, false)], dsv, &mut clr);
        assert_eq!(&b[..n], &[10, 99]);

        // 8 RTVs + DSV
        let rtvs: Vec<_> = (1..=8).map(|i| mk(i * 10, false)).collect();
        let (b, n) = collect_atts("op: draw", &rtvs, dsv, &mut clr);
        assert_eq!(&b[..n], &[10, 20, 30, 40, 50, 60, 70, 80, 99]);

        // Clear takes clear_att once; other classes are empty.
        let (b, n) = collect_atts("op: clear", &rtvs, dsv, &mut clr);
        assert_eq!(&b[..n], &[777]);
        assert_eq!(clr, None);
        let (b, n) = collect_atts("op: dispatch", &rtvs, dsv, &mut Some(55));
        assert_eq!(&b[..n], &[] as &[u64]);
    }

    fn copy(src_offset: u64, dst_offset: u64, size: u64) -> vk::BufferCopy {
        vk::BufferCopy { src_offset, dst_offset, size }
    }

    fn apply(regions: &[vk::BufferCopy]) -> [u8; 64] {
        let source: [u8; 64] = std::array::from_fn(|i| i as u8);
        let mut dest = [u8::MAX; 64];
        for r in regions {
            let (src, dst, size) = (r.src_offset as usize, r.dst_offset as usize, r.size as usize);
            dest[dst..dst + size].copy_from_slice(&source[src..src + size]);
        }
        dest
    }

    #[test]
    fn staged_copies_keep_the_last_write_to_every_byte() {
        for mut regions in [
            vec![copy(0, 0, 16), copy(16, 0, 16), copy(32, 0, 16)],
            vec![copy(0, 12, 16), copy(16, 16, 4), copy(32, 4, 12), copy(48, 36, 8)],
            vec![copy(0, 20, 20), copy(32, 0, 4), copy(36, 28, 4), copy(40, 24, 4)],
        ] {
            let expected = apply(&regions);
            let disjoint = disjoint_staged_regions(&mut regions);
            assert!(disjoint.windows(2).all(|pair| pair[0].dst_offset + pair[0].size <= pair[1].dst_offset));
            assert_eq!(apply(disjoint), expected);
        }
    }

    #[test]
    fn staged_copies_without_conflicts_keep_their_original_order() {
        let mut regions = vec![copy(0, 20, 8), copy(8, 8, 4), copy(12, 12, 8)];
        let expected = regions.clone();
        let actual: Vec<_> = disjoint_staged_regions(&mut regions).iter()
            .map(|r| (r.src_offset, r.dst_offset, r.size)).collect();
        assert_eq!(actual, expected.iter().map(|r| (r.src_offset, r.dst_offset, r.size)).collect::<Vec<_>>());
    }

    #[test]
    #[ignore = "GPU required"]
    fn staged_copies_backed_by_vulkan_match_ordered_writes() {
        let mut writes = vec![copy(0, 0, 32), copy(32, 16, 16), copy(48, 0, 16)];
        let expected = apply(&writes);
        let regions = disjoint_staged_regions(&mut writes);
        let dev = crate::dev::Dev::new().unwrap();
        let src = dev.buffer(64, vk::BufferUsageFlags::TRANSFER_SRC, true).unwrap();
        let dst = dev.buffer(64, vk::BufferUsageFlags::TRANSFER_DST, true).unwrap();
        let data: [u8; 64] = std::array::from_fn(|i| i as u8);
        // SAFETY: both host-coherent allocations are 64 bytes and no GPU commands use them yet.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), src.ptr, 64);
            std::ptr::write_bytes(dst.ptr, u8::MAX, 64);
        }
        dev.one_shot(|cb| {
            // SAFETY: the source and destination are separate, all regions are in bounds,
            // and the destination regions are disjoint.
            unsafe { dev.dev.cmd_copy_buffer(cb, src.buf, dst.buf, regions) };
        }).unwrap();
        // SAFETY: the host-coherent destination stays mapped, and one_shot waited on the queue.
        assert_eq!(unsafe { std::slice::from_raw_parts(dst.ptr, 64) }, expected);
        dev.free_buf(dst);
        dev.free_buf(src);
    }

    /// Minimal recorder driving the production `EpochClampState` to verify CB ordering.
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum RecCb {
        Pro(Vec<&'static str>),
        Body(Vec<&'static str>),
        ClampPro(Vec<&'static str>),
    }

    struct EpochHarness {
        state: EpochClampState,
        ended: Vec<RecCb>,
        body: Vec<&'static str>,
        clamp_pro_idx: Option<usize>,
        copies: Vec<&'static str>,
    }

    impl EpochHarness {
        fn new() -> Self {
            Self { state: EpochClampState::default(), ended: vec![], body: vec![], clamp_pro_idx: None, copies: vec![] }
        }

        fn copy_desc(&mut self, tag: &'static str) {
            self.copies.push(tag);
        }

        fn op(&mut self, class: &'static str, tag: &'static str) {
            let (_, acc) = VulkanBackend::class_scope(class);
            let writes_mem = acc.intersects(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE);
            self.state.note_op(class == crate::INDIRECT_CLASS, writes_mem, self.clamp_pro_idx.is_some());
            self.body.push(tag);
        }

        fn close_clamps(&mut self) {
            if let Some(idx) = self.clamp_pro_idx.take()
                && let RecCb::ClampPro(cmds) = &mut self.ended[idx]
            {
                cmds.push("ClampBarrier");
            }
        }

        fn indirect(&mut self, clamp_tag: &'static str, op_class: &'static str, op_tag: &'static str) {
            // Mirrors `execute_indirect`: `pre_op(INDIRECT_CLASS)` -> `clamp_prologue` -> inner op.
            self.state.note_op(true, false, self.clamp_pro_idx.is_some());
            let pro_idx = match self.state.plan_clamp(self.clamp_pro_idx.is_some()) {
                ClampAction::Reuse => self.clamp_pro_idx.unwrap(),
                ClampAction::Open { close_prev, flush_body, leading_barrier } => {
                    if close_prev {
                        self.close_clamps();
                    }
                    if flush_body {
                        self.ended.push(RecCb::Body(std::mem::take(&mut self.body)));
                    }
                    let mut cmds = vec![];
                    if leading_barrier {
                        cmds.push("LeadBarrier");
                    }
                    let idx = self.ended.len();
                    self.ended.push(RecCb::ClampPro(cmds));
                    self.clamp_pro_idx = Some(idx);
                    idx
                }
            };
            if let RecCb::ClampPro(cmds) = &mut self.ended[pro_idx] {
                cmds.push(clamp_tag);
            }
            self.state.in_indirect = true;
            self.op(op_class, op_tag);
            self.state.in_indirect = false;
        }

        fn close_epoch(&mut self) {
            self.close_clamps();
            let epoch_start = self.state.epoch_start;
            let copies = std::mem::take(&mut self.copies);
            assert!(epoch_start <= self.ended.len());
            let body = std::mem::take(&mut self.body);
            if !copies.is_empty() {
                self.ended.insert(epoch_start, RecCb::Pro(copies));
            }
            self.ended.push(RecCb::Body(body));
            self.state.reset_epoch(self.ended.len(), false);
        }
    }

    #[test]
    fn staged_shader_write_before_indirects_orders_pro_body_clamp_body() {
        let mut h = EpochHarness::new();
        h.copy_desc("Copy_Desc");
        h.op("op: dispatch", "ShaderWrite");
        h.indirect("Clamp_1", "op: draw", "Indirect_1");
        h.indirect("Clamp_2", "op: draw", "Indirect_2");
        h.close_epoch();
        assert_eq!(h.ended, vec![
            RecCb::Pro(vec!["Copy_Desc"]),
            RecCb::Body(vec!["ShaderWrite"]),
            RecCb::ClampPro(vec!["LeadBarrier", "Clamp_1", "Clamp_2", "ClampBarrier"]),
            RecCb::Body(vec!["Indirect_1", "Indirect_2"]),
        ]);
    }

    #[test]
    fn mid_epoch_shader_write_splits_clamp_prologues_in_order() {
        let mut h = EpochHarness::new();
        h.indirect("Clamp_1", "op: dispatch", "Indirect_1");
        h.op("op: dispatch", "ShaderWrite");
        h.indirect("Clamp_2", "op: dispatch", "Indirect_2");
        h.close_epoch();
        assert_eq!(h.ended, vec![
            RecCb::ClampPro(vec!["Clamp_1", "ClampBarrier"]),
            RecCb::Body(vec!["Indirect_1", "ShaderWrite"]),
            RecCb::ClampPro(vec!["LeadBarrier", "Clamp_2", "ClampBarrier"]),
            RecCb::Body(vec!["Indirect_2"]),
        ]);
    }

    #[test]
    fn mid_epoch_buffer_copy_splits_clamp_prologues_identically() {
        let mut h = EpochHarness::new();
        h.indirect("Clamp_1", "op: draw", "Indirect_1");
        h.op("op: copy", "CopyBuffer");
        h.indirect("Clamp_2", "op: draw", "Indirect_2");
        h.close_epoch();
        assert_eq!(h.ended, vec![
            RecCb::ClampPro(vec!["Clamp_1", "ClampBarrier"]),
            RecCb::Body(vec!["Indirect_1", "CopyBuffer"]),
            RecCb::ClampPro(vec!["LeadBarrier", "Clamp_2", "ClampBarrier"]),
            RecCb::Body(vec!["Indirect_2"]),
        ]);
    }

    #[test]
    fn consecutive_indirects_without_writes_batch_into_one_clamp_prologue() {
        let mut h = EpochHarness::new();
        h.indirect("Clamp_1", "op: draw", "Indirect_1");
        h.indirect("Clamp_2", "op: draw", "Indirect_2");
        h.indirect("Clamp_3", "op: dispatch", "Indirect_3");
        h.close_epoch();
        assert_eq!(h.ended, vec![
            RecCb::ClampPro(vec!["Clamp_1", "Clamp_2", "Clamp_3", "ClampBarrier"]),
            RecCb::Body(vec!["Indirect_1", "Indirect_2", "Indirect_3"]),
        ]);
    }

    #[test]
    fn leading_copy_desc_then_indirect_skips_empty_body0_and_lead_barrier() {
        let mut h = EpochHarness::new();
        h.copy_desc("Copy_Desc");
        h.indirect("Clamp_1", "op: draw", "Indirect_1");
        h.close_epoch();
        assert_eq!(h.ended, vec![
            RecCb::Pro(vec!["Copy_Desc"]),
            RecCb::ClampPro(vec!["Clamp_1", "ClampBarrier"]),
            RecCb::Body(vec!["Indirect_1"]),
        ]);
    }

    #[test]
    fn second_epoch_inserts_prologue_at_epoch_start_after_first_epoch() {
        let mut h = EpochHarness::new();
        h.op("op: draw", "Epoch0_Draw");
        h.close_epoch();
        h.copy_desc("Copy_Desc_1");
        h.op("op: clear", "ClearUav");
        h.indirect("Clamp_1", "op: dispatch", "Indirect_1");
        h.close_epoch();
        assert_eq!(h.ended, vec![
            RecCb::Body(vec!["Epoch0_Draw"]),
            RecCb::Pro(vec!["Copy_Desc_1"]),
            RecCb::Body(vec!["ClearUav"]),
            RecCb::ClampPro(vec!["LeadBarrier", "Clamp_1", "ClampBarrier"]),
            RecCb::Body(vec!["Indirect_1"]),
        ]);
    }

    #[test]
    fn per_op_debug_mode_disables_out_of_line_clamp_prologue() {
        assert!(use_clamp_prologue(true, true));
        assert!(!use_clamp_prologue(true, false));
        assert!(!use_clamp_prologue(false, true));
        assert!(!use_clamp_prologue(false, false));
    }
}
