//! Precise sync: epochs between barrier points, the barriers between them, and the command
//! buffers that carry an epoch's prologue (descriptor copies and ExecuteIndirect argument clamps).
//! Moved out of lib.rs (rule 4) with the clamp prologue of direct mode.

use crate::{VulkanBackend, STAGE_SIZE};
use ash::vk;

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
            if self.direct && self.pending.is_empty() {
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
        let atts: Vec<u64> = match class {
            "op: draw" => self.rec.targets.iter().chain(self.rec.depth_target.iter()).map(|t| t.resource).collect(),
            "op: clear" => self.clear_att.take().into_iter().collect(),
            _ => vec![],
        };
        // Note uses BEFORE flushing discards so any defensive UNDEFINED -> GENERAL barrier queued
        // here is emitted outside any render pass and before the current op executes.
        self.rtplace_note_uses(&atts);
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
        self.att_written.extend(atts);
        let (st, acc) = Self::class_scope(class);
        self.since.0 |= st;
        if self.clamp_pro.is_some() && acc.contains(vk::AccessFlags2::SHADER_WRITE) {
            self.wrote_after_pro = true;
        }
        self.since.1 |= acc;
        self.body_ops += 1;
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
        cb
    }

    pub(crate) fn close_epoch(&mut self, body: vk::CommandBuffer) {
        self.close_clamps();
        self.sync_stats.epochs += 1;
        self.end_pass(body);
        let copies = std::mem::take(&mut self.epoch_copies);
        let clamps = std::mem::take(&mut self.epoch_clamps);
        let body_ops = std::mem::take(&mut self.body_ops);
        unsafe {
            self.mark(body, "end");
            self.ts(body);
            self.vk.end(body);
            // An empty epoch with nothing to copy or clamp needs no prologue: the next one's barrier
            // covers everything recorded since the last barrier (`since`).
            if body_ops == 0 && copies.is_empty() && clamps.is_empty() {
                self.sync_stats.skipped_prologues += 1;
                self.ended.push(body);
            } else {
                let pro = self.vk.new_cb();
                self.ts(pro);
                self.cb_gen += 1;
                self.mark(pro, "sync: epoch prologue (barriers, descriptor copies, clamps)");
                // Prologue k runs after body k-1: order it (and earlier unsynchronised work) first.
                let ran = !self.since.0.is_empty();
                if ran {
                    self.barrier_since(pro);
                }
                if !copies.is_empty() || !clamps.is_empty() {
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
                    if !clamps.is_empty() {
                        self.vk.cmd_bind_pipeline(pro, vk::PipelineBindPoint::COMPUTE, self.clamp.0);
                        for pc in &clamps {
                            self.vk.cmd_push_constants(pro, self.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, pc);
                            self.vk.cmd_dispatch(pro, 1, 1, 1);
                        }
                        self.since.0 |= vk::PipelineStageFlags2::COMPUTE_SHADER;
                        self.since.1 |= vk::AccessFlags2::SHADER_WRITE;
                    }
                    self.barrier_since(pro);
                }
                self.mark(pro, "end");
                self.ts(pro);
                self.vk.end(pro);
                self.ended.push(pro);
                self.ended.push(body);
            }
        }
        self.epoch_reads.clear();
        self.att_written.clear();
        self.need_barrier = false;
    }

    /// Direct mode: the command buffer that holds this epoch's ExecuteIndirect argument clamps, the
    /// clamp pipeline bound. The first clamp of an epoch ends the current command buffer there and
    /// puts the prologue between it and a new one for the rest of the epoch; later clamps of the epoch
    /// go into the same prologue, and `close_clamps` ends it at the next barrier point with one
    /// compute-to-indirect barrier. As the staged mode's epoch prologue (`close_epoch`), and as D3D12
    /// requires: the arguments are final at the epoch's barrier (an earlier writer needs a transition
    /// to INDIRECT_ARGUMENT), so every clamp of the epoch may run right after it. An inline clamp
    /// instead cost every indirect op a compute dispatch, a CS-to-indirect drain, the end of its
    /// render pass and an attachment barrier for the next draw (learnings perf-spikes.md, hand-off 6).
    /// Returns the buffer to record the clamp dispatch into (not `self.cb`) and whether it is `cb`
    /// itself (the in-line fallback: the caller then orders the clamp before the op with a barrier).
    pub(crate) fn clamp_prologue(&mut self, cb: vk::CommandBuffer) -> (vk::CommandBuffer, bool) {
        if let Some(p) = self.clamp_pro {
            return (p, false);
        }
        unsafe {
            if !self.epoch_copies.is_empty() {
                // Deliberate fallback: this epoch's descriptor copies go before `cb` (close_epoch),
                // so a prologue after part of it would split the epoch from its copies. Direct mode
                // stages copies only for buffers without a CPU mapping (`queue_write`); counted.
                self.note("ExecuteIndirect clamp in line (the epoch has staged descriptor copies)", String::new);
                self.end_pass(cb);
                self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.clamp.0);
                self.bound.0 = vk::CommandBuffer::null();
                return (cb, true);
            }
            self.end_pass(cb);
            self.mark(cb, "end");
            self.ts(cb);
            self.vk.end(cb);
            self.ended.push(cb);
            let pro = self.vk.new_cb();
            self.vk.cmd_bind_pipeline(pro, vk::PipelineBindPoint::COMPUTE, self.clamp.0);
            // Its place in submission order is taken now; it is ended before the list is.
            self.ended.push(pro);
            let body = self.vk.new_cb();
            self.bound.0 = vk::CommandBuffer::null();
            self.cb = Some(body);
            self.ts(body);
            self.cb_gen += 1;
            self.mark(body, "other (list start, non-op commands)");
            self.clamp_pro = Some(pro);
            self.wrote_after_pro = false;
            self.sync_stats.clamp_prologues += 1;
            (pro, false)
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
