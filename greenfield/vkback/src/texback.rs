//! Textures shaders write that the title's own CPU code then reads (the D3D12 path's
//! `victory-gpu` texback.rs, 895c0b8f / PR #999). On the console the CPU and the GPU share one
//! memory: what a compute pass stores into a texture is in title memory, in the console's tiling,
//! for the CPU to read. Here a texture is an image of ours (vkback's arena, DEVICE_LOCAL, RADV's
//! optimal tiling), so its title memory keeps what it held before. The title's ocean is one: its
//! wave passes write a 256x256 R32_FLOAT height map and an R32G32_FLOAT displacement map that its
//! CPU code samples for buoyancy (victory-gpu run rw1, `VICTORY_READ_WATCH=1`: about 30 title code
//! addresses read those kinds). Without them the boat of the first boat mission sinks and the
//! mission fails at once.
//!
//! Mechanism: a list in which an op reads a slot holding an unordered view of a texture of the
//! kinds below (`texback_read`, from the per-op slot reads: the D3D12 path's `readable` ->
//! `texture_written`, draw.rs, for `View::Unordered`) re-tiles that texture into its title memory
//! before it closes (`textures_back`, called from `end_list` right after `twins_to_depth`, as the
//! D3D12 path's `HostList::close` calls `textures_back` after `twins_to_depth`): the image is
//! copied into a linear buffer of ours, then the detile pass runs backwards (shaders/detile.comp
//! with each run's tiled and linear offsets swapped) from that buffer into the title's umem memory.
//! The bytes are in title memory once the list has run, before the fences behind it move: no CPU
//! landing, no host copy (unlike the D3D12 path, whose title memory is ordinary memory: there the
//! texels go to a readback buffer and are tiled by `victory_formats::Layout::tile` on the CPU).
//! Bytes of the allocation no run covers (padding) are left alone, where victory-gpu rewrites them
//! with what it read just before.
//!
//! Linear maps need no pass: the console keeps the 64x64 f16, 128x128 f36 and the ocean's 256x256
//! f41 maps linear (run b2), and a linear texture with unordered access is bound in place over its
//! title memory (`make_linear_in_place`), so shaders write the title's bytes as on the console.
//! Only textures that are copies (own or arena memory: swizzled, or linear where the layouts do
//! not fit) are re-tiled here (`texback_slot`).
//!
//! Guards carried over from victory-gpu: kinds by (width, height, DXGI format) of 2D single-sample
//! textures; one plane only (`title_texture`: depth/stencil formats have none here, those go
//! through twins); a texture whose allocation changed (released/replaced/remapped tickets) is not
//! written: here the job is rebuilt when the image or its GPU range changes and dropped with the
//! image (`texback_gone` from `destroy_object`). Left out: the read-back buffer pool and
//! `Layout::tile` (no CPU step). Different: kinds are a constant, not `VICTORY_TEXTURE_BACK` (no
//! toggle: the mechanism is what the console does; rule 2).
//!
//! shortcut (as the D3D12 path's): by kind, not by texture, so textures of these kinds the title
//! never reads are written back too (~1 MB per such list), and a slot read counts as a write
//! (the twins' rule). What would prove the kinds complete: victory-gpu's `VICTORY_READ_WATCH` on a
//! longer play-through than rw1.

use crate::*;

/// The kinds written back: (width, height, DXGI format). The D3D12 path's default
/// (`"256x256f41,256x256f16,64x64f16,128x128f36"`, texback.rs `kinds`): those victory-gpu's read
/// watch found the title's CPU code reading (R32_FLOAT, R32G32_FLOAT, R16G16_UINT).
const KINDS: [(u64, u32, u32); 4] = [(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)];

/// One texture's write-back, built on its first use and kept with the image.
struct Job {
    image: vk::Image,
    /// The title range's GPU address and length the job writes (rebuilt when it moves).
    dst: (u64, u64),
    /// Linear copy of the image (device local) and the swapped runs (host visible).
    lin: Buf,
    runs: Buf,
    count: u32,
    regions: Vec<vk::BufferImageCopy>,
}

#[derive(Default)]
pub(crate) struct TexBack {
    /// Slots holding an unordered view of a texture of the kinds: slot index -> image id.
    slots: fx::FxMap<u32, u64>,
    /// Textures the list being recorded wrote (in first-use order).
    written: Vec<u64>,
    jobs: HashMap<u64, Job>,
    /// Write-backs recorded, and their texel bytes.
    pub(crate) made: (u64, u64),
}

/// Whether a texture of description `d` is of a kind written back.
pub(crate) fn is_wanted(d: &ResourceDesc) -> bool {
    d.dimension == 3 && d.samples <= 1 && KINDS.contains(&(d.width, d.height, d.format))
}

fn wanted(d: &ResourceDesc) -> bool {
    is_wanted(d)
}

impl TexBack {
    pub(crate) fn slots_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

impl VulkanBackend {
    /// Slot `index` is written: from now on it shows image `uav` through an unordered view (`None`:
    /// anything else).
    pub(crate) fn texback_slot(&mut self, index: u32, uav: Option<u64>) {
        // A linear texture bound in place over its title memory (`make_linear_in_place`: neither
        // its own memory nor the arena's) needs no pass: shaders write the title's bytes.
        let copied = |b: &Self, i: &Img| i.mem != vk::DeviceMemory::null() || b.arena_of.contains_key(&i.image);
        match uav.filter(|id| self.images.get(id).is_some_and(|i| wanted(&i.desc) && copied(self, i))) {
            Some(id) => {
                self.texback.slots.insert(index, id);
                self.slot_flags.set(index, slotcache::FLAG_HOOK);
            }
            None => {
                if !self.texback.slots.is_empty() {
                    self.texback.slots.remove(&index);
                }
            }
        }
    }

    /// An op reads slot `index`: if it is an unordered view of a texture of the kinds, the list
    /// writes that texture (the shortcut in the module note).
    pub(crate) fn texback_read(&mut self, index: u32) {
        if let Some(&id) = self.texback.slots.get(&index)
            && !self.texback.written.contains(&id)
        {
            self.texback.written.push(id);
        }
    }

    /// Texture `id` is destroyed: its job goes once the GPU is past it.
    pub(crate) fn texback_gone(&mut self, id: u64) {
        self.texback.slots.retain(|_, v| *v != id);
        self.texback.written.retain(|v| *v != id);
        if let Some(j) = self.texback.jobs.remove(&id) {
            self.inflight_temps.push((self.serial + 1, vec![j.lin, j.runs]));
        }
    }

    /// Before the list closes: every texture of the kinds its shaders wrote goes into its title
    /// memory, in the console's tiling, recorded at the end of the list (module note).
    pub(crate) fn textures_back(&mut self) {
        if self.texback.written.is_empty() {
            return;
        }
        let Some(cb) = self.cb else { return };
        let ids = std::mem::take(&mut self.texback.written);
        let mut ready = vec![];
        for id in ids {
            if self.texback_job(id) {
                ready.push(id);
            }
        }
        if ready.is_empty() || self.detile.0 == vk::Pipeline::null() {
            return;
        }
        self.end_pass(cb);
        let (pipe, layout) = self.detile;
        unsafe {
            // The shaders' writes before the copies.
            self.barrier_all(cb);
            for id in &ready {
                let j = &self.texback.jobs[id];
                self.vk.cmd_copy_image_to_buffer(cb, j.image, vk::ImageLayout::GENERAL, j.lin.buf, &j.regions);
            }
            let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ);
            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[m], &[], &[]);
            self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            for id in &ready {
                let j = &self.texback.jobs[id];
                // detile.comp: dst.w[l] = src.w[t] per run; with the runs' offsets swapped, src is the
                // linear copy and dst the title memory.
                let mut pc = [0u8; 32];
                pc[..8].copy_from_slice(&j.lin.addr.to_le_bytes());
                pc[8..16].copy_from_slice(&j.dst.0.to_le_bytes());
                pc[16..24].copy_from_slice(&j.runs.addr.to_le_bytes());
                pc[24..28].copy_from_slice(&j.count.to_le_bytes());
                self.vk.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.vk.cmd_dispatch(cb, j.count.div_ceil(64), 1, 1);
                self.texback.made.0 += 1;
                self.texback.made.1 += j.lin.size;
            }
            // The title's CPU reads them once the list has run; later GPU work may read them too.
            let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[m], &[], &[]);
        }
        // The list's own state is gone (a compute pipeline of ours is bound).
        self.bound.0 = vk::CommandBuffer::null();
        self.need_barrier = true;
        self.pf_count("tex: shader-written textures into title memory (texback)");
    }

    /// The job of texture `id`, made or brought up to date. False, noted, when it cannot be made.
    fn texback_job(&mut self, id: u64) -> bool {
        let Some(img) = self.images.get(&id).copied() else { return false };
        // The texture's key: `tex_keys` forgets a texture a copy wrote (`gpu_wrote`), as the ocean's
        // height map is (b1: written every frame, no key left), so from the placed key or the object.
        let key = self.tex_key_of(id);
        let info = match self.fill_info.get(&id) {
            Some(i) => Some((**i).clone()),
            None => self.tex.as_mut().and_then(|p| p(&key)).map(|(i, _)| i),
        };
        let d = img.desc;
        let what = || format!("{id:#x} {}x{} fmt {}", d.width, d.height, d.format);
        let Some(info) = info else {
            self.note("texback: shader-written texture the provider does not know (not written back)", what);
            return false;
        };
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else {
            let why = format!("{:?}", info.source);
            self.note("texback: shader-written texture without title memory (not written back)", || format!("{} {why}", what()));
            return false;
        };
        // One GPU range for the whole allocation (the fill path splits runs over umem pieces; these
        // textures are 16-512 KiB and one range so far: counted if not).
        let Some(loc) = self.tm.as_ref().and_then(|t| t.locate_span(address, tiled_bytes)).filter(|l| l.remaining >= tiled_bytes && l.device_address % 4 == 0) else {
            // Rule 32 (memtimeline 2026-11-29): no CPU path behind it; the title would read stale texels.
            let tl = umem::timeline::hole("texback destination not one GPU range", address);
            self.fail("texback: title memory not one GPU range (not written back)", || format!("{} at {address:#x}+{tiled_bytes:#x} {tl}", what()));
            return false;
        };
        let dst = (loc.device_address, tiled_bytes);
        if self.texback.jobs.get(&id).is_some_and(|j| j.image == img.image && j.dst == dst) {
            return true;
        }
        if let Some(old) = self.texback.jobs.remove(&id) {
            self.inflight_temps.push((self.serial + 1, vec![old.lin, old.runs]));
        }
        let runs = match info.detile_runs() {
            Ok(r) if !r.is_empty() && r.iter().all(|r| r[0] % 4 == 0 && r[1] % 4 == 0 && r[2] % 4 == 0 && r[0] + r[2] <= tiled_bytes && r[1] < 1 << 32) => r,
            r => {
                let e = format!("{:?}", r.map(|r| r.len()));
                self.note("texback: no 4-byte detile runs (not written back)", || format!("{} {e}", what()));
                return false;
            }
        };
        // First use: what the console's tiling is (the question whether a linear image in place
        // would do, plan item 8).
        self.note("texback: texture written back (first use; tiling, address)", || format!("{} {:?} swizzle {:?} mips {} at {address:#x}+{tiled_bytes:#x}, {} runs", what(), info.tiling, info.swizzle, info.mips, runs.len()));
        let words: Vec<u32> = runs.iter().flat_map(|r| [r[1] as u32, r[0] as u32, r[2] as u32]).collect();
        let Ok(rb) = self.d.buffer(words.len() as u64 * 4, vk::BufferUsageFlags::STORAGE_BUFFER, true) else { return false };
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), rb.ptr, words.len() * 4) };
        let lin_len = info.contents_bytes.next_multiple_of(4);
        let Ok(lin) = self.d.buffer(lin_len, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false) else {
            self.d.free_buf(rb);
            return false;
        };
        let aspect = aspect_of(img.fmt, false);
        let regions = info
            .subresources
            .iter()
            .filter(|s| img.level(s.mip).is_some() && s.layer < img.layers)
            .map(|s| {
                vk::BufferImageCopy::default()
                    .buffer_offset(s.offset)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(s.mip - img.base).base_array_layer(s.layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: s.depth.max(1) })
            })
            .collect();
        let count = runs.len() as u32;
        self.texback.jobs.insert(id, Job { image: img.image, dst, lin, runs: rb, count, regions });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_are_the_water_maps() {
        let d = |width, height, format| ResourceDesc { dimension: 3, alignment: 0, width, height, depth_or_array: 1, mips: 1, format, samples: 1, quality: 0, layout: 0, flags: 4 };
        assert!(wanted(&d(256, 256, 41)));
        assert!(wanted(&d(256, 256, 16)));
        assert!(!wanted(&d(256, 256, 2)));
        assert!(!wanted(&ResourceDesc { samples: 4, ..d(256, 256, 41) }));
    }
}
