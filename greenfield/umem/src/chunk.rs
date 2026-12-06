//! umem's chunks: how a chunk's memory is allocated (exported or not), booked, freed, and mapped
//! for the title's CPU views (`map_fd`): plain memory mmapped through the driver's DRM fd, or exported
//! memory mmapped through its dma-buf as the fallback (section "The file a chunk is mmapped from").

use crate::*;
use ash::vk;

/// The handle type umem's chunks are exported with when they are exported (`Mode::Export`,
/// the fallback), and so the one every buffer and image bound to them declares then
/// (VUID-vkBindImageMemory-memory-02728, VkSparseMemoryBind-memory-02730).
///
/// OPAQUE_FD, not DMA_BUF: the spec makes every export bit of a memory valid for each image bound to
/// it (VUID-VkExportMemoryAllocateInfo-handleTypes-09860), and RADV offers DMA_BUF images only with
/// DRM-format-modifier tiling, which it then requires a dedicated allocation for (radv_formats.c,
/// radv_device.c, Mesa 26.3): no image could be bound over a chunk, so linear textures could not be
/// in place (vkback `make_linear_in_place`). RADV's opaque fd is the same amdgpu dma-buf (it is mmapped
/// over the title's addresses, `map_fd`); [`dma_buf_fd`] checks that for every chunk.
pub const EXPORT: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;

/// Whether `fd` is a Linux dma-buf (`/dmabuf:` since Linux 5.3, `anon_inode:dmabuf` before), which
/// is what umem mmaps over the title's addresses.
pub(crate) fn dma_buf_fd(fd: i32) -> bool {
    std::fs::read_link(format!("/proc/self/fd/{fd}"))
        .is_ok_and(|l| { let l = l.to_string_lossy(); l.starts_with("/dmabuf:") || l == "anon_inode:dmabuf" })
}

/// A pinned byte range `[off, off + len)` inside a `umem` chunk, returned by
/// [`Memory::bind_sparse_image_spans`] and released by [`Memory::unpin_spans`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedSpan {
    pub chunk_id: u32,
    pub off: u64,
    pub len: u64,
}

/// A chunk's Vulkan objects before they are booked (`Memory::make_chunk`, `Memory::enter_chunk`).
pub(crate) struct RawChunk {
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) buffer: vk::Buffer,
    pub(crate) file: ChunkFile,
    pub(crate) device_address: u64,
}

pub(crate) struct Chunk {
    pub(crate) kind: Kind,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) buffer: vk::Buffer,
    pub(crate) file: ChunkFile,
    pub(crate) size: u64,
    pub(crate) device_address: u64,
    pub(crate) free: FreeList,
    pub(crate) dedicated: bool,
    /// Active in-place image pins `(off, end)` preventing subrange reuse or chunk destruction while bound.
    pub(crate) pinned_spans: Vec<(u64, u64)>,
    /// Freed pieces `(off, len)` whose release to `free` was deferred because they overlapped `pinned_spans`.
    pub(crate) deferred_frees: Vec<(u64, u64)>,
    /// Set when `destroy_chunk` was requested while `pinned_spans` was non-empty; destroyed once empty.
    pub(crate) pending_destroy: bool,
}

#[inline]
pub(crate) fn spans_overlap(a_off: u64, a_end: u64, b_off: u64, b_end: u64) -> bool {
    a_off < b_end && b_off < a_end
}

/// # Safety
///
/// `chunk_off + len` must lie in the chunk of `file`, and `[at, at+len)` must be a reserved range this
/// caller owns: `MAP_FIXED` replaces any mapping there.
pub(crate) unsafe fn map_fd(file: ChunkFile, chunk_off: u64, len: u64, at: usize, prot: i32) -> Result<()> {
    let _t = crate::span!("sys mmap");
    // SAFETY: per the contract (`ChunkFile::map_at`'s own).
    unsafe { file.map_at(chunk_off, len, at, prot) }.map_err(Error::Os)
}

impl Memory {
    /// # Safety
    ///
    /// `st` must be the state this `Memory` owns and held by the caller; the new chunk is entered
    /// into it under that lock.
    pub(crate) unsafe fn new_chunk(&self, st: &mut State, kind: Kind, size: u64, dedicated: bool) -> Result<u32> {
        // SAFETY: `size` is already priced by `can_grow` at the caller, and the chunk is entered
        // into `st` just below, so it cannot be left unbooked.
        let raw = unsafe { self.make_chunk(kind, size) }?;
        Ok(self.enter_chunk(st, kind, size, dedicated, raw))
    }

    /// A chunk's Vulkan objects (memory, buffer, device address, the file its CPU views map), made without the state lock:
    /// vkAllocateMemory with the export takes ~0.7 ms (stream4 m1-old: `vk new_chunk` 1,177 ms for 1,614 calls
    /// in 5 s of the streaming phase, all inside `held pool_view`). [`Self::enter_chunk`] books it.
    ///
    /// # Safety
    ///
    /// The caller must price `size` against `can_grow` and either enter the returned chunk with
    /// [`Self::enter_chunk`] under the state lock or free it with [`Self::free_raw_chunk`] on error.
    pub(crate) unsafe fn make_chunk(&self, kind: Kind, size: u64) -> Result<RawChunk> {
        let _t = crate::span!("vk new_chunk");
        let _tag = memreport::tag(["umem chunk vram", "umem chunk gtt", "umem chunk gttwc"][kind.index()]);
        let ty = self.types[kind.index()].ok_or(Error::NoMemoryType(kind))?;
        let handle = self.chunk_handle();
        let export = !handle.is_empty();
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut exp = vk::ExportMemoryAllocateInfo::default().handle_types(handle);
        let mut ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut flags);
        if export { ai = ai.push_next(&mut exp); }
        // SAFETY: `ty` was checked against this device's types, the export (fallback only) and address
        // flags are enabled features, and the allocation is owned by `self` until freed.
        let memory = unsafe { self.device.allocate_memory(&ai, None) }
            .map_err(|e| if e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY || e == vk::Result::ERROR_OUT_OF_HOST_MEMORY
                { Error::OutOfMemory(kind) } else { e.into() })?;
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
        use vk::BufferUsageFlags as U;
        let mut bci = vk::BufferCreateInfo::default().size(size)
            .usage(U::TRANSFER_SRC | U::TRANSFER_DST | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER
                | U::UNIFORM_BUFFER | U::VERTEX_BUFFER | U::INDEX_BUFFER | U::INDIRECT_BUFFER
                | U::STORAGE_TEXEL_BUFFER | U::UNIFORM_TEXEL_BUFFER);
        if export { bci = bci.push_next(&mut ext); }
        // SAFETY: the usage bits are supported by this device and the external-memory info (fallback
        // only) names the export handle type enabled at creation.
        let buffer = match unsafe { self.device.create_buffer(&bci, None) } {
            Ok(b) => b,
            Err(e) => { unsafe { self.device.free_memory(memory, None) }; return Err(e.into()); }
        };
        // SAFETY: `buffer` was made above and is not bound to a memory yet.
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let fail = |e: Error| {
            // SAFETY: both handles were made in this function and are owned by it on every error path.
            unsafe { self.device.destroy_buffer(buffer, None); self.device.free_memory(memory, None) };
            e
        };
        if req.memory_type_bits & (1 << ty) == 0 { return Err(fail(Error::NoMemoryType(kind))); }
        // SAFETY: the memory's type was checked against `req` and neither handle is in use yet.
        if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } { return Err(fail(e.into())); }
        // SAFETY: the buffer was created with SHADER_DEVICE_ADDRESS usage and `device_address` is enabled.
        let da = unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        if let Mode::Drm { fd } = self.chunk_mode {
            let maps_fd = self.maps_fd.expect("maps_fd open in Mode::Drm");
            // SAFETY: host-visible memory made above, mapped by no one.
            return match unsafe { offset_of(&self.device, maps_fd, memory) } {
                Ok(Mapped { offset: base, .. }) => Ok(RawChunk { memory, buffer, file: ChunkFile { fd, base, owned: false }, device_address: da }),
                Err(e) => Err(fail(Error::Setup(format!("chunk's DRM mapping offset: {e}")))),
            };
        }
        // SAFETY: `memory` was allocated with the `handle` export type and is still owned here.
        let fd = match unsafe { self.fdx.get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(memory)
            .handle_type(handle)) } {
            Ok(fd) => fd,
            Err(e) => return Err(fail(e.into())),
        };
        // The fd is mmapped over title addresses (`map_fd`): an opaque fd that is not a dma-buf is
        // deliberately unhandled (AGENTS.md rule 36), never mapped.
        if !dma_buf_fd(fd) {
            // SAFETY: `fd` was returned just above and is owned here.
            unsafe { libc::close(fd) };
            return Err(fail(Error::Setup("the driver's opaque memory fd is not a dma-buf (umem mmaps it): deliberately unhandled".into())));
        }
        Ok(RawChunk { memory, buffer, file: ChunkFile { fd, base: 0, owned: true }, device_address: da })
    }

    /// Frees a chunk's objects: one made by [`Self::make_chunk`] and never booked (no mapping, bind or GPU use
    /// named it), or a buried one the GPU is done with (`reap`).
    ///
    /// # Safety
    ///
    /// `raw` must come from `make_chunk` on this device, and no mapping, bind or GPU use may name it
    /// any more: closing an owned fd invalidates the dma-buf mapping.
    pub(crate) unsafe fn free_raw_chunk(&self, raw: RawChunk) {
        // SAFETY: no mapping uses the chunk's file per contract; shared DRM fds (`owned: false`) stay open.
        unsafe { raw.file.close() };
        // SAFETY: the buffer and memory belong to `self.device` and are not in flight per contract.
        unsafe { self.device.destroy_buffer(raw.buffer, None) };
        unsafe { self.device.free_memory(raw.memory, None) };
    }

    /// Books a chunk made by [`Self::make_chunk`] (under the state lock).
    pub(crate) fn enter_chunk(&self, st: &mut State, kind: Kind, size: u64, dedicated: bool, raw: RawChunk) -> u32 {
        let RawChunk { memory, buffer, file, device_address: da } = raw;
        let id = st.next_chunk;
        st.next_chunk += 1;
        bindlog::line(format_args!("chunk new {id} mem={:#x} buf={:#x} da={da:#x} size={size:#x} {kind:?}",
            vk::Handle::as_raw(memory), vk::Handle::as_raw(buffer)));
        st.chunks.insert(id, Chunk { kind, memory, buffer, file, size, device_address: da,
            free: FreeList::new(size), dedicated, pinned_spans: Vec::new(), deferred_frees: Vec::new(), pending_destroy: false });
        st.by_kind[kind.index()].push(id);
        self.held[kind.index()].fetch_add(size, Relaxed);
        st.stats.chunks_created += 1;
        id
    }

    /// Atomically looks up the chunk backing `cpu` under the state lock and pins `[off, off + len)`
    /// so it cannot be reused by `alloc_piece` or destroyed/buried while an in-place image binds it.
    /// Returns `(memory, chunk_offset, contiguous_run, memory_type_index, kind, chunk_id, cpu_mapped)`.
    /// Callers must pair every `Some` with [`Self::unpin_chunk`] using the same `(chunk_id, off, len)`
    /// once the image is destroyed after GPU retirement.
    pub fn pin_memory(&self, cpu: usize, len: u64) -> Option<(vk::DeviceMemory, u64, u64, u32, Kind, u32, bool)> {
        let mut st = crate::lockwait::lock(&self.state).unwrap();
        let (&start, m) = st.maps.range(..=cpu).next_back()?;
        if cpu >= start + m.len as usize {
            return None;
        }
        let delta = (cpu - start) as u64;
        let off = m.chunk_off + delta;
        let run = m.run.saturating_sub(delta);
        let chunk_id = m.chunk;
        let cpu_mapped = m.cpu;
        let c = st.chunks.get_mut(&chunk_id)?;
        if c.pending_destroy || off >= c.size {
            return None;
        }
        let ty = self.types[c.kind.index()]?;
        let end = off.saturating_add(len).min(c.size);
        c.pinned_spans.push((off, end));
        Some((c.memory, off, run.min(c.size - off), ty, c.kind, chunk_id, cpu_mapped))
    }

    /// Two-phase validate-then-pin opaque sparse image bind across one or more `umem` VRAM chunks.
    ///
    /// Phase 1 (read-only under `state`): walks `st.maps` across `[cpu, cpu + req.size)`, verifies
    /// zero unmapped gaps, every extent is `Kind::Vram` with `!pending_destroy` and `mem_type_bits`
    /// compatible, merges adjacent contiguous same-chunk extents, and checks `req.alignment` on
    /// every `resource_offset`, `memory_offset`, and span `size` (`VUID-VkSparseMemoryBind-size-01098`).
    /// Returns `None` with zero mutations if any check fails.
    ///
    /// Phase 2: pins every constituent span in `Chunk::pinned_spans`, queues
    /// `VkSparseImageOpaqueMemoryBindInfo` on `umem`'s `sparse_queue` (ordered through `Order::tl`
    /// so subsequent `vkback` submissions wait with zero CPU stalls), and returns `(spans, cpu_mapped)`.
    pub fn bind_sparse_image_spans(
        &self,
        image: vk::Image,
        cpu: usize,
        req: vk::MemoryRequirements,
    ) -> Option<(Vec<PinnedSpan>, bool)> {
        if req.size == 0 {
            return None;
        }
        let len_usize = usize::try_from(req.size).ok()?;
        let end_cpu = cpu.checked_add(len_usize)?;
        let align = req.alignment.max(1);
        let _send = self.send_after();
        let mut st = crate::lockwait::lock(&self.state).unwrap();

        // Phase 1: validate every mapping slice covering [cpu, end_cpu) without mutating state.
        let mut merged: Vec<(u32, vk::DeviceMemory, u64, u64)> = Vec::new();
        let mut cur = cpu;
        let mut all_cpu = true;
        while cur < end_cpu {
            let (&start, m) = st.maps.range(..=cur).next_back()?;
            let map_end = start.checked_add(usize::try_from(m.len).ok()?)?;
            if cur >= map_end {
                return None;
            }
            let delta = (cur - start) as u64;
            let take = ((map_end - cur) as u64).min((end_cpu - cur) as u64);
            let chunk_off = m.chunk_off.checked_add(delta)?;
            let c = st.chunks.get(&m.chunk)?;
            if c.kind != Kind::Vram || c.pending_destroy || chunk_off.checked_add(take)? > c.size {
                return None;
            }
            let ty = self.types[c.kind.index()]?;
            if req.memory_type_bits & (1u32 << ty) == 0 {
                return None;
            }
            all_cpu &= m.cpu;
            let mut extended = false;
            if let Some(last) = merged.last_mut() {
                if last.0 == m.chunk && last.2 + last.3 == chunk_off {
                    last.3 += take;
                    extended = true;
                }
            }
            if !extended {
                merged.push((m.chunk, c.memory, chunk_off, take));
            }
            cur += take as usize;
        }
        let mut res_off = 0u64;
        for &(_, _, chunk_off, span_len) in &merged {
            if !res_off.is_multiple_of(align) || !chunk_off.is_multiple_of(align) {
                return None;
            }
            if !span_len.is_multiple_of(align) && res_off + span_len != req.size {
                return None;
            }
            res_off += span_len;
        }
        if res_off != req.size || merged.is_empty() {
            return None;
        }

        // Phase 2: pin all constituent spans and queue opaque sparse image bind.
        let mut spans = Vec::with_capacity(merged.len());
        let mut binds = Vec::with_capacity(merged.len());
        let mut offset = 0u64;
        for (chunk_id, memory, chunk_off, span_len) in merged {
            let c = st.chunks.get_mut(&chunk_id).expect("validated chunk exists");
            c.pinned_spans.push((chunk_off, chunk_off + span_len));
            spans.push(PinnedSpan { chunk_id, off: chunk_off, len: span_len });
            binds.push(vk::SparseMemoryBind {
                resource_offset: offset,
                size: span_len,
                memory,
                memory_offset: chunk_off,
                flags: vk::SparseMemoryBindFlags::empty(),
            });
            offset += span_len;
        }
        st.pending_image_binds.push((image, binds));
        self.order.mark_dirty();
        Some((spans, all_cpu))
    }

    /// Releases all chunk span pins acquired via [`Self::bind_sparse_image_spans`].
    pub fn unpin_spans(&self, spans: &[PinnedSpan]) {
        for s in spans {
            self.unpin_chunk(s.chunk_id, s.off, s.len);
        }
    }

    /// Releases one span pin acquired via [`Self::pin_memory`], flushes any deferred `free_piece`
    /// extents that no longer overlap any active pin back to the chunk's free list, and destroys
    /// the chunk if it is now empty (or was deferred for destruction) and unpinned.
    pub fn unpin_chunk(&self, id: u32, off: u64, len: u64) {
        let mut st = crate::lockwait::lock(&self.state).unwrap();
        let destroy = if let Some(c) = st.chunks.get_mut(&id) {
            let end = off.saturating_add(len).min(c.size);
            if let Some(idx) = c.pinned_spans.iter().position(|&s| s == (off, end)) {
                c.pinned_spans.swap_remove(idx);
            } else {
                debug_assert!(false, "unpin_chunk on unpinned span ({id}, {off:#x}..{end:#x})");
            }
            if !c.deferred_frees.is_empty() {
                let mut i = 0;
                while i < c.deferred_frees.len() {
                    let (f_off, f_len) = c.deferred_frees[i];
                    let f_end = f_off + f_len;
                    let still_pinned = c.pinned_spans.iter().any(|&(p_off, p_end)| spans_overlap(f_off, f_end, p_off, p_end));
                    if !still_pinned {
                        c.deferred_frees.swap_remove(i);
                        c.free.free(f_off, f_len);
                    } else {
                        i += 1;
                    }
                }
            }
            let unpinned = c.pinned_spans.is_empty();
            let empty_now = unpinned && c.deferred_frees.is_empty() && c.free.free_bytes() == c.size;
            let dedicated = c.dedicated;
            let kind = c.kind;
            let pending = c.pending_destroy;
            if unpinned && pending {
                true
            } else if empty_now {
                let others = st.by_kind[kind.index()].iter().filter(|&&x| x != id).count();
                dedicated || others > 0
            } else {
                false
            }
        } else {
            false
        };
        if destroy {
            // SAFETY: `st` is held, no live mappings/pieces remain, and `pinned_spans` is empty.
            unsafe { self.destroy_chunk(&mut st, id) };
        }
    }

    /// # Safety
    ///
    /// `st` must be held and `id` must name a chunk of this `Memory` with no live mappings or GPU
    /// use: `unbind_stale` flushes the queued unbinds before `bury` frees the handles.
    pub(crate) unsafe fn destroy_chunk(&self, st: &mut State, id: u32) {
        if let Some(c) = st.chunks.get_mut(&id) {
            if !c.pinned_spans.is_empty() {
                c.pending_destroy = true;
                return;
            }
        }
        self.unbind_stale(st, id, 0, u64::MAX);
        if let Some(c) = st.chunks.remove(&id) {
            bindlog::line(format_args!("chunk dead {id} da={:#x} size={:#x}", c.device_address, c.size));
            // SAFETY: the chunk was just removed from `st`, so nothing else can name it.
            unsafe { self.bury(st, RawChunk { memory: c.memory, buffer: c.buffer, file: c.file, device_address: c.device_address }) };
            st.by_kind[c.kind.index()].retain(|&x| x != id);
            self.held[c.kind.index()].fetch_sub(c.size, Relaxed);
            st.stats.chunks_freed += 1;
        }
    }
}

// ---- The file a chunk is mmapped from ----
// How umem's chunks are mapped for the CPU: which file is mmapped over the title's addresses, at
// which offset.
//
// **DRM (the default where its setup check passes):** chunks are plain device memory, not exported.
// An image bound to them needs no external info, so RADV gives it DCC/HTILE and no dedicated
// allocation: render targets can live over the title's own memory (rtinplace, 2026-12-01). Each chunk
// is mapped once with vkMapMemory to learn where the driver's mapping comes from: `PROCMAP_QUERY` on
// /proc/self/maps gives the DRM render node and the buffer object's mmap offset, and the title's
// views then mmap RADV's own render-node fd (a dup of it, found at setup) at that offset.
//
// `UMEM_CHUNK_EXPORT=1` forces exported chunks (OPAQUE_FD dma-buf) on hardware that passes the check,
// so both paths stay tested on the reference card (rule 41). Owner: rtinplace (2026-12-01). Reason:
// the fallback must keep working. Removal: not planned (kept with the fallback).

/// The file a chunk is mmapped from: `fd` at file offset `base` holds the chunk's byte 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkFile {
    pub fd: i32,
    pub base: u64,
    /// The fd is the chunk's own (its dma-buf) and is closed with it; the DRM fd is shared.
    pub owned: bool,
}

impl ChunkFile {
    /// The file offset of the chunk's byte `chunk_off`.
    pub fn off(self, chunk_off: u64) -> u64 {
        self.base + chunk_off
    }

    /// Maps `len` bytes of the chunk from `chunk_off` at `at` (`MAP_FIXED | MAP_SHARED`, replacing what is
    /// there). A dma-buf maps at any offset. The DRM fd maps only from a buffer object's first page
    /// (`drm_gem_mmap` exact lookup), so a piece further in is mapped from `base` at a free address,
    /// moved to `at` (`mremap` with `MREMAP_FIXED`), and the prefix unmapped.
    ///
    /// # Safety
    ///
    /// `[at, at + len)` must be address space the caller owns; `chunk_off + len` within the chunk.
    pub unsafe fn map_at(self, chunk_off: u64, len: u64, at: usize, prot: i32) -> std::io::Result<()> {
        let fixed = libc::MAP_SHARED | libc::MAP_FIXED;
        if self.owned || chunk_off == 0 {
            // SAFETY: per contract; MAP_FIXED over the caller's own range, checked below.
            let p = unsafe { libc::mmap(at as *mut _, len as usize, prot, fixed, self.fd, self.off(chunk_off) as libc::off_t) };
            return if p == libc::MAP_FAILED { Err(std::io::Error::last_os_error()) } else { Ok(()) };
        }
        let whole = (chunk_off + len) as usize;
        // SAFETY: a fresh shared mapping at a free address, from the object's first page.
        let t = unsafe { libc::mmap(std::ptr::null_mut(), whole, prot, libc::MAP_SHARED, self.fd, self.base as libc::off_t) };
        if t == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: the tail of the mapping just made, moved over the caller's own range (MREMAP_FIXED replaces
        // what is there, as MAP_FIXED does).
        let m = unsafe { libc::mremap(t.add(chunk_off as usize), len as usize, len as usize, libc::MREMAP_MAYMOVE | libc::MREMAP_FIXED, at as *mut libc::c_void) };
        let err = (m == libc::MAP_FAILED).then(std::io::Error::last_os_error);
        // SAFETY: the bytes before the piece (and the whole mapping if the move failed) are ours to unmap.
        unsafe { libc::munmap(t, if err.is_some() { whole } else { chunk_off as usize }) };
        err.map_or(Ok(()), Err)
    }

    /// A temporary read-only mapping of `len` bytes from `chunk_off` (page-aligned) at a free address, for
    /// our own reads (`read_backing`, the stray-write detector).
    pub fn map_read(self, chunk_off: u64, len: usize) -> std::io::Result<TempMap> {
        let from = if self.owned { chunk_off } else { 0 };
        let whole = (chunk_off - from) as usize + len;
        // SAFETY: a fresh read-only shared mapping at a free address, unmapped by `TempMap`'s drop.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), whole, libc::PROT_READ, libc::MAP_SHARED, self.fd, self.off(from) as libc::off_t) };
        if p == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `chunk_off - from` is within the mapping just made.
        Ok(TempMap { at: p, len: whole, data: unsafe { (p as *const u8).add((chunk_off - from) as usize) } })
    }

    /// Closes the fd if the chunk owns it.
    ///
    /// # Safety
    ///
    /// No mapping may still be made from this chunk's fd afterwards (existing mappings stay valid).
    pub unsafe fn close(self) {
        if self.owned {
            // SAFETY: the chunk's own dma-buf fd, not used again per contract.
            unsafe { libc::close(self.fd) };
        }
    }
}

/// A mapping made by [`ChunkFile::map_read`], unmapped when dropped.
pub(crate) struct TempMap {
    at: *mut libc::c_void,
    len: usize,
    /// The first byte asked for.
    pub data: *const u8,
}

impl Drop for TempMap {
    fn drop(&mut self) {
        // SAFETY: the mapping `map_read` made, used by no one after this.
        unsafe { libc::munmap(self.at, self.len) };
    }
}

/// How the chunks are mapped (decided once at setup, `Mode::pick`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Plain memory, mmapped from the driver's DRM fd (a dup, owned by umem for the device's life).
    Drm { fd: i32 },
    /// Exported memory (`crate::EXPORT`), mmapped from each chunk's dma-buf.
    Export,
}

/// `UMEM_CHUNK_EXPORT` (module comment): read once; a value other than 0 or 1 falls back to Export with the reason.
pub(crate) fn forced_export() -> std::result::Result<bool, String> {
    parse_forced_export(std::env::var("UMEM_CHUNK_EXPORT").ok().as_deref())
}

fn parse_forced_export(val: Option<&str>) -> std::result::Result<bool, String> {
    match val {
        None => Ok(false),
        Some(v) => match v.trim() {
            "" | "0" => Ok(false),
            "1" => Ok(true),
            o => Err(format!("UMEM_CHUNK_EXPORT={o:?}: 0 or 1")),
        },
    }
}

/// `struct procmap_query` (linux/fs.h, Linux 6.11): the kernel's description of the mapping at an
/// address of this process.
#[repr(C)]
#[derive(Default, Debug)]
struct ProcmapQuery {
    size: u64,
    query_flags: u64,
    query_addr: u64,
    vma_start: u64,
    vma_end: u64,
    vma_flags: u64,
    vma_page_size: u64,
    vma_offset: u64,
    inode: u64,
    dev_major: u32,
    dev_minor: u32,
    vma_name_size: u32,
    build_id_size: u32,
    vma_name_addr: u64,
    build_id_addr: u64,
}

/// `PROCMAP_QUERY` = `_IOWR('f', 17, struct procmap_query)`.
const PROCMAP_QUERY: u64 = (3 << 30) | ((std::mem::size_of::<ProcmapQuery>() as u64) << 16) | ((b'f' as u64) << 8) | 17;

/// The mapped file of a mapping: its offset, and the device and inode of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mapped {
    pub offset: u64,
    pub dev: u64,
    pub inode: u64,
}

/// The mapping that starts at `addr`, from /proc/self/maps' fd `maps` (kept open). None when nothing
/// starts exactly there or the kernel has no PROCMAP_QUERY.
pub(crate) fn mapping_at(maps: i32, addr: u64) -> Option<Mapped> {
    let mut q = ProcmapQuery { size: std::mem::size_of::<ProcmapQuery>() as u64, query_addr: addr, ..Default::default() };
    // SAFETY: `q` is a valid procmap_query of the size it declares, and no name or build-id buffer is
    // passed (their sizes are 0), so the kernel writes only into `q`.
    let r = unsafe { libc::ioctl(maps, PROCMAP_QUERY as _, &mut q as *mut ProcmapQuery) };
    (r == 0 && q.vma_start == addr).then_some(Mapped { offset: q.vma_offset, dev: libc::makedev(q.dev_major, q.dev_minor), inode: q.inode })
}

/// Opens /proc/self/maps for [`mapping_at`].
pub(crate) fn open_maps() -> std::result::Result<i32, String> {
    // SAFETY: a NUL-terminated path; the fd is checked.
    let fd = unsafe { libc::open(c"/proc/self/maps".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
    if fd < 0 { Err(format!("open /proc/self/maps: {}", std::io::Error::last_os_error())) } else { Ok(fd) }
}

/// The file offset of `memory`'s CPU mapping (vkMapMemory, unmapped again): where `fd`-style mmaps
/// of its pages start.
///
/// # Safety
///
/// `memory` must be host-visible memory of `device`, not mapped by anyone else now.
pub(crate) unsafe fn offset_of(device: &ash::Device, maps: i32, memory: vk::DeviceMemory) -> std::result::Result<Mapped, String> {
    // SAFETY: host-visible and not mapped, per contract; unmapped below on every path.
    let p = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.map_err(|e| format!("vkMapMemory: {e}"))?;
    let at = mapping_at(maps, p as u64);
    // SAFETY: mapped just above.
    unsafe { device.unmap_memory(memory) };
    at.ok_or_else(|| format!("no mapping of its own at the vkMapMemory pointer {p:?} (PROCMAP_QUERY)"))
}

impl Mode {
    /// Decides chunk mode at setup. Skips opening `/proc/self/maps` when `UMEM_CHUNK_EXPORT=1` is forced.
    /// Returns `(mode, maps_fd, fallback_reason)`.
    ///
    /// # Safety
    ///
    /// `ty` must be a host-visible memory type of `device`.
    pub(crate) unsafe fn pick(device: &ash::Device, ty: u32) -> (Mode, Option<i32>, String) {
        match forced_export() {
            Ok(true) => return (Mode::Export, None, "UMEM_CHUNK_EXPORT=1".into()),
            Ok(false) => {}
            Err(e) => return (Mode::Export, None, e),
        }
        let maps_fd = match open_maps() {
            Ok(fd) => fd,
            Err(e) => return (Mode::Export, None, e),
        };
        // SAFETY: per contract.
        match unsafe { drm_fd(device, maps_fd, ty) } {
            Ok(fd) => (Mode::Drm { fd }, Some(maps_fd), String::new()),
            Err(e) => {
                // SAFETY: `maps_fd` was opened just above and is not needed in Mode::Export.
                unsafe { libc::close(maps_fd) };
                (Mode::Export, None, e)
            }
        }
    }
}

/// [`Mode::pick`]'s search: the dup'd driver fd.
unsafe fn drm_fd(device: &ash::Device, maps: i32, ty: u32) -> std::result::Result<i32, String> {
    const LEN: u64 = 64 << 10;
    // SAFETY: a plain allocation of a valid type, freed below on every path.
    let memory = unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(LEN).memory_type_index(ty), None) }
        .map_err(|e| format!("vkAllocateMemory: {e}"))?;
    // SAFETY: the memory was just made, host-visible per contract, mapped by no one.
    let res = unsafe { search(device, maps, memory, LEN) };
    // SAFETY: made above; nothing maps or uses it any more (`search` unmapped everything).
    unsafe { device.free_memory(memory, None) };
    res
}

unsafe fn search(device: &ash::Device, maps: i32, memory: vk::DeviceMemory, len: u64) -> std::result::Result<i32, String> {
    // SAFETY: per contract; unmapped at the end.
    let p = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.map_err(|e| format!("vkMapMemory: {e}"))? as *mut u64;
    let found = (|| {
        let m = mapping_at(maps, p as u64).ok_or("no mapping of its own at the vkMapMemory pointer (PROCMAP_QUERY: kernel older than 6.11?)")?;
        let off = m.offset;
        let dir = std::fs::read_dir("/proc/self/fd").map_err(|e| format!("/proc/self/fd: {e}"))?;
        let mut tried = 0;
        for e in dir.flatten() {
            let Some(fd) = e.file_name().to_str().and_then(|s| s.parse::<i32>().ok()) else { continue };
            // SAFETY: fstat into a zeroed stat; an fd closed meanwhile only fails.
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(fd, &mut st) } != 0 || st.st_mode & libc::S_IFMT != libc::S_IFCHR || st.st_dev != m.dev || st.st_ino != m.inode {
                continue;
            }
            tried += 1;
            // SAFETY: a fresh shared mapping anywhere, unmapped below; MAP_FAILED is checked.
            let q = unsafe { libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, off as libc::off_t) };
            if q == libc::MAP_FAILED {
                continue;
            }
            let q = q as *mut u64;
            // Both ways: written through the driver's pointer, read through ours, and back.
            // SAFETY: both point at `len` bytes of the same memory, volatile so neither access is elided.
            let same = unsafe {
                std::ptr::write_volatile(p, 0x756d_656d_6472_6d31);
                let a = std::ptr::read_volatile(q) == 0x756d_656d_6472_6d31;
                std::ptr::write_volatile(q.add(1), 0x6261_636b_7761_7264);
                a && std::ptr::read_volatile(p.add(1)) == 0x6261_636b_7761_7264
            };
            // SAFETY: mapped above.
            unsafe { libc::munmap(q as *mut _, len as usize) };
            if same {
                // SAFETY: duplicates a valid fd; umem owns the copy for the device's life.
                let d = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
                return if d < 0 { Err(format!("dup of fd {fd}: {}", std::io::Error::last_os_error())) } else { Ok(d) };
            }
        }
        Err(format!("no fd of the mapped file (dev {:#x} inode {}; {tried} tried) maps offset {off:#x} to the same bytes", m.dev, m.inode))
    })();
    // SAFETY: mapped above.
    unsafe { device.unmap_memory(memory) };
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procmap_query_matches_the_kernel_layout() {
        // linux/fs.h: 104 bytes, PROCMAP_QUERY 0xc0686611.
        assert_eq!(std::mem::size_of::<ProcmapQuery>(), 104);
        assert_eq!(PROCMAP_QUERY, 0xc068_6611);
    }

    #[test]
    fn a_file_mapping_reports_its_offset() {
        // A memfd mapped from page 2: the query gives that offset (no GPU needed).
        let page = 4096u64;
        // SAFETY: a fresh memfd, sized, mapped and closed in this test.
        unsafe {
            let fd = libc::memfd_create(c"umem-test".as_ptr(), 0);
            assert!(fd >= 0);
            assert_eq!(libc::ftruncate(fd, (4 * page) as i64), 0);
            let p = libc::mmap(std::ptr::null_mut(), page as usize, libc::PROT_READ, libc::MAP_SHARED, fd, (2 * page) as i64);
            assert_ne!(p, libc::MAP_FAILED);
            let maps = open_maps().unwrap();
            let got = mapping_at(maps, p as u64);
            let mut st: libc::stat = std::mem::zeroed();
            assert_eq!(libc::fstat(fd, &mut st), 0);
            assert_eq!(mapping_at(maps, p as u64 + 8), None, "only a mapping that starts at the address");
            libc::munmap(p, page as usize);
            libc::close(maps);
            libc::close(fd);
            assert_eq!(got, Some(Mapped { offset: 2 * page, dev: st.st_dev, inode: st.st_ino }));
        }
    }

    #[test]
    fn unowned_chunk_file_close_preserves_shared_fd() {
        // SAFETY: fresh memfd closed explicitly at the end of the test.
        unsafe {
            let fd = libc::memfd_create(c"umem-shared".as_ptr(), 0);
            assert!(fd >= 0);
            let shared = ChunkFile { fd, base: 0x1000, owned: false };
            shared.close();
            // Shared DRM fd must remain valid/open after chunk-level close().
            assert_ne!(libc::fcntl(fd, libc::F_GETFD), -1);

            let owned = ChunkFile { fd, base: 0, owned: true };
            owned.close();
            // Owned dma-buf fd must be closed after close().
            assert_eq!(libc::fcntl(fd, libc::F_GETFD), -1);
        }
    }

    #[test]
    fn driver_chunk_handle_reflects_mode_and_parse_forced_export() {
        let drv = Driver::of();
        assert!(drv.chunk_handle(false).is_empty());
        assert_eq!(drv.chunk_handle(true), EXPORT);
        assert_eq!(parse_forced_export(None), Ok(false));
        assert_eq!(parse_forced_export(Some("")), Ok(false));
        assert_eq!(parse_forced_export(Some("0")), Ok(false));
        assert_eq!(parse_forced_export(Some("1")), Ok(true));
        assert!(parse_forced_export(Some("2")).is_err());
    }
}
