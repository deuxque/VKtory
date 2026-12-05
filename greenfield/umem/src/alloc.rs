//! Block suballocation: heap budget and growth policy, and pieces cut from chunks.
//!
//! `budget`/`can_grow` price memory against the heap; `alloc_piece`, `free_piece` and
//! `alloc_extents` hand out and return suballocated pieces of a chunk. The state they touch
//! (`State`, `Chunk`, `ExtentState`, `Budget`, `Kind`) lives in `lib.rs`.

use crate::lookup::PAGE;
use crate::{Budget, Error, ExtentState, Kind, Memory, Result, State, KIB};
use ash::vk;
use std::sync::atomic::Ordering::Relaxed;

impl Memory {
    pub fn budget(&self, kind: Kind) -> Budget {
        let mut b = self.heap_budget(kind);
        b.held = self.held[kind.index()].load(Relaxed);
        b.used = self.used[kind.index()].load(Relaxed);
        b
    }

    fn heap_budget(&self, kind: Kind) -> Budget {
        unsafe {
            let h = self.heaps[kind.index()] as usize;
            let mut bud = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut bud);
            self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2);
            let size = p2.memory_properties.memory_heaps[h].size;
            if self.has_budget {
                Budget { heap_size: size, heap_budget: bud.heap_budget[h], heap_usage: bud.heap_usage[h], ..Default::default() }
            } else {
                Budget { heap_size: size, heap_budget: size, heap_usage: 0, ..Default::default() }
            }
        }
    }

    /// Would one more buffer object of `size` fit the policy for `kind`?
    pub(crate) fn can_grow(&self, kind: Kind, size: u64) -> bool {
        if kind != Kind::Vram { return true; }
        if let Some(l) = self.cfg.vram_limit {
            if self.held[0].load(Relaxed) + size > l { return false; }
        }
        let b = self.heap_budget(kind);
        b.heap_budget.saturating_sub(b.heap_usage) >= size + self.cfg.vram_headroom
    }

    /// One piece (<= max_bo): suballocate from a chunk, or a dedicated BO if big.
    ///
    /// # Safety
    ///
    /// `st` must be held. The caller must price `len` with `can_grow` before this call and release
    /// the returned piece with `free_piece` once no mapping or GPU use names it.
    unsafe fn alloc_piece(&self, st: &mut State, kind: Kind, len: u64) -> Result<(u32, u64)> {
        let align = if len >= 64 * KIB { 64 * KIB } else { PAGE };
        let chunk_size = self.cfg.chunk_size.min(self.max_bo);
        if len <= chunk_size / 2 {
            for &id in &st.by_kind[kind.index()] {
                let c = st.chunks.get_mut(&id).unwrap();
                if c.dedicated || c.pending_destroy { continue; }
                if let Some(off) = c.free.alloc(len, align) { return Ok((id, off)); }
            }
            let size = chunk_size;
            if !self.can_grow(kind, size) { return Err(Error::OutOfMemory(kind)); }
            // SAFETY: `can_grow` passed just above and the chunk is entered into `st` under the lock.
            let id = unsafe { self.new_chunk(st, kind, size, false) }?;
            let off = st.chunks.get_mut(&id).unwrap().free.alloc(len, align).unwrap();
            Ok((id, off))
        } else {
            if !self.can_grow(kind, len) { return Err(Error::OutOfMemory(kind)); }
            // SAFETY: `can_grow` passed just above and the dedicated chunk is entered into `st`.
            let id = unsafe { self.new_chunk(st, kind, len, true) }?;
            st.chunks.get_mut(&id).unwrap().free.alloc(len, PAGE).unwrap();
            Ok((id, 0))
        }
    }

    /// # Safety
    ///
    /// `st` must be held, and `(id, off, len)` must name a piece returned by `alloc_piece` that no
    /// mapping or GPU use still names; `unbind_stale` flushes unbinds before a chunk is destroyed.
    pub(crate) unsafe fn free_piece(&self, st: &mut State, id: u32, off: u64, len: u64) {
        self.unbind_stale(st, id, off, off + len);
        let c = st.chunks.get_mut(&id).unwrap();
        let end = off + len;
        if c.pinned_spans.iter().any(|&(p_off, p_end)| crate::chunk::spans_overlap(off, end, p_off, p_end)) {
            c.deferred_frees.push((off, len));
            return;
        }
        c.free.free(off, len);
        let empty = c.free.free_bytes() == c.size;
        let dedicated = c.dedicated;
        let kind = c.kind;
        if empty {
            let others = st.by_kind[kind.index()].iter().filter(|&&x| x != id).count();
            if dedicated || others > 0 {
                // SAFETY: the piece is empty, so the whole chunk has no live users.
                unsafe { self.destroy_chunk(st, id) };
            }
        }
    }

    /// # Safety
    ///
    /// `st` must be held; the returned extents must be freed with `free_piece` by the caller, and
    /// each piece's `can_grow` contract must hold before `alloc_piece` is called.
    pub(crate) unsafe fn alloc_extents(&self, st: &mut State, kind: Kind, len: u64) -> Result<Vec<ExtentState>> {
        let mut out: Vec<ExtentState> = Vec::new();
        let mut off = 0;
        while off < len {
            let n = (len - off).min(self.max_bo);
            // SAFETY: `n <= len` was already priced by the caller via `can_grow`.
            match unsafe { self.alloc_piece(st, kind, n) } {
                Ok((chunk, chunk_off)) => out.push(ExtentState { block_off: off, len: n, chunk, chunk_off }),
                Err(e) => {
                    for x in out {
                        self.used[kind.index()].fetch_sub(x.len, Relaxed);
                        // SAFETY: these pieces were made by `alloc_piece` above and have no other users.
                        unsafe { self.free_piece(st, x.chunk, x.chunk_off, x.len) };
                    }
                    return Err(e);
                }
            }
            self.used[kind.index()].fetch_add(n, Relaxed);
            off += n;
        }
        Ok(out)
    }
}
