//! Image memory suballocated from large device-local blocks: one `vkAllocateMemory` per block,
//! not per image. The title places thousands of textures anew a second during the intro, and an
//! allocation each was most of an image's creation (tex-r10).
use ash::vk;
use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

/// Size of one block; images larger than a quarter of it get memory of their own. 256 MiB.
/// The stress toggle for smaller blocks (devlost-3) is gone after the fresh-block rule ran clean.
pub fn block() -> u64 {
    256 << 20
}

/// Debounce before freeing excess empty blocks (when >= 2 empty or another ready block has >= half a block free).
const EMPTY_EXCESS_IDLE: Duration = Duration::from_secs(1);
/// Cooldown before freeing the last empty spare block of a memory type under heap pressure.
/// Option A anti-sawtooth: requires both `empty_since >= 5 s` and `last_alloc_at(ty) >= 5 s` so
/// active allocation churn cannot oscillate against `Maker`'s `< 128 MiB` speculative pre-alloc or
/// reintroduce synchronous fresh-block waits (`docs/learnings/device-loss.md`).
const EMPTY_SPARE_IDLE: Duration = Duration::from_secs(5);
/// Minimum interval between `over_line()` pressure probes when a last-spare candidate is aged.
const PRESSURE_CHECK_EVERY: Duration = Duration::from_secs(1);

struct Block {
    memory: vk::DeviceMemory,
    ty: u32,
    /// The timeline serial the GPU must have passed before the block's memory is handed out: the
    /// first submission after its allocation (`Got::Wait`).
    ready: u64,
    /// Free ranges: offset -> length.
    free: BTreeMap<u64, u64>,
    /// The same ranges' lengths, counted: the largest free range without a scan.
    sizes: BTreeMap<u64, u32>,
    /// When this block became completely empty (cleared on any allocation).
    empty_since: Option<Instant>,
}

impl Block {
    fn largest(&self) -> u64 {
        self.sizes.last_key_value().map_or(0, |(&l, _)| l)
    }

    fn is_empty(&self) -> bool {
        self.free.get(&0) == Some(&block())
    }
}

// Free range lengths counted per block (`Block::sizes`): every image's memory asked for the largest free
// range of every block (`Arena::alloc`'s "next block" check) by scanning all their free ranges, and the
// first fit scanned blocks that could not hold it: 13 us of an image's 44 us in the boat cutscenes'
// stream-in, ~800 ms per 45 s on the renderer (image-create m1). Now each block counts its free ranges by
// length (largest in O(log n)) and the first fit skips blocks whose largest range is too short. The
// placement is the same first fit by address (victory-gpu pool.rs `Ranges::take`). It was the A/B switch
// `VKB_ARENA_SIZES`, removed in the merge (rule 28; image-create ABBA: arena + bind 180-222 against
// 927-970 ms per 45 s of stream-in, learnings image-create.md).

/// Free ranges by offset and their lengths counted (`Block::sizes`), kept together.
fn size_add(sizes: &mut Option<&mut BTreeMap<u64, u32>>, len: u64) {
    if let Some(sizes) = sizes {
        *sizes.entry(len).or_insert(0) += 1;
    }
}

fn size_sub(sizes: &mut Option<&mut BTreeMap<u64, u32>>, len: u64) {
    let Some(sizes) = sizes else { return };
    if let Some(n) = sizes.get_mut(&len) {
        *n -= 1;
        if *n == 0 {
            sizes.remove(&len);
        }
    }
}

#[derive(Default)]
pub struct Arena {
    /// Slots are tombstoned (`None`) on free and reused by `push_block` so live `Piece.0` indices stay valid.
    blocks: Vec<Option<Block>>,
    /// Images made while batches submitted before them may still run: image -> the renderer serial
    /// when made (`made`, `VulkanBackend::hold_new`).
    fresh: HashMap<vk::Image, u64>,
    /// Title slot addresses held back by `hold_new`, with the serial the GPU must pass first.
    later: Vec<(u64, u64)>,
    /// The addresses in `later` (`hold_new` inserts, `release` removes): the read path asks whether
    /// one of them is read while the slot is null.
    held_new: std::collections::HashSet<u64>,
    /// The held addresses a slot read touched since the last present (`heldread`).
    held_read_now: std::collections::HashSet<u64>,
    /// The thread that makes blocks ahead ([`Maker`]), started at the first block asked for ahead.
    maker: Option<Maker>,
    /// Memory types of blocks asked of the maker and not taken yet.
    pending: Vec<u32>,
    /// Most recent allocation attempt per memory type (Option A anti-sawtooth against `Maker`).
    last_alloc_at: HashMap<u32, Instant>,
    /// Last time a pressure probe ran for a last-spare empty block (throttled to `PRESSURE_CHECK_EVERY`).
    last_pressure_check: Option<Instant>,
}

/// Blocks made ahead on thread `vkback-arena` (boat30-2, 2026-11-29): a 256 MiB vkAllocateMemory took
/// the renderer ~57 ms in GTT (the kernel clears the pages on the CPU; b2-b1: 514 ms in 9 slow frames of
/// the boat cutscenes' stream-in, "img:    of which a new arena block in GTT"), and the spare block was
/// made on the renderer inside the image creation that asked for it. Now the spare is asked of this
/// thread and taken (`adopt`) at a later `alloc`; a block taken counts as allocated then (its `ready` is
/// the next submission's serial, as an inline one's), so the fresh-block rule is unchanged. Mirror:
/// victory-gpu pool.rs grows its 64 MiB blocks inline in `Ranges::take`'s caller (no thread); vkd3d-proton
/// allocates heaps at the application's CreateHeap, which the title calls off its render thread. Making
/// them ahead off the renderer is the console-like order (the title's memory exists before a descriptor
/// names it).
struct Maker {
    ask: std::sync::mpsc::Sender<u32>,
    made: std::sync::mpsc::Receiver<(u32, Option<vk::DeviceMemory>)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Maker {
    fn start(dev: &ash::Device) -> Option<Maker> {
        let (ask, asked) = std::sync::mpsc::channel::<u32>();
        let (done, made) = std::sync::mpsc::channel();
        let dev = dev.clone();
        let thread = std::thread::Builder::new()
            .name("vkback-arena".into())
            .spawn(move || {
                for ty in asked {
                    let _tag = umem::memreport::tag("vkback arena block");
                    let m = unsafe { dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(block()).memory_type_index(ty), None) }.ok();
                    if done.send((ty, m)).is_err() {
                        if let Some(m) = m {
                            unsafe { dev.free_memory(m, None) };
                        }
                        return;
                    }
                }
            })
            .ok()?;
        Some(Maker { ask, made, thread: Some(thread) })
    }
}

impl Arena {
    /// `hold_new` holds slot `addr` null until the GPU passes `made`: in `later` and `held_new`.
    pub fn hold(&mut self, addr: u64, made: u64) {
        self.later.push((addr, made));
        self.held_new.insert(addr);
    }

    /// The held slots whose serial the GPU passed (taken out of `later` and `held_new`), as (address, serial).
    pub fn release(&mut self, done: u64) -> Vec<(u64, u64)> {
        let (ripe, wait): (Vec<_>, Vec<_>) = std::mem::take(&mut self.later).into_iter().partition(|&(_, s)| s <= done);
        // The same slot may be held again while an earlier hold is still pending: it stays held
        // until the last of its entries is released.
        let still: std::collections::HashSet<u64> = wait.iter().map(|&(a, _)| a).collect();
        for (addr, _) in &ripe {
            if !still.contains(addr) {
                self.held_new.remove(addr);
            }
        }
        self.later = wait;
        ripe
    }

    /// A draw read slot `addr`: counted, and true, while `hold_new` holds it null. The held set is
    /// empty outside the hold windows, so this is one empty check on the usual read.
    #[inline]
    pub fn held_read(&mut self, addr: u64) -> bool {
        if !self.held_new.contains(&addr) {
            return false;
        }
        crate::heldread::read();
        self.held_read_now.insert(addr);
        true
    }

    /// The present boundary: adds this present's distinct held slots to the total and clears the set.
    pub fn held_present(&mut self) {
        crate::heldread::end_present(self.held_read_now.len());
        self.held_read_now.clear();
    }

    /// Image `image` was made with the renderer at `serial`: batches up to it may still run.
    pub fn made(&mut self, image: vk::Image, serial: u64) {
        self.fresh.insert(image, serial);
    }

    /// Image `image` was made while batches up to its serial may still run (`made`).
    pub fn is_fresh(&self, image: vk::Image) -> bool {
        self.fresh.contains_key(&image)
    }

    /// Blocks held and bytes free in them (diagnostics).
    pub fn usage(&self) -> (usize, u64) {
        (self.blocks(), self.blocks.iter().flatten().map(|b| b.free.values().sum::<u64>()).sum())
    }

    /// The free bytes of the blocks whose memory type `keep` takes.
    pub fn free_where(&self, keep: impl Fn(u32) -> bool) -> u64 {
        self.blocks.iter().flatten().filter(|b| keep(b.ty)).map(|b| b.free.values().sum::<u64>()).sum()
    }

    /// Blocks with nothing in them, and the largest free range of any block (diagnostics: what
    /// freeing empty blocks would give back, and how fragmented the free bytes are).
    pub fn empty_and_largest(&self) -> (usize, u64) {
        let empty = self.blocks.iter().flatten().filter(|b| b.is_empty()).count();
        (empty, self.blocks.iter().flatten().flat_map(|b| b.free.values().copied()).max().unwrap_or(0))
    }

    /// Whether any live block is completely empty (fast path before querying the GPU timeline).
    pub fn has_empty(&self) -> bool {
        self.blocks.iter().flatten().any(Block::is_empty)
    }
}

/// Where an image's memory came from: (block, offset, length).
pub type Piece = (usize, u64, u64);

/// What `Arena::alloc` found.
pub enum Got {
    /// (memory, offset, piece).
    Piece(vk::DeviceMemory, u64, Piece),
    /// Too large for a block, or no block could be had: memory of its own.
    Own,
    /// Room only in a block the GPU may not see yet: once the timeline passed this serial.
    Wait(u64),
}

/// First fit in `free` for `size` bytes at `align`; the offset, taken out of `free` (and its length
/// out of `sizes`, the remainders' in).
pub fn take(free: &mut BTreeMap<u64, u64>, size: u64, align: u64) -> Option<u64> {
    take_counted(free, &mut None, size, align)
}

/// `take`, with the lengths counted in `sizes` (`Block::sizes`) when given.
pub fn take_counted(free: &mut BTreeMap<u64, u64>, sizes: &mut Option<&mut BTreeMap<u64, u32>>, size: u64, align: u64) -> Option<u64> {
    let align = align.max(1);
    let (start, len, at) = free.iter().find_map(|(&s, &l)| {
        let at = s.next_multiple_of(align);
        (at + size <= s + l).then_some((s, l, at))
    })?;
    free.remove(&start);
    size_sub(sizes, len);
    if at > start {
        free.insert(start, at - start);
        size_add(sizes, at - start);
    }
    if at + size < start + len {
        free.insert(at + size, start + len - at - size);
        size_add(sizes, start + len - at - size);
    }
    Some(at)
}

/// Gives `[off, off + size)` back to `free`, joined with its neighbours (`sizes` kept with it).
pub fn give(free: &mut BTreeMap<u64, u64>, off: u64, size: u64) {
    give_counted(free, &mut None, off, size)
}

/// `give`, with the lengths counted in `sizes` when given.
pub fn give_counted(free: &mut BTreeMap<u64, u64>, sizes: &mut Option<&mut BTreeMap<u64, u32>>, off: u64, size: u64) {
    let (mut s, mut l) = (off, size);
    if let Some((&ps, &pl)) = free.range(..s).next_back()
        && ps + pl == s
    {
        free.remove(&ps);
        size_sub(sizes, pl);
        (s, l) = (ps, pl + l);
    }
    if let Some(nl) = free.remove(&(off + size)) {
        size_sub(sizes, nl);
        l += nl;
    }
    free.insert(s, l);
    size_add(sizes, l);
}

impl Arena {
    /// Memory for `req` (memory type `ty`), from a block the GPU may already see (`Block::ready`
    /// passed by `done`, the timeline value reached). `next`: the serial the next submission will
    /// signal, the readiness of a block allocated now.
    ///
    /// Why: a fresh vkAllocateMemory is mapped in the GPU's page tables by an asynchronous kernel
    /// job, and only command buffers submitted after it are ordered behind it. Work submitted
    /// before reads the descriptor buffer in place (direct descriptors) and can reach an image made
    /// in the new block at once: devlost3/bt1 faulted on the first page of an image bound 19 ms
    /// earlier in a 256 MiB block allocated 29 ms earlier, and every device loss of 2026-11-27 fell
    /// in a phase of new blocks (devlost-3.md). A spare block per memory type is made ahead, so
    /// the renderer rarely waits. vkd3d-proton has no counterpart: D3D12 makes the application
    /// keep a descriptor's resource alive and resident for the work that reads it, and there the
    /// heap memory exists before any descriptor names it.
    pub fn alloc(&mut self, dev: &ash::Device, ty: u32, req: vk::MemoryRequirements, done: u64, next: u64) -> Got {
        if req.size > block() / 4 {
            return Got::Own;
        }
        self.last_alloc_at.insert(ty, Instant::now());
        let mut got = None;
        // (A block whose largest free range is shorter than the image is passed: the first fit would
        // scan all its ranges for nothing.)
        for (i, b) in self.blocks.iter_mut().enumerate().filter_map(|(i, b)| b.as_mut().map(|b| (i, b))).filter(|(_, b)| b.ty == ty && b.ready <= done) {
            if b.largest() < req.size {
                continue;
            }
            if let Some(off) = take_counted(&mut b.free, &mut Some(&mut b.sizes), req.size, req.alignment) {
                b.empty_since = None;
                got = Some((b.memory, off, (i, off, req.size)));
                break;
            }
        }
        let spare = self.blocks.iter().flatten().filter(|b| b.ty == ty && b.ready > done).map(|b| b.ready).min();
        let Some((m, off, piece)) = got else {
            if let Some(r) = spare {
                return Got::Wait(r);
            }
            // The block asked ahead is not made yet: wait for it rather than make a second one here.
            if self.pending.contains(&ty) && self.adopt(next, Some(ty)) {
                return Got::Wait(next);
            }
            return if self.new_block(dev, ty, next) { Got::Wait(next) } else { Got::Own };
        };
        // The next block, asked of the maker while this one still has room.
        let room: u64 = self.blocks.iter().flatten().filter(|b| b.ty == ty && b.ready <= done).map(Block::largest).max().unwrap_or(0);
        if spare.is_none() && room < block() / 2 && !self.pending.contains(&ty) {
            if self.maker.is_none() {
                self.maker = Maker::start(dev);
            }
            match &self.maker {
                Some(mk) if mk.ask.send(ty).is_ok() => self.pending.push(ty),
                // No thread (spawn failed): made here, as before the maker.
                _ => {
                    self.new_block(dev, ty, next);
                }
            }
        }
        Got::Piece(m, off, piece)
    }

    /// Takes the blocks the maker made (each `ready` at `next`, the next submission: allocated before it).
    /// With `wait_for`: blocks until that memory type's block came. Whether a block of `wait_for` was taken.
    fn adopt(&mut self, next: u64, wait_for: Option<u32>) -> bool {
        let Some(mk) = &self.maker else { return false };
        let mut got = Vec::new();
        while let Ok(x) = mk.made.try_recv() {
            got.push(x);
        }
        if let Some(ty) = wait_for {
            while !got.iter().any(|g| g.0 == ty) {
                match mk.made.recv() {
                    Ok(x) => got.push(x),
                    Err(_) => break,
                }
            }
        }
        let mut found = false;
        for (ty, m) in got {
            self.pending.retain(|&t| t != ty);
            if let Some(memory) = m {
                found |= Some(ty) == wait_for;
                self.push_block(memory, ty, next);
            }
        }
        found
    }

    /// Takes what the maker finished, without waiting (`VulkanBackend::arena_memory`, before a fit).
    pub fn take_made(&mut self, next: u64) {
        if !self.pending.is_empty() {
            self.adopt(next, None);
        }
    }

    fn push_block(&mut self, memory: vk::DeviceMemory, ty: u32, ready: u64) -> usize {
        self.push_block_at(memory, ty, ready, Instant::now())
    }

    fn push_block_at(&mut self, memory: vk::DeviceMemory, ty: u32, ready: u64, now: Instant) -> usize {
        let b = Block { memory, ty, ready, free: BTreeMap::from([(0, block())]), sizes: BTreeMap::from([(block(), 1)]), empty_since: Some(now) };
        if let Some(slot) = self.blocks.iter().position(Option::is_none) {
            self.blocks[slot] = Some(b);
            slot
        } else {
            let slot = self.blocks.len();
            self.blocks.push(Some(b));
            slot
        }
    }

    fn new_block(&mut self, dev: &ash::Device, ty: u32, ready: u64) -> bool {
        let _tag = umem::memreport::tag("vkback arena block");
        let Ok(memory) = (unsafe { dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(block()).memory_type_index(ty), None) }) else {
            return false;
        };
        self.push_block(memory, ty, ready);
        true
    }

    pub fn free(&mut self, p: Piece) {
        if let Some(Some(b)) = self.blocks.get_mut(p.0) {
            give_counted(&mut b.free, &mut Some(&mut b.sizes), p.1, p.2);
            if b.is_empty() {
                b.empty_since.get_or_insert_with(Instant::now);
            }
        }
    }

    /// Partition ready empty blocks into Rule-1 excess blocks (freeable without pressure) and
    /// Rule-2 aged last-spare candidates `(ty, idx)` that only free under heap pressure.
    fn empty_candidates(&self, done: u64, now: Instant) -> (Vec<usize>, Vec<(u32, usize)>) {
        let mut by_ty: BTreeMap<u32, (u64, Vec<(usize, Duration)>)> = BTreeMap::new();
        for (i, b) in self.blocks.iter().enumerate().filter_map(|(i, b)| b.as_ref().map(|b| (i, b))) {
            if b.ready > done {
                continue;
            }
            let e = by_ty.entry(b.ty).or_insert((0, Vec::new()));
            if b.is_empty() {
                e.1.push((i, now.saturating_duration_since(b.empty_since.unwrap_or(now))));
            } else {
                e.0 = e.0.max(b.largest());
            }
        }
        let (mut excess, mut spares) = (Vec::new(), Vec::new());
        for (ty, (other_largest, mut empties)) in by_ty {
            if empties.is_empty() {
                continue;
            }
            // Free oldest empty blocks first, keeping the youngest if one warm spare stays.
            empties.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut remaining = empties.len();
            let mut last = None;
            for (idx, age) in empties {
                if (other_largest >= block() / 2 || remaining > 1) && age >= EMPTY_EXCESS_IDLE {
                    excess.push(idx);
                    remaining -= 1;
                } else {
                    last = Some((idx, age));
                }
            }
            if remaining == 1
                && let Some((idx, age)) = last
                && age >= EMPTY_SPARE_IDLE
                && self.last_alloc_at.get(&ty).is_none_or(|&t| now.saturating_duration_since(t) >= EMPTY_SPARE_IDLE)
            {
                spares.push((ty, idx));
            }
        }
        (excess, spares)
    }

    /// Whether a throttled pressure probe (`over_line()`) is due for an aged last-spare block.
    pub fn needs_pressure_check(&self, done: u64, now: Instant) -> bool {
        if self.last_pressure_check.is_some_and(|at| now.saturating_duration_since(at) < PRESSURE_CHECK_EVERY) {
            return false;
        }
        !self.empty_candidates(done, now).1.is_empty()
    }

    /// Pure selection of empty block indices to free (Rule 1 without pressure; Rule 2 throttled).
    fn select_empty_to_free(&mut self, done: u64, now: Instant, mut pressure: impl FnMut(u32) -> bool) -> Vec<usize> {
        let (mut to_free, spares) = self.empty_candidates(done, now);
        if !spares.is_empty() && self.last_pressure_check.is_none_or(|at| now.saturating_duration_since(at) >= PRESSURE_CHECK_EVERY) {
            self.last_pressure_check = Some(now);
            for (ty, idx) in spares {
                if pressure(ty) {
                    to_free.push(idx);
                }
            }
        }
        to_free
    }

    /// Frees eligible empty ready blocks back to Vulkan, tombstoning their slots for reuse.
    pub fn trim_empty(&mut self, dev: &ash::Device, done: u64, now: Instant, pressure: impl FnMut(u32) -> bool) -> usize {
        let indices = self.select_empty_to_free(done, now, pressure);
        for &i in &indices {
            if let Some(b) = self.blocks[i].take() {
                // SAFETY: `select_empty_to_free` only yields blocks with `b.ready <= done` and
                // `b.is_empty()`. `Arena::free` is only called from `VulkanBackend::retire` after
                // the GPU timeline passed every image in the block and `vkDestroyImage` completed,
                // so no image or GPU submission still references `b.memory`.
                unsafe { dev.free_memory(b.memory, None) };
            }
        }
        indices.len()
    }

    /// Frees the blocks (every image in them must be gone).
    pub fn destroy(&mut self, dev: &ash::Device) {
        if let Some(mut mk) = self.maker.take() {
            drop(mk.ask);
            if let Some(t) = mk.thread.take() {
                let _ = t.join();
            }
            while let Ok((_, m)) = mk.made.try_recv() {
                if let Some(m) = m {
                    unsafe { dev.free_memory(m, None) };
                }
            }
        }
        self.pending.clear();
        for b in self.blocks.drain(..).flatten() {
            unsafe { dev.free_memory(b.memory, None) };
        }
    }

    pub fn blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.is_some()).count()
    }
}

/// A ring of offsets in one persistent buffer (the fills' linear staging): pieces are handed out
/// in order and come back in order, when the timeline passes the serial they were tagged with.
pub struct Ring {
    pub size: u64,
    head: u64,
    /// Pieces in use, oldest first: (start, end, serial).
    live: std::collections::VecDeque<(u64, u64, u64)>,
}

impl Ring {
    pub fn new(size: u64) -> Ring {
        Ring { size, head: 0, live: Default::default() }
    }

    /// `len` bytes (aligned to 256) for work done by serial `tag`; `None` when the ring is full.
    pub fn alloc(&mut self, len: u64, tag: u64) -> Option<u64> {
        let len = len.max(1).next_multiple_of(256);
        if len > self.size {
            return None;
        }
        let tail = self.live.front().map(|p| p.0);
        let start = match tail {
            None => {
                self.head = 0;
                0
            }
            // Not wrapped (head past the tail: pieces are never empty): room after head, else
            // from 0 up to the tail. head == tail with pieces in use is a full, wrapped ring.
            Some(t) if self.head > t => {
                if self.head + len <= self.size {
                    self.head
                } else if len <= t {
                    0
                } else {
                    return None;
                }
            }
            // Wrapped: room between head and the tail.
            Some(t) => {
                if self.head + len <= t {
                    self.head
                } else {
                    return None;
                }
            }
        };
        self.head = start + len;
        self.live.push_back((start, start + len, tag));
        Some(start)
    }

    /// The serial the oldest piece in use waits for.
    pub fn oldest(&self) -> Option<u64> {
        self.live.front().map(|p| p.2)
    }

    /// The timeline passed `done`.
    pub fn retire(&mut self, done: u64) {
        while self.live.front().is_some_and(|p| p.2 <= done) {
            self.live.pop_front();
        }
    }
}

impl crate::VulkanBackend {
    /// Waits until the timeline passed serial `s`, submitting it first if it is not yet (an empty
    /// setup job); counted under `why` (rule 5). False when the GPU did not get there (lost, 5 s).
    fn wait_fresh(&mut self, s: u64, why: &'static str) -> bool {
        let t0 = crate::tick::Tick::now();
        self.note(why, || format!("serial {s}"));
        if s > self.serial {
            let _ = self.record_setup(|_, _| {});
            self.flush_setup();
        }
        let (sems, vals) = ([self.timeline], [s]);
        let ok = unsafe { self.d.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 5_000_000_000) }.is_ok();
        self.pf("wait: fresh memory (a submission after its allocation done)", t0);
        if ok && !self.lost {
            self.retire();
        }
        ok && !self.lost
    }

    /// Device-local memory of its own for an image a slot may show (images too large for a block, depth
    /// twins), handed out as `Arena::alloc` hands out a fresh block: once the GPU passed a submission made
    /// after the allocation, so no batch submitted before it can reach the memory through a slot written
    /// in place meanwhile while the page tables are not written yet (devlost-3, H1: h1 faulted from a
    /// batch submitted before the image existed).
    pub(crate) fn own_memory(&mut self, req: vk::MemoryRequirements, image: vk::Image) -> Result<vk::DeviceMemory, String> {
        let t0 = crate::tick::Tick::now();
        let mem = {
            let _tag = umem::memreport::tag_default("vkback image own memory");
            self.d.alloc(req, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)?
        };
        self.pf("img:    of which memory of its own (vkAllocateMemory)", t0);
        if self.live {
            self.arena.made(image, self.serial);
            let s = self.serial + 1;
            self.wait_fresh(s, "image memory of its own waited for (GPU past a submission made after its allocation)");
        }
        Ok(mem)
    }

    /// Port of victory-gpu's `show_new_later` (descriptor/host.rs:333-348, the slot write at 3237; pool.rs
    /// `begun_before`, commit 4cd2d133): a slot that would come to show an image made while batches
    /// submitted before it may still run does not show it yet, and is written again from title memory
    /// (`retry_slots`) once the GPU passed them. Those batches read the descriptor buffer in place by
    /// index (direct descriptors): devlost3/h1 and h3 faulted from a batch submitted before the image
    /// and its memory existed (device-loss.md). Covers every way an image is made (arena, memory of its
    /// own, linear in place over umem memory, twins), which the fresh-block rule alone does not.
    ///
    /// Meanwhile the slot (`index`) is null: vkback's neutral descriptor, as victory-gpu's
    /// `neutral_for` where it does not keep the old view. Deviation: victory-gpu keeps the old view
    /// when it is of the same kind (`kin`), with its `keep` on the old resource still in place. Here
    /// `write_slot` has already let go of what the slot showed (`slot_reset`: `show_image(None)`, the
    /// twin, the unaligned copy) before the image is known, so the old bytes would name an image that
    /// may be freed and its arena memory reused by another texture: colour noise and wrong textures
    /// (regress, 2026-11-27: the first port kept the old bytes, textures-garbled.md). And the words are
    /// uncached (`uncache`), as every other path that does not write what the words name: the slot
    /// cache took them for written before `write_view`, so the retry was a cache hit and the slot never
    /// came to show the new image. True: held back, counted (rule 5).
    pub(crate) fn hold_new(&mut self, addr: u64, index: u32, image: Option<vk::Image>) -> bool {
        let Some(&made) = image.and_then(|i| self.arena.fresh.get(&i)) else { return false };
        let done = unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        if done >= made {
            return false;
        }
        self.note("slot of an image made while batches sent before it ran: null until they ran (victory-gpu show_new_later)", || format!("{addr:#x}"));
        if crate::tlcap::on() {
            crate::tlcap::nulled(addr, Some("show_new_later (image made while batches sent before it ran)"), self.frame_no);
        }
        self.write_null_slot(index);
        self.uncache.push(addr);
        self.arena.hold(addr, made);
        true
    }

    /// The slots to write again at this Execute: `retry_slots`, those `hold_new` held whose
    /// batches have run (`hold_new` uncached them, so the slot cache reads their words again), and
    /// those left null for a cause that can pass whose next try is due (`slotwrite::Exit::Retry`:
    /// uncached here; the caller empties `uncache` before it reads them).
    pub(crate) fn take_retry_slots(&mut self) -> Vec<u64> {
        if !self.refused_slots.is_empty() {
            let _ = self.texture_room();
        }
        if !self.slot_retry.is_empty() {
            let due = self.slot_retry.due(self.frame_no);
            self.uncache.extend_from_slice(&due);
            self.retry_slots.extend(due);
        }
        let done = unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        let ripe = self.arena.release(done);
        self.retry_slots.extend(ripe.into_iter().map(|(addr, _)| addr));
        self.arena.fresh.retain(|_, s| *s > done);
        let retry = std::mem::take(&mut self.retry_slots);
        self.count_remade(crate::remade::Why::Retry, retry.len());
        retry
    }

    /// The present boundary for `heldread`'s distinct count (called from `Live::present`).
    pub(crate) fn held_read_present(&mut self) {
        self.arena.held_present();
    }

    /// Image memory from the arena (`arena::Arena::alloc`), waiting for a fresh block when only
    /// such a block has room: its serial is submitted first if it is not yet (an empty setup job).
    /// `None`: memory of its own.
    pub(crate) fn arena_memory(&mut self, image: vk::Image, ty: u32, req: vk::MemoryRequirements) -> Option<(vk::DeviceMemory, u64, Piece)> {
        loop {
            let done = unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
            // Split for the frame flight recorder (boat30-2): a block made here is a 256 MiB vkAllocateMemory
            // (GTT blocks are cleared by the CPU in the kernel) or the wait for the maker's, the rest is the
            // first fit (and asking the maker ahead).
            self.arena.take_made(self.serial + 1);
            let (t0, n0) = (crate::tick::Tick::now(), self.arena.blocks());
            let got = self.arena.alloc(&self.d.dev, ty, req, done, self.serial + 1);
            if self.arena.blocks() > n0 {
                self.pf(if self.device_local(ty) { "img:    of which a new arena block in VRAM (vkAllocateMemory)" } else { "img:    of which a new arena block in GTT (vkAllocateMemory)" }, t0);
            } else {
                self.pf("img:    of which the arena's first fit", t0);
            }
            match got {
                Got::Piece(m, off, piece) => {
                    self.arena.made(image, self.serial);
                    return Some((m, off, piece));
                }
                Got::Own => return None,
                Got::Wait(s) => {
                    if !self.wait_fresh(s, "image memory waited for a fresh arena block (GPU past a submission made after its allocation)") {
                        // Safe fallback: memory of its own, which waits the same way (`own_memory`).
                        return None;
                    }
                }
            }
        }
    }

    /// Returns idle empty arena blocks to Vulkan (`Arena::trim_empty`), skipping both timeline and
    /// `over_line()` queries when no eligible block exists.
    pub(crate) fn trim_empty_arena_blocks(&mut self) {
        if !self.arena.has_empty() {
            return;
        }
        let done = unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        let now = Instant::now();
        let over = if self.arena.needs_pressure_check(done, now) { self.over_line() } else { None };
        let mut vram_mask = 0u32;
        for i in 0..self.d.mem.memory_type_count.min(32) {
            if self.device_local(i) {
                vram_mask |= 1 << i;
            }
        }
        self.arena.trim_empty(&self.d.dev, done, now, |ty| {
            over.is_some_and(|s| if ty < 32 && (vram_mask >> ty) & 1 != 0 { s.vram_over >= 0 } else { s.gtt_over >= 0 })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_fit_with_alignment_and_joining() {
        let mut f = BTreeMap::new();
        let mut z = BTreeMap::from([(1000, 1)]);
        f.insert(0, 1000);
        assert_eq!(take_counted(&mut f, &mut Some(&mut z), 100, 1), Some(0));
        assert_eq!(take_counted(&mut f, &mut Some(&mut z), 100, 256), Some(256));
        assert_eq!(f, BTreeMap::from([(100, 156), (356, 644)]));
        assert_eq!(z, BTreeMap::from([(156, 1), (644, 1)]));
        give_counted(&mut f, &mut Some(&mut z), 256, 100);
        give_counted(&mut f, &mut Some(&mut z), 0, 100);
        assert_eq!(f, BTreeMap::from([(0, 1000)]));
        assert_eq!(z, BTreeMap::from([(1000, 1)]));
        assert_eq!(take_counted(&mut f, &mut Some(&mut z), 2000, 1), None);
    }

    /// The counted lengths stay the free ranges' lengths through a pseudo-random run of takes and gives.
    #[test]
    fn the_counted_lengths_follow_the_free_ranges() {
        let mut f = BTreeMap::from([(0u64, 1u64 << 20)]);
        let mut z = BTreeMap::from([(1u64 << 20, 1u32)]);
        let (mut held, mut x) = (vec![], 12345u64);
        for _ in 0..4000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if x >> 63 == 0 || held.is_empty() {
                let size = 256 + (x >> 40) % 8192;
                if let Some(at) = take_counted(&mut f, &mut Some(&mut z), size, 1 << ((x >> 20) % 9)) {
                    held.push((at, size));
                }
            } else {
                let (at, size) = held.swap_remove(((x >> 32) as usize) % held.len());
                give_counted(&mut f, &mut Some(&mut z), at, size);
            }
            let mut want = BTreeMap::new();
            for &l in f.values() {
                *want.entry(l).or_insert(0u32) += 1;
            }
            assert_eq!(z, want);
        }
    }

    #[test]
    fn the_ring_wraps_and_waits_for_the_timeline() {
        let mut r = Ring::new(1024);
        assert_eq!(r.alloc(512, 1), Some(0));
        assert_eq!(r.alloc(256, 1), Some(512));
        assert_eq!(r.alloc(512, 2), None);
        r.retire(1);
        assert_eq!(r.alloc(512, 2), Some(0));
        assert_eq!(r.alloc(256, 2), Some(512));
        assert_eq!(r.alloc(256, 3), Some(768));
        assert_eq!(r.alloc(256, 3), None);
        r.retire(3);
        assert_eq!(r.alloc(1024, 4), Some(0));
    }

    #[test]
    fn a_wrapped_ring_with_head_at_the_tail_is_full() {
        let mut r = Ring::new(1024);
        assert_eq!(r.alloc(512, 1), Some(0));
        assert_eq!(r.alloc(512, 2), Some(512));
        r.retire(1);
        assert_eq!(r.alloc(512, 3), Some(0));
        // head == tail == 512, both halves in use.
        assert_eq!(r.alloc(256, 4), None);
        r.retire(2);
        assert_eq!(r.alloc(256, 4), Some(512));
    }

    /// `hold` marks a slot held, `release` takes it out once the timeline passed it, and a read of a
    /// held slot counts (docs/TASKS.md, "Newly made images show empty for a frame").
    #[test]
    fn a_held_slot_counts_reads_until_its_serial_passed() {
        let before = crate::heldread::reads();
        let mut a = Arena::default();
        a.hold(0x1000, 7);
        assert!(a.held_read(0x1000));
        assert!(!a.held_read(0x2000));
        assert_eq!(crate::heldread::reads(), before + 1);
        // Not ripe: still held, and a read still counts.
        assert!(a.release(6).is_empty());
        assert!(a.held_read(0x1000));
        assert_eq!(crate::heldread::reads(), before + 2);
        // Ripe: released, so a read no longer counts as held.
        assert_eq!(a.release(7), vec![(0x1000, 7)]);
        assert!(!a.held_read(0x1000));
        assert_eq!(crate::heldread::reads(), before + 2);
        // The present boundary totals the distinct slots read during it, once.
        let d0 = crate::heldread::distinct();
        a.held_present();
        assert_eq!(crate::heldread::distinct(), d0 + 1);
        a.held_present();
        assert_eq!(crate::heldread::distinct(), d0 + 1, "an empty present adds nothing");
        // A slot held again while its first hold is pending stays held until the last entry goes.
        a.hold(0x2000, 5);
        a.hold(0x2000, 7);
        assert_eq!(a.release(6), vec![(0x2000, 5)]);
        assert!(a.held_read(0x2000), "still held by the later entry");
        assert_eq!(a.release(7), vec![(0x2000, 7)]);
        assert!(!a.held_read(0x2000));
    }

    fn alloc_in(a: &mut Arena, idx: usize, size: u64, now: Instant) -> Piece {
        let b = a.blocks[idx].as_mut().unwrap();
        let off = take_counted(&mut b.free, &mut Some(&mut b.sizes), size, 256).unwrap();
        b.empty_since = None;
        a.last_alloc_at.insert(b.ty, now);
        (idx, off, size)
    }

    fn drop_selected(a: &mut Arena, done: u64, now: Instant, pressure: impl FnMut(u32) -> bool) -> Vec<usize> {
        let ids = a.select_empty_to_free(done, now, pressure);
        for &i in &ids { a.blocks[i] = None; }
        ids
    }

    #[test]
    fn tombstone_slot_keeps_other_block_indices_valid_and_reuses_slot() {
        let (t0, mut a) = (Instant::now(), Arena::default());
        let (s0, s1) = (a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0), a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0));
        let p1 = alloc_in(&mut a, s1, 64 << 20, t0); // 192 MiB >= 128 MiB free
        assert_eq!(drop_selected(&mut a, 1, t0 + EMPTY_EXCESS_IDLE, |_| false), vec![s0]);
        assert_eq!((a.blocks(), a.usage().0), (1, 1));
        a.free(p1);
        assert_eq!(a.empty_and_largest(), (1, block()));
        assert_eq!(a.push_block_at(vk::DeviceMemory::null(), 0, 2, t0 + EMPTY_EXCESS_IDLE), 0);
        assert_eq!(a.blocks(), 2);
    }

    #[test]
    fn fresh_empty_block_is_never_freed_before_ready() {
        let (t0, mut a) = (Instant::now(), Arena::default());
        a.push_block_at(vk::DeviceMemory::null(), 0, 10, t0);
        a.push_block_at(vk::DeviceMemory::null(), 0, 10, t0);
        assert!(drop_selected(&mut a, 9, t0 + Duration::from_secs(30), |_| true).is_empty());
        assert_eq!(a.blocks(), 2);
    }

    #[test]
    fn excess_empty_blocks_keep_one_spare_when_others_lack_half_block() {
        let (t0, mut a) = (Instant::now(), Arena::default());
        let busy = a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0);
        let p = alloc_in(&mut a, busy, 192 << 20, t0); // 64 MiB < 128 MiB free
        for _ in 0..3 { a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0); }
        assert_eq!(drop_selected(&mut a, 1, t0 + EMPTY_EXCESS_IDLE, |_| false).len(), 2);
        assert_eq!(a.empty_and_largest().0, 1);
        a.free(p);
        alloc_in(&mut a, busy, 64 << 20, t0 + EMPTY_EXCESS_IDLE); // 192 MiB >= 128 MiB free
        assert_eq!(drop_selected(&mut a, 1, t0 + EMPTY_EXCESS_IDLE * 2, |_| false).len(), 1);
        assert_eq!(a.empty_and_largest().0, 0);
    }

    #[test]
    fn last_empty_spare_freed_only_after_idle_under_pressure() {
        let (t0, mut a) = (Instant::now(), Arena::default());
        let busy = a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0);
        alloc_in(&mut a, busy, 200 << 20, t0);
        let spare = a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0);
        assert!(drop_selected(&mut a, 1, t0 + Duration::from_secs(4), |_| true).is_empty());
        assert!(drop_selected(&mut a, 1, t0 + Duration::from_secs(10), |_| false).is_empty());
        assert_eq!(drop_selected(&mut a, 1, t0 + Duration::from_secs(11), |_| true), vec![spare]);
        assert_eq!(a.blocks(), 1);
    }

    #[test]
    fn per_type_isolation() {
        let (t0, mut a) = (Instant::now(), Arena::default());
        let v_busy = a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0);
        alloc_in(&mut a, v_busy, 200 << 20, t0);
        a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0);
        let (g0, g1) = (a.push_block_at(vk::DeviceMemory::null(), 1, 1, t0), a.push_block_at(vk::DeviceMemory::null(), 1, 1, t0));
        assert_eq!(drop_selected(&mut a, 1, t0 + EMPTY_SPARE_IDLE, |ty| ty == 1), vec![g0, g1]);
        assert_eq!((a.blocks(), a.empty_and_largest().0), (2, 1));
    }

    #[test]
    fn no_maker_sawtooth_during_active_alloc_churn() {
        let (t0, mut a) = (Instant::now(), Arena::default());
        let busy = a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0);
        alloc_in(&mut a, busy, 160 << 20, t0);
        let spare = a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0);
        alloc_in(&mut a, busy, 4 << 20, t0 + Duration::from_secs(4));
        assert!(drop_selected(&mut a, 1, t0 + Duration::from_secs(6), |_| true).is_empty());
        assert_eq!(drop_selected(&mut a, 1, t0 + Duration::from_secs(9), |_| true), vec![spare]);
    }

    #[test]
    fn pressure_probe_skipped_until_candidate_is_aged_and_throttled() {
        let (t0, mut a, mut probes) = (Instant::now(), Arena::default(), 0usize);
        let busy = a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0);
        alloc_in(&mut a, busy, 200 << 20, t0);
        a.push_block_at(vk::DeviceMemory::null(), 0, 1, t0);
        for s in [1, 2, 4] {
            let now = t0 + Duration::from_secs(s);
            assert!(!a.needs_pressure_check(1, now));
            assert!(drop_selected(&mut a, 1, now, |_| { probes += 1; false }).is_empty());
        }
        assert_eq!(probes, 0);
        let t5 = t0 + EMPTY_SPARE_IDLE;
        assert!(a.needs_pressure_check(1, t5) && drop_selected(&mut a, 1, t5, |_| { probes += 1; false }).is_empty());
        assert_eq!(probes, 1);
        for ms in [100, 500, 999] {
            let now = t5 + Duration::from_millis(ms);
            assert!(!a.needs_pressure_check(1, now) && drop_selected(&mut a, 1, now, |_| { probes += 1; false }).is_empty());
        }
        assert_eq!(probes, 1);
        let t6 = t5 + PRESSURE_CHECK_EVERY;
        assert!(a.needs_pressure_check(1, t6) && drop_selected(&mut a, 1, t6, |_| { probes += 1; false }).is_empty());
        assert_eq!(probes, 2);
    }
}
