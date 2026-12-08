//! Command tapes: an Execute's command buffers recorded into Vulkan on worker threads
//! (`VKB_REC_THREADS`, rec-par; design in the learnings `perf-spikes.md` hand-off 10 and 11).
//!
//! The serial recording (`Live::run_list` and everything it calls) stays the one source of truth:
//! it decides every command, in order, as before. What changes is where the vkCmd* calls land.
//! A list's command buffer may be *virtual* (`new_cb` while taping): a handle that names a tape
//! here, not a Vulkan object. Every vkCmd* the backend records goes through [`Tape`]'s methods,
//! which call Vulkan straight away for a real command buffer and append the command, with its
//! arguments copied, to the tape for a virtual one. At the Execute's submit ([`Tape::take`]) the
//! tapes go to the worker threads, each with its own command pool, which allocate a real command
//! buffer per tape, replay the commands in order and end it. The submission thread waits for them
//! and puts the real handles in place of the virtual ones before vkQueueSubmit ([`resolve`]); so
//! the renderer never waits for the replay, and a list's driver work (RADV's command emission,
//! ~15 % of `run_list` in perf-9's p1 profile) leaves the renderer thread.
//!
//! Same commands, same command buffers, same submission order: only the thread that calls the
//! driver and the pool the buffer comes from differ. That keeps every sync, barrier and descriptor
//! decision as it is (they are made while the tape is written).
//!
//! Reference (rule 9): vkd3d-proton records each D3D12 list on its caller's thread into the
//! allocator's own VkCommandPool (libs/vkd3d/command.c:3139 `d3d12_command_allocator_init`, pool at
//! 3191); victory-gpu records each title list on the title's thread (host.rs:280 `HostList`). vkback
//! replays the title's calls at Execute, so its lists are recorded here instead: in order on the
//! renderer (decisions), then into Vulkan on a pool of threads (emission). Objects a tape names stay
//! alive until the timeline passes the serial of its submission, which comes after its replay (the
//! same rule that holds command buffers waiting on the submission thread: `bump_serial`,
//! `retire`), so a replay never sees a destroyed handle.
use crate::fx::HashMap;
use ash::vk;
use ash::vk::Handle;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use umem::switches::{Kind, Switch};

/// `VKB_REC_THREADS` (rec-par, tune/ab): threads that record lists into Vulkan; 1 = the old path,
/// every command straight into Vulkan on the renderer (no tapes). Read at every list start
/// ([`Tape::new_cb`]), so changing it mid-run is safe: a command buffer is virtual or real from its
/// start to its end, and an Execute may mix both. Removal: once an ABBA shows a gain, the value 1
/// stays as the fallback for debugging (per-op mode needs real command buffers anyway).
pub static REC_THREADS: Switch = Switch::new("VKB_REC_THREADS", Kind::Num, 3);
const MAX_THREADS: usize = 8;

/// Virtual command buffers: this tag in the top 16 bits (no user-space pointer has it), the tape id
/// below. A virtual handle that reached Vulkan would fault at once rather than record silently.
const TAG: u64 = 0xF1A7_0000_0000_0000;
const TAG_MASK: u64 = 0xFFFF_0000_0000_0000;

pub fn is_virtual(cb: vk::CommandBuffer) -> bool {
    cb.as_raw() & TAG_MASK == TAG
}

fn virt(id: u64) -> vk::CommandBuffer {
    vk::CommandBuffer::from_raw(TAG | id)
}

/// The command buffers of `cbs` that are Vulkan objects (for freeing into the renderer's pool).
pub fn real(cbs: &[vk::CommandBuffer]) -> Vec<vk::CommandBuffer> {
    cbs.iter().copied().filter(|c| !is_virtual(*c)).collect()
}

/// The device functions a replay calls (shared with the workers).
#[derive(Clone)]
pub struct Fns {
    pub dev: ash::Device,
    pub m5: Option<ash::khr::maintenance5::Device>,
    pub mesh: ash::ext::mesh_shader::Device,
    pub dbx: ash::ext::descriptor_buffer::Device,
}

/// A begin_rendering's info with its attachments owned.
#[derive(Clone)]
pub struct Rendering {
    pub flags: vk::RenderingFlags,
    pub area: vk::Rect2D,
    pub layers: u32,
    pub view_mask: u32,
    pub colors: Vec<vk::RenderingAttachmentInfo<'static>>,
    pub depth: Option<vk::RenderingAttachmentInfo<'static>>,
    pub stencil: Option<vk::RenderingAttachmentInfo<'static>>,
}

/// One recorded command, its arguments owned. Push constants and buffer updates keep their bytes
/// in the tape's byte store (`at`, `len`), so the common draw needs no allocation of its own.
#[derive(Clone)]
pub enum Op {
    Barrier(vk::PipelineStageFlags, vk::PipelineStageFlags, vk::DependencyFlags, Vec<vk::MemoryBarrier<'static>>, Vec<vk::BufferMemoryBarrier<'static>>, Vec<vk::ImageMemoryBarrier<'static>>),
    MemBarrier2(vk::DependencyFlags, vk::MemoryBarrier2<'static>),
    Barrier2(vk::DependencyFlags, Vec<vk::MemoryBarrier2<'static>>, Vec<vk::BufferMemoryBarrier2<'static>>, Vec<vk::ImageMemoryBarrier2<'static>>),
    CopyBuffer(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>),
    CopyBufferToImage(vk::Buffer, vk::Image, vk::ImageLayout, Vec<vk::BufferImageCopy>),
    CopyImageToBuffer(vk::Image, vk::ImageLayout, vk::Buffer, Vec<vk::BufferImageCopy>),
    CopyImage(vk::Image, vk::ImageLayout, vk::Image, vk::ImageLayout, Vec<vk::ImageCopy>),
    ResolveImage(vk::Image, vk::ImageLayout, vk::Image, vk::ImageLayout, Vec<vk::ImageResolve>),
    ClearColor(vk::Image, vk::ImageLayout, vk::ClearColorValue, Vec<vk::ImageSubresourceRange>),
    ClearDepth(vk::Image, vk::ImageLayout, vk::ClearDepthStencilValue, Vec<vk::ImageSubresourceRange>),
    ClearAttachments(Vec<vk::ClearAttachment>, Vec<vk::ClearRect>),
    BeginRendering(Box<Rendering>),
    EndRendering,
    Push { layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, at: u32, len: u32 },
    UpdateBuffer { buf: vk::Buffer, offset: u64, at: u32, len: u32 },
    BindPipeline(vk::PipelineBindPoint, vk::Pipeline),
    /// vkback's two descriptor buffers, their offsets for sets 0 and 1 and the embedded samplers of set 2 (`bind_descriptors`).
    /// The buffers too where given: the command buffer's first bind (`desccheck::Bound::bound`).
    BindDescriptors(vk::PipelineBindPoint, vk::PipelineLayout, Option<[vk::DeviceAddress; 2]>),
    BindVertexBuffer { first: u32, buf: vk::Buffer, offset: u64, size: Option<u64>, stride: Option<u64> },
    BindVertexBuffers { first: u32, bufs: Vec<vk::Buffer>, offsets: Vec<u64>, sizes: Option<Vec<u64>>, strides: Option<Vec<u64>> },
    BindIndexBuffer(vk::Buffer, u64, vk::IndexType),
    BindIndexBuffer2(vk::Buffer, u64, u64, vk::IndexType),
    Draw(u32, u32, u32, u32),
    DrawIndexed(u32, u32, u32, i32, u32),
    DrawIndirect(vk::Buffer, u64, u32, u32),
    DrawIndexedIndirect(vk::Buffer, u64, u32, u32),
    DrawMesh(u32, u32, u32),
    DrawMeshIndirect(vk::Buffer, u64, u32, u32),
    Dispatch(u32, u32, u32),
    DispatchIndirect(vk::Buffer, u64),
    FillBuffer(vk::Buffer, u64, u64, u32),
    Timestamp2(vk::PipelineStageFlags2, vk::QueryPool, u32),
    ResetQueryPool(vk::QueryPool, u32, u32),
    BeginQuery(vk::QueryPool, u32, vk::QueryControlFlags),
    EndQuery(vk::QueryPool, u32),
    Viewports(Vec<vk::Viewport>),
    Scissors(Vec<vk::Rect2D>),
    StencilReference(vk::StencilFaceFlags, u32),
    StencilWriteMask(vk::StencilFaceFlags, u32),
    BlendConstants([f32; 4]),
    DepthBounds(f32, f32),
    DepthWriteEnable(bool),
    PrimitiveTopology(vk::PrimitiveTopology),
    PrimitiveRestartEnable(bool),
}

/// A command buffer's recorded commands.
#[derive(Default)]
pub struct TapeData {
    pub ops: Vec<Op>,
    pub bytes: Vec<u8>,
}

// SAFETY: the only pointers in an `Op` are the Vulkan structs' `p_next` (checked null when
// recorded, `own`) and handles; nothing points into renderer memory.
unsafe impl Send for TapeData {}

/// Copies a Vulkan struct whose only borrow is its `p_next` chain into a `'static` one.
macro_rules! own {
    ($t:ident, $x:expr) => {{
        let x = $x;
        assert!(x.p_next.is_null(), concat!("tape: ", stringify!($t), " with a p_next chain"));
        // SAFETY: the lifetime only bounds `p_next`, which is null.
        unsafe { std::mem::transmute::<vk::$t<'_>, vk::$t<'static>>(*x) }
    }};
}

/// Copies a slice of such structs (see `own!`).
macro_rules! own_all {
    ($t:ident, $s:expr) => {
        $s.iter().map(|x| own!($t, x)).collect::<Vec<_>>()
    };
}

#[derive(Default)]
struct StoreInner {
    /// Two most recently touched tapes (MRU at index 0): avoids `HashMap` thrashing on `cb <-> pro` alternation.
    active: [Option<(u64, TapeData)>; 2],
    tapes: HashMap<u64, TapeData>,
}

impl StoreInner {
    #[inline]
    fn flush_active(&mut self) {
        for slot in &mut self.active {
            if let Some((id, data)) = slot.take() {
                self.tapes.insert(id, data);
            }
        }
    }

    #[inline]
    fn push_active(&mut self, id: u64, data: TapeData) {
        if let Some(prev) = self.active[0].replace((id, data))
            && let Some((ev_id, ev_data)) = self.active[1].replace(prev)
        {
            self.tapes.insert(ev_id, ev_data);
        }
    }

    #[inline]
    fn active_mut(&mut self, id: u64) -> Option<&mut TapeData> {
        if self.active[0].as_ref().is_some_and(|(aid, _)| *aid == id) {
            return self.active[0].as_mut().map(|(_, d)| d);
        }
        if self.active[1].as_ref().is_some_and(|(aid, _)| *aid == id) {
            self.active.swap(0, 1);
            return self.active[0].as_mut().map(|(_, d)| d);
        }
        let data = self.tapes.remove(&id)?;
        self.push_active(id, data);
        self.active[0].as_mut().map(|(_, d)| d)
    }
}

/// The tapes of the command buffers not handed over yet (no Vulkan: unit-testable).
#[derive(Default)]
pub struct Store {
    next: Cell<u64>,
    inner: RefCell<StoreInner>,
    /// Since the last report: command buffers taped, commands, commands for a tape that was gone
    /// (dropped: a bug, counted).
    pub stats: Cell<[u64; 3]>,
}

impl Store {
    fn count(&self, i: usize, n: u64) {
        let mut s = self.stats.get();
        s[i] += n;
        self.stats.set(s);
    }

    /// A new virtual command buffer with an empty tape.
    pub fn open(&self) -> vk::CommandBuffer {
        let id = self.next.get() + 1;
        self.next.set(id);
        self.inner.borrow_mut().push_active(id, TapeData::default());
        self.count(0, 1);
        virt(id)
    }

    #[inline]
    pub fn push(&self, cb: vk::CommandBuffer, op: Op) {
        let id = cb.as_raw() & !TAG_MASK;
        let mut inner = self.inner.borrow_mut();
        match inner.active_mut(id) {
            Some(t) => t.ops.push(op),
            None => self.count(2, 1),
        }
        self.count(1, 1);
    }

    pub fn push_bytes(&self, cb: vk::CommandBuffer, bytes: &[u8], op: impl FnOnce(u32, u32) -> Op) {
        let id = cb.as_raw() & !TAG_MASK;
        let mut inner = self.inner.borrow_mut();
        match inner.active_mut(id) {
            Some(t) => {
                let at = t.bytes.len() as u32;
                t.bytes.extend_from_slice(bytes);
                t.ops.push(op(at, bytes.len() as u32));
            }
            None => self.count(2, 1),
        }
        self.count(1, 1);
    }

    /// The tapes of the virtual command buffers in `cbs` as one batch for submission `serial`; None
    /// when `cbs` has none.
    pub fn batch(&self, cbs: &[vk::CommandBuffer], serial: u64) -> Option<Batch> {
        let mut ids = vec![];
        let mut data = vec![];
        let mut inner = self.inner.borrow_mut();
        inner.flush_active();
        for &cb in cbs.iter().filter(|c| is_virtual(**c)) {
            let id = cb.as_raw() & !TAG_MASK;
            // A tape that is gone was counted at its commands; its command buffer is left out (`resolve`).
            data.push(Mutex::new(inner.tapes.remove(&id)));
            ids.push(id);
        }
        if ids.is_empty() {
            return None;
        }
        let n = ids.len();
        let mut order: Vec<(u64, usize)> = ids.iter().copied().zip(0..).collect();
        order.sort_unstable();
        Some(Batch { order, tapes: data, out: (0..n).map(|_| AtomicU64::new(0)).collect(), next: AtomicUsize::new(0), left: Mutex::new(n), cv: Condvar::new(), serial })
    }

    pub fn clear(&self) {
        let mut inner = self.inner.borrow_mut();
        inner.active = [None, None];
        inner.tapes.clear();
    }

    #[cfg(test)]
    pub fn ops_of(&self, cb: vk::CommandBuffer) -> Vec<Op> {
        let id = cb.as_raw() & !TAG_MASK;
        let inner = self.inner.borrow();
        if let Some((_, d)) = inner.active.iter().flatten().find(|(aid, _)| *aid == id) {
            return d.ops.clone();
        }
        inner.tapes.get(&id).map(|t| t.ops.clone()).unwrap_or_default()
    }
}

/// The renderer's side: virtual command buffers, their tapes, the workers.
pub struct Tape {
    pub f: Arc<Fns>,
    /// The renderer's command pool (real command buffers).
    pool: vk::CommandPool,
    family: u32,
    pub store: Store,
    /// Whether the current list's command buffers are virtual (set at its start, `taping`).
    pub list_taping: Cell<bool>,
    workers: RefCell<Vec<(std::sync::mpsc::Sender<Arc<Batch>>, std::thread::JoinHandle<()>)>>,
    /// Replays on the renderer when no worker thread could be started (deliberate fallback).
    fallback: RefCell<Option<WorkerState>>,
    /// Batches handed to the workers whose command buffers are not submitted yet (`flush_held`).
    pub pending: RefCell<Vec<Arc<Batch>>>,
    /// Command buffers whose replay failed (submitted without them), since the last ask.
    failed: Arc<AtomicU64>,
    /// The life of every real command buffer of the renderer's pool (`cbpool.rs`).
    pub ledger: crate::cbpool::Ledger,
    /// Which bind points of the command buffer being recorded have descriptor buffers bound
    /// (desccheck.rs; `VulkanBackend::bind_cached` checks its cache against it).
    pub desc: crate::desccheck::Bound,
}

impl Tape {
    pub fn new(f: Fns, pool: vk::CommandPool, family: u32) -> Tape {
        Tape { f: Arc::new(f), pool, family, store: Store::default(), list_taping: Cell::new(false), workers: Default::default(), fallback: Default::default(), pending: Default::default(), failed: Default::default(), ledger: Default::default(), desc: Default::default() }
    }

    fn push(&self, cb: vk::CommandBuffer, op: Op) {
        self.store.push(cb, op);
    }

    /// A command buffer for a list (or one of its epochs or prologues), recording: virtual when the
    /// list is taped (`list_taping`), else allocated from the renderer's pool and begun.
    pub fn new_cb(&self) -> vk::CommandBuffer {
        let cb = if self.list_taping.get() { self.store.open() } else { self.ledger.alloc(&self.f.dev, self.pool).unwrap() };
        self.desc.fresh(cb);
        cb
    }

    /// A real command buffer from the renderer's pool, begun (`cbpool::Ledger::alloc`: kept for reuse
    /// once the GPU is done with it).
    pub fn alloc_real(&self) -> Result<vk::CommandBuffer, String> {
        let cb = self.ledger.alloc(&self.f.dev, self.pool).map_err(|e| e.to_string())?;
        self.desc.fresh(cb);
        Ok(cb)
    }

    /// The renderer's pool (frees go through `ledger`).
    pub fn pool(&self) -> vk::CommandPool {
        self.pool
    }

    /// Whether lists started now are taped: `VKB_REC_THREADS` above 1 and the caller's conditions.
    pub fn taping(&self, allowed: bool) -> bool {
        allowed && REC_THREADS.get() > 1
    }

    /// Ends a command buffer (a virtual one ends at its replay).
    pub fn end(&self, cb: vk::CommandBuffer) {
        if !is_virtual(cb) {
            unsafe { self.f.dev.end_command_buffer(cb).unwrap() };
        }
    }

    /// At an Execute's submit (after `bump_serial`): hands the tapes of the virtual command buffers in
    /// `cbs` to the workers, to be in Vulkan once the batch's `wait` returns. None when `cbs` has none.
    pub fn take(&self, cbs: &[vk::CommandBuffer], serial: u64, timeline: vk::Semaphore) -> Option<Arc<Batch>> {
        let b = Arc::new(self.store.batch(cbs, serial)?);
        let n = b.tapes.len();
        let want = (REC_THREADS.get() as usize).clamp(1, MAX_THREADS);
        let mut w = self.workers.borrow_mut();
        while w.len() < want {
            let (tx, rx) = std::sync::mpsc::channel::<Arc<Batch>>();
            let (f, family, failed) = (self.f.clone(), self.family, self.failed.clone());
            let k = w.len();
            match std::thread::Builder::new().name(format!("vkback-rec{k}")).spawn(move || worker(&f, family, timeline, &rx, &failed)) {
                Ok(h) => w.push((tx, h)),
                Err(_) => break,
            }
        }
        // Every worker of the current count takes tapes from the batch until none is left.
        let sent = w.iter().take(want.min(n)).filter(|(tx, _)| tx.send(b.clone()).is_ok()).count();
        if sent == 0 {
            let mut fb = self.fallback.borrow_mut();
            let st = fb.get_or_insert_with(|| WorkerState { pool: make_pool(&self.f.dev, self.family), free: vec![], inflight: Default::default() });
            st.retire(&self.f, timeline);
            st.run(&b, &self.failed, |t, st| st.record(&self.f, t));
        }
        Some(b)
    }

    /// The profile line's part since the last one: what was taped and on how many threads.
    pub fn report(&self) -> String {
        let [cbs, ops, dropped] = self.store.stats.replace([0; 3]);
        let failed = self.failed.swap(0, Ordering::Relaxed);
        format!("taped {cbs} command buffers, {ops} commands, on {} recording threads (commands without a tape {dropped}, replays failed {failed})", self.workers.borrow().len())
    }

    /// Ends the workers (each destroys its pool); the device must be idle.
    pub fn shutdown(&self) {
        for (tx, h) in self.workers.borrow_mut().drain(..) {
            drop(tx);
            let _ = h.join();
        }
        if let Some(st) = self.fallback.borrow_mut().take() {
            unsafe { self.f.dev.destroy_command_pool(st.pool, None) };
        }
    }
}

/// One Execute's tapes on their way into Vulkan.
pub struct Batch {
    /// (tape id, index) sorted by id, for `resolve`.
    order: Vec<(u64, usize)>,
    tapes: Vec<Mutex<Option<TapeData>>>,
    out: Vec<AtomicU64>,
    next: AtomicUsize,
    left: Mutex<usize>,
    cv: Condvar,
    serial: u64,
}

impl Batch {
    /// Until every tape is in a real command buffer.
    pub fn wait(&self) {
        let mut l = umem::lockwait::lock(&self.left).unwrap_or_else(|p| p.into_inner());
        while *l > 0 {
            l = self.cv.wait(l).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// The real command buffer of a virtual one of this batch (after `wait`); None if it is not
    /// this batch's, Some(null) if its replay failed.
    fn real_of(&self, cb: vk::CommandBuffer) -> Option<vk::CommandBuffer> {
        let id = cb.as_raw() & !TAG_MASK;
        let i = self.order.binary_search_by_key(&id, |x| x.0).ok()?;
        Some(vk::CommandBuffer::from_raw(self.out[self.order[i].1].load(Ordering::Acquire)))
    }
}

/// Puts the real command buffers in place of the virtual ones of `batches` (waiting for each), in
/// order. A command buffer whose tape or replay failed is left out (counted in `Tape::stats` or
/// `take_failed`): its list is not drawn, the rest is submitted.
pub fn resolve(cbs: &mut Vec<vk::CommandBuffer>, batches: &[Arc<Batch>]) {
    if !cbs.iter().any(|c| is_virtual(*c)) {
        return;
    }
    for b in batches {
        b.wait();
    }
    cbs.retain_mut(|c| {
        if !is_virtual(*c) {
            return true;
        }
        match batches.iter().find_map(|b| b.real_of(*c)) {
            Some(r) if r != vk::CommandBuffer::null() => {
                *c = r;
                true
            }
            _ => false,
        }
    });
}

fn make_pool(dev: &ash::Device, family: u32) -> vk::CommandPool {
    let ci = vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER | vk::CommandPoolCreateFlags::TRANSIENT);
    unsafe { dev.create_command_pool(&ci, None) }.unwrap_or(vk::CommandPool::null())
}

struct WorkerState {
    pool: vk::CommandPool,
    /// Command buffers whose submission has finished: begun again for the next tape (the pool
    /// resets them at begin).
    free: Vec<vk::CommandBuffer>,
    inflight: std::collections::VecDeque<(u64, vk::CommandBuffer)>,
}

impl WorkerState {
    /// Takes tapes of `b` until none is left, each into a command buffer by `rec`.
    fn run(&mut self, b: &Batch, failed: &AtomicU64, mut rec: impl FnMut(&TapeData, &mut Self) -> Option<vk::CommandBuffer>) {
        loop {
            let i = b.next.fetch_add(1, Ordering::Relaxed);
            if i >= b.tapes.len() {
                return;
            }
            let t = b.tapes[i].lock().unwrap_or_else(|p| p.into_inner()).take();
            let cb = t.and_then(|t| rec(&t, self));
            if cb.is_none() {
                failed.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(cb) = cb {
                self.inflight.push_back((b.serial, cb));
            }
            b.out[i].store(cb.map_or(0, |c| c.as_raw()), Ordering::Release);
            let mut l = umem::lockwait::lock(&b.left).unwrap_or_else(|p| p.into_inner());
            *l -= 1;
            if *l == 0 {
                b.cv.notify_all();
            }
        }
    }

    fn record(&mut self, f: &Fns, t: &TapeData) -> Option<vk::CommandBuffer> {
        unsafe {
            let cb = match self.free.pop() {
                Some(c) => c,
                None => f.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)).ok()?[0],
            };
            if f.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).is_err() {
                self.free.push(cb);
                return None;
            }
            for op in &t.ops {
                replay(f, cb, op, &t.bytes);
            }
            if f.dev.end_command_buffer(cb).is_err() {
                self.free.push(cb);
                return None;
            }
            Some(cb)
        }
    }

    /// Command buffers of submissions the GPU has finished go back to `free`.
    fn retire(&mut self, f: &Fns, timeline: vk::Semaphore) {
        let done = unsafe { f.dev.get_semaphore_counter_value(timeline) }.unwrap_or(0);
        while self.inflight.front().is_some_and(|x| x.0 <= done) {
            let (_, cb) = self.inflight.pop_front().unwrap();
            self.free.push(cb);
        }
    }
}

fn worker(f: &Fns, family: u32, timeline: vk::Semaphore, rx: &std::sync::mpsc::Receiver<Arc<Batch>>, failed: &AtomicU64) {
    let mut st = WorkerState { pool: make_pool(&f.dev, family), free: vec![], inflight: Default::default() };
    while let Ok(b) = rx.recv() {
        st.retire(f, timeline);
        if st.pool == vk::CommandPool::null() {
            // No pool: every tape of the batch fails (counted), so the batch still completes.
            st.pool = make_pool(&f.dev, family);
        }
        st.run(&b, failed, |t, st| st.record(f, t));
    }
    // The backend is going (device idle): the pool and its command buffers with it.
    if st.pool != vk::CommandPool::null() {
        unsafe { f.dev.destroy_command_pool(st.pool, None) };
    }
}

/// Records one command into a real command buffer.
///
/// # Safety
/// `cb` is recording, from a pool this thread owns; the op's handles are alive.
pub unsafe fn replay(f: &Fns, cb: vk::CommandBuffer, op: &Op, bytes: &[u8]) {
    let d = &f.dev;
    unsafe {
        match op {
            Op::Barrier(s, t, dep, m, b, i) => d.cmd_pipeline_barrier(cb, *s, *t, *dep, m, b, i),
            Op::MemBarrier2(flags, m) => d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().dependency_flags(*flags).memory_barriers(std::slice::from_ref(m))),
            Op::Barrier2(flags, m, b, i) => d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().dependency_flags(*flags).memory_barriers(m).buffer_memory_barriers(b).image_memory_barriers(i)),
            Op::CopyBuffer(s, t, r) => d.cmd_copy_buffer(cb, *s, *t, r),
            Op::CopyBufferToImage(s, i, l, r) => d.cmd_copy_buffer_to_image(cb, *s, *i, *l, r),
            Op::CopyImageToBuffer(i, l, s, r) => d.cmd_copy_image_to_buffer(cb, *i, *l, *s, r),
            Op::CopyImage(s, sl, t, tl, r) => d.cmd_copy_image(cb, *s, *sl, *t, *tl, r),
            Op::ResolveImage(s, sl, t, tl, r) => d.cmd_resolve_image(cb, *s, *sl, *t, *tl, r),
            Op::ClearColor(i, l, c, r) => d.cmd_clear_color_image(cb, *i, *l, c, r),
            Op::ClearDepth(i, l, c, r) => d.cmd_clear_depth_stencil_image(cb, *i, *l, c, r),
            Op::ClearAttachments(a, r) => d.cmd_clear_attachments(cb, a, r),
            Op::BeginRendering(r) => {
                let mut ri = vk::RenderingInfo::default().flags(r.flags).render_area(r.area).layer_count(r.layers).view_mask(r.view_mask).color_attachments(&r.colors);
                if let Some(x) = r.depth.as_ref() {
                    ri = ri.depth_attachment(x);
                }
                if let Some(x) = r.stencil.as_ref() {
                    ri = ri.stencil_attachment(x);
                }
                d.cmd_begin_rendering(cb, &ri)
            }
            Op::EndRendering => d.cmd_end_rendering(cb),
            Op::Push { layout, stages, offset, at, len } => d.cmd_push_constants(cb, *layout, *stages, *offset, &bytes[*at as usize..(*at + *len) as usize]),
            Op::UpdateBuffer { buf, offset, at, len } => d.cmd_update_buffer(cb, *buf, *offset, &bytes[*at as usize..(*at + *len) as usize]),
            Op::BindPipeline(bp, p) => d.cmd_bind_pipeline(cb, *bp, *p),
            Op::BindDescriptors(bp, layout, a) => {
                if let Some(a) = a {
                    crate::desccheck::check_bind(*a);
                    let infos = [
                        vk::DescriptorBufferBindingInfoEXT::default().address(a[0]).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                        vk::DescriptorBufferBindingInfoEXT::default().address(a[1]).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
                    ];
                    f.dbx.cmd_bind_descriptor_buffers(cb, &infos);
                }
                f.dbx.cmd_set_descriptor_buffer_offsets(cb, *bp, *layout, 0, &[0, 1], &[0, 0]);
                f.dbx.cmd_bind_descriptor_buffer_embedded_samplers(cb, *bp, *layout, 2);
            }
            Op::BindVertexBuffer { first, buf, offset, size, stride } => d.cmd_bind_vertex_buffers2(cb, *first, &[*buf], &[*offset], size.as_ref().map(std::slice::from_ref), stride.as_ref().map(std::slice::from_ref)),
            Op::BindVertexBuffers { first, bufs, offsets, sizes, strides } => d.cmd_bind_vertex_buffers2(cb, *first, bufs, offsets, sizes.as_deref(), strides.as_deref()),
            Op::BindIndexBuffer(b, o, t) => d.cmd_bind_index_buffer(cb, *b, *o, *t),
            Op::BindIndexBuffer2(b, o, s, t) => match f.m5.as_ref() {
                Some(m5) => m5.cmd_bind_index_buffer2(cb, *b, *o, *s, *t),
                None => d.cmd_bind_index_buffer(cb, *b, *o, *t),
            },
            Op::Draw(a, b, c, e) => d.cmd_draw(cb, *a, *b, *c, *e),
            Op::DrawIndexed(a, b, c, v, e) => d.cmd_draw_indexed(cb, *a, *b, *c, *v, *e),
            Op::DrawIndirect(b, o, n, s) => d.cmd_draw_indirect(cb, *b, *o, *n, *s),
            Op::DrawIndexedIndirect(b, o, n, s) => d.cmd_draw_indexed_indirect(cb, *b, *o, *n, *s),
            Op::DrawMesh(x, y, z) => f.mesh.cmd_draw_mesh_tasks(cb, *x, *y, *z),
            Op::DrawMeshIndirect(b, o, n, s) => f.mesh.cmd_draw_mesh_tasks_indirect(cb, *b, *o, *n, *s),
            Op::Dispatch(x, y, z) => d.cmd_dispatch(cb, *x, *y, *z),
            Op::DispatchIndirect(b, o) => d.cmd_dispatch_indirect(cb, *b, *o),
            Op::FillBuffer(b, o, s, v) => d.cmd_fill_buffer(cb, *b, *o, *s, *v),
            Op::Timestamp2(s, p, q) => d.cmd_write_timestamp2(cb, *s, *p, *q),
            Op::ResetQueryPool(p, a, n) => d.cmd_reset_query_pool(cb, *p, *a, *n),
            Op::BeginQuery(p, q, fl) => d.cmd_begin_query(cb, *p, *q, *fl),
            Op::EndQuery(p, q) => d.cmd_end_query(cb, *p, *q),
            Op::Viewports(v) => d.cmd_set_viewport_with_count(cb, v),
            Op::Scissors(s) => d.cmd_set_scissor_with_count(cb, s),
            Op::StencilReference(fm, r) => d.cmd_set_stencil_reference(cb, *fm, *r),
            Op::StencilWriteMask(fm, m) => d.cmd_set_stencil_write_mask(cb, *fm, *m),
            Op::BlendConstants(c) => d.cmd_set_blend_constants(cb, c),
            Op::DepthBounds(a, b) => d.cmd_set_depth_bounds(cb, *a, *b),
            Op::DepthWriteEnable(e) => d.cmd_set_depth_write_enable(cb, *e),
            Op::PrimitiveTopology(t) => d.cmd_set_primitive_topology(cb, *t),
            Op::PrimitiveRestartEnable(e) => d.cmd_set_primitive_restart_enable(cb, *e),
        }
    }
}

/// The recording calls: the same names and arguments as ash's, so the call sites read as before.
/// A real command buffer gets the call now (the old path), a virtual one the op on its tape: one
/// place decides both, so they cannot differ in what reaches the driver.
macro_rules! direct_or_tape {
    ($self:ident, $cb:ident, $direct:expr, $op:expr) => {
        if is_virtual($cb) {
            $self.push($cb, $op)
        } else {
            unsafe { $direct }
        }
    };
}

#[inline]
fn barrier2_op(flags: vk::DependencyFlags, m: &[vk::MemoryBarrier2<'_>], b: &[vk::BufferMemoryBarrier2<'_>], i: &[vk::ImageMemoryBarrier2<'_>]) -> Op {
    if b.is_empty() && i.is_empty() && m.len() == 1 {
        Op::MemBarrier2(flags, own!(MemoryBarrier2, &m[0]))
    } else {
        Op::Barrier2(flags, own_all!(MemoryBarrier2, m), own_all!(BufferMemoryBarrier2, b), own_all!(ImageMemoryBarrier2, i))
    }
}

#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
impl Tape {
    pub unsafe fn cmd_pipeline_barrier(&self, cb: vk::CommandBuffer, s: vk::PipelineStageFlags, t: vk::PipelineStageFlags, dep: vk::DependencyFlags, m: &[vk::MemoryBarrier<'_>], b: &[vk::BufferMemoryBarrier<'_>], i: &[vk::ImageMemoryBarrier<'_>]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_pipeline_barrier(cb, s, t, dep, m, b, i), Op::Barrier(s, t, dep, own_all!(MemoryBarrier, m), own_all!(BufferMemoryBarrier, b), own_all!(ImageMemoryBarrier, i)))
    }
    pub unsafe fn cmd_pipeline_barrier2(&self, cb: vk::CommandBuffer, di: &vk::DependencyInfo<'_>) {
        direct_or_tape!(self, cb, self.f.dev.cmd_pipeline_barrier2(cb, di), {
            assert!(di.p_next.is_null(), "tape: DependencyInfo with a p_next chain");
            // SAFETY: the counts and pointers of a DependencyInfo the caller built from slices.
            let m: &[vk::MemoryBarrier2] = if di.memory_barrier_count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(di.p_memory_barriers, di.memory_barrier_count as usize) } };
            let b: &[vk::BufferMemoryBarrier2] = if di.buffer_memory_barrier_count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(di.p_buffer_memory_barriers, di.buffer_memory_barrier_count as usize) } };
            let i: &[vk::ImageMemoryBarrier2] = if di.image_memory_barrier_count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(di.p_image_memory_barriers, di.image_memory_barrier_count as usize) } };
            barrier2_op(di.dependency_flags, m, b, i)
        })
    }
    pub unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, t: vk::Buffer, r: &[vk::BufferCopy]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_copy_buffer(cb, s, t, r), Op::CopyBuffer(s, t, r.to_vec()))
    }
    pub unsafe fn cmd_copy_buffer_to_image(&self, cb: vk::CommandBuffer, s: vk::Buffer, i: vk::Image, l: vk::ImageLayout, r: &[vk::BufferImageCopy]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_copy_buffer_to_image(cb, s, i, l, r), Op::CopyBufferToImage(s, i, l, r.to_vec()))
    }
    pub unsafe fn cmd_copy_image_to_buffer(&self, cb: vk::CommandBuffer, i: vk::Image, l: vk::ImageLayout, s: vk::Buffer, r: &[vk::BufferImageCopy]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_copy_image_to_buffer(cb, i, l, s, r), Op::CopyImageToBuffer(i, l, s, r.to_vec()))
    }
    pub unsafe fn cmd_copy_image(&self, cb: vk::CommandBuffer, s: vk::Image, sl: vk::ImageLayout, t: vk::Image, tl: vk::ImageLayout, r: &[vk::ImageCopy]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_copy_image(cb, s, sl, t, tl, r), Op::CopyImage(s, sl, t, tl, r.to_vec()))
    }
    pub unsafe fn cmd_resolve_image(&self, cb: vk::CommandBuffer, s: vk::Image, sl: vk::ImageLayout, t: vk::Image, tl: vk::ImageLayout, r: &[vk::ImageResolve]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_resolve_image(cb, s, sl, t, tl, r), Op::ResolveImage(s, sl, t, tl, r.to_vec()))
    }
    pub unsafe fn cmd_clear_color_image(&self, cb: vk::CommandBuffer, i: vk::Image, l: vk::ImageLayout, c: &vk::ClearColorValue, r: &[vk::ImageSubresourceRange]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_clear_color_image(cb, i, l, c, r), Op::ClearColor(i, l, *c, r.to_vec()))
    }
    pub unsafe fn cmd_clear_depth_stencil_image(&self, cb: vk::CommandBuffer, i: vk::Image, l: vk::ImageLayout, c: &vk::ClearDepthStencilValue, r: &[vk::ImageSubresourceRange]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_clear_depth_stencil_image(cb, i, l, c, r), Op::ClearDepth(i, l, *c, r.to_vec()))
    }
    pub unsafe fn cmd_clear_attachments(&self, cb: vk::CommandBuffer, a: &[vk::ClearAttachment], r: &[vk::ClearRect]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_clear_attachments(cb, a, r), Op::ClearAttachments(a.to_vec(), r.to_vec()))
    }
    pub unsafe fn cmd_begin_rendering(&self, cb: vk::CommandBuffer, ri: &vk::RenderingInfo<'_>) {
        direct_or_tape!(self, cb, self.f.dev.cmd_begin_rendering(cb, ri), {
            assert!(ri.p_next.is_null(), "tape: RenderingInfo with a p_next chain");
            // SAFETY: the counts and pointers of a RenderingInfo the caller built from slices and references.
            let colors: &[vk::RenderingAttachmentInfo] = if ri.color_attachment_count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(ri.p_color_attachments, ri.color_attachment_count as usize) } };
            let one = |p: *const vk::RenderingAttachmentInfo| unsafe { p.as_ref() }.map(|x| own!(RenderingAttachmentInfo, x));
            Op::BeginRendering(Box::new(Rendering { flags: ri.flags, area: ri.render_area, layers: ri.layer_count, view_mask: ri.view_mask, colors: own_all!(RenderingAttachmentInfo, colors), depth: one(ri.p_depth_attachment), stencil: one(ri.p_stencil_attachment) }))
        })
    }
    pub unsafe fn cmd_end_rendering(&self, cb: vk::CommandBuffer) {
        direct_or_tape!(self, cb, self.f.dev.cmd_end_rendering(cb), Op::EndRendering)
    }
    pub unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, c: &[u8]) {
        // A zero-byte push writes nothing; Vulkan rejects size 0 (VUID-vkCmdPushConstants-size-arraylength).
        if c.is_empty() {
            return;
        }
        if is_virtual(cb) {
            self.store.push_bytes(cb, c, |at, len| Op::Push { layout, stages, offset, at, len })
        } else {
            unsafe { self.f.dev.cmd_push_constants(cb, layout, stages, offset, c) }
        }
    }
    pub unsafe fn cmd_update_buffer(&self, cb: vk::CommandBuffer, buf: vk::Buffer, offset: u64, data: &[u8]) {
        if is_virtual(cb) {
            self.store.push_bytes(cb, data, |at, len| Op::UpdateBuffer { buf, offset, at, len })
        } else {
            unsafe { self.f.dev.cmd_update_buffer(cb, buf, offset, data) }
        }
    }
    pub unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
        direct_or_tape!(self, cb, self.f.dev.cmd_bind_pipeline(cb, bp, p), Op::BindPipeline(bp, p))
    }
    /// `VulkanBackend::bind_descriptors`'s calls: the resource and sampler descriptor buffers at `a` (once a
    /// command buffer), sets 0 and 1 at their starts, set 2's embedded samplers.
    pub unsafe fn bind_descriptor_buffers(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, a: [vk::DeviceAddress; 2]) {
        let a = self.desc.bound(cb, usize::from(bp == vk::PipelineBindPoint::COMPUTE)).then_some(a);
        if is_virtual(cb) {
            self.push(cb, Op::BindDescriptors(bp, layout, a));
        } else {
            unsafe { replay(&self.f, cb, &Op::BindDescriptors(bp, layout, a), &[]) }
        }
    }
    pub unsafe fn cmd_bind_vertex_buffers2(&self, cb: vk::CommandBuffer, first: u32, bufs: &[vk::Buffer], offsets: &[u64], sizes: Option<&[u64]>, strides: Option<&[u64]>) {
        direct_or_tape!(self, cb, self.f.dev.cmd_bind_vertex_buffers2(cb, first, bufs, offsets, sizes, strides), match (bufs, offsets) {
            ([buf], [offset]) if sizes.is_none_or(|s| s.len() == 1) && strides.is_none_or(|s| s.len() == 1) => Op::BindVertexBuffer { first, buf: *buf, offset: *offset, size: sizes.map(|s| s[0]), stride: strides.map(|s| s[0]) },
            _ => Op::BindVertexBuffers { first, bufs: bufs.to_vec(), offsets: offsets.to_vec(), sizes: sizes.map(<[u64]>::to_vec), strides: strides.map(<[u64]>::to_vec) },
        })
    }
    pub unsafe fn cmd_bind_index_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, t: vk::IndexType) {
        direct_or_tape!(self, cb, self.f.dev.cmd_bind_index_buffer(cb, b, o, t), Op::BindIndexBuffer(b, o, t))
    }
    /// VK_KHR_maintenance5's bind with a size (the caller checks the device has it: `Dev::m5`).
    pub unsafe fn cmd_bind_index_buffer2(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, s: u64, t: vk::IndexType) {
        direct_or_tape!(self, cb, replay(&self.f, cb, &Op::BindIndexBuffer2(b, o, s, t), &[]), Op::BindIndexBuffer2(b, o, s, t))
    }
    pub unsafe fn cmd_draw(&self, cb: vk::CommandBuffer, a: u32, b: u32, c: u32, e: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_draw(cb, a, b, c, e), Op::Draw(a, b, c, e))
    }
    pub unsafe fn cmd_draw_indexed(&self, cb: vk::CommandBuffer, a: u32, b: u32, c: u32, v: i32, e: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_draw_indexed(cb, a, b, c, v, e), Op::DrawIndexed(a, b, c, v, e))
    }
    pub unsafe fn cmd_draw_indirect(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, n: u32, s: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_draw_indirect(cb, b, o, n, s), Op::DrawIndirect(b, o, n, s))
    }
    pub unsafe fn cmd_draw_indexed_indirect(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, n: u32, s: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_draw_indexed_indirect(cb, b, o, n, s), Op::DrawIndexedIndirect(b, o, n, s))
    }
    pub unsafe fn cmd_draw_mesh_tasks(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        direct_or_tape!(self, cb, self.f.mesh.cmd_draw_mesh_tasks(cb, x, y, z), Op::DrawMesh(x, y, z))
    }
    pub unsafe fn cmd_draw_mesh_tasks_indirect(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, n: u32, s: u32) {
        direct_or_tape!(self, cb, self.f.mesh.cmd_draw_mesh_tasks_indirect(cb, b, o, n, s), Op::DrawMeshIndirect(b, o, n, s))
    }
    pub unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_dispatch(cb, x, y, z), Op::Dispatch(x, y, z))
    }
    pub unsafe fn cmd_dispatch_indirect(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64) {
        direct_or_tape!(self, cb, self.f.dev.cmd_dispatch_indirect(cb, b, o), Op::DispatchIndirect(b, o))
    }
    pub unsafe fn cmd_fill_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, s: u64, v: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_fill_buffer(cb, b, o, s, v), Op::FillBuffer(b, o, s, v))
    }
    pub unsafe fn cmd_write_timestamp2(&self, cb: vk::CommandBuffer, s: vk::PipelineStageFlags2, p: vk::QueryPool, q: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_write_timestamp2(cb, s, p, q), Op::Timestamp2(s, p, q))
    }
    pub unsafe fn cmd_reset_query_pool(&self, cb: vk::CommandBuffer, p: vk::QueryPool, a: u32, n: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_reset_query_pool(cb, p, a, n), Op::ResetQueryPool(p, a, n))
    }
    pub unsafe fn cmd_begin_query(&self, cb: vk::CommandBuffer, p: vk::QueryPool, q: u32, fl: vk::QueryControlFlags) {
        direct_or_tape!(self, cb, self.f.dev.cmd_begin_query(cb, p, q, fl), Op::BeginQuery(p, q, fl))
    }
    pub unsafe fn cmd_end_query(&self, cb: vk::CommandBuffer, p: vk::QueryPool, q: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_end_query(cb, p, q), Op::EndQuery(p, q))
    }
    pub unsafe fn cmd_set_viewport_with_count(&self, cb: vk::CommandBuffer, v: &[vk::Viewport]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_viewport_with_count(cb, v), Op::Viewports(v.to_vec()))
    }
    pub unsafe fn cmd_set_scissor_with_count(&self, cb: vk::CommandBuffer, s: &[vk::Rect2D]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_scissor_with_count(cb, s), Op::Scissors(s.to_vec()))
    }
    pub unsafe fn cmd_set_stencil_reference(&self, cb: vk::CommandBuffer, fm: vk::StencilFaceFlags, r: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_stencil_reference(cb, fm, r), Op::StencilReference(fm, r))
    }
    pub unsafe fn cmd_set_stencil_write_mask(&self, cb: vk::CommandBuffer, fm: vk::StencilFaceFlags, m: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_stencil_write_mask(cb, fm, m), Op::StencilWriteMask(fm, m))
    }
    pub unsafe fn cmd_set_blend_constants(&self, cb: vk::CommandBuffer, c: &[f32; 4]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_blend_constants(cb, c), Op::BlendConstants(*c))
    }
    pub unsafe fn cmd_set_depth_bounds(&self, cb: vk::CommandBuffer, a: f32, b: f32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_depth_bounds(cb, a, b), Op::DepthBounds(a, b))
    }
    pub unsafe fn cmd_set_depth_write_enable(&self, cb: vk::CommandBuffer, e: bool) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_depth_write_enable(cb, e), Op::DepthWriteEnable(e))
    }
    pub unsafe fn cmd_set_primitive_topology(&self, cb: vk::CommandBuffer, t: vk::PrimitiveTopology) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_primitive_topology(cb, t), Op::PrimitiveTopology(t))
    }
    pub unsafe fn cmd_set_primitive_restart_enable(&self, cb: vk::CommandBuffer, e: bool) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_primitive_restart_enable(cb, e), Op::PrimitiveRestartEnable(e))
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn buf(n: u64) -> vk::Buffer {
        vk::Buffer::from_raw(n)
    }

    /// A tape holds the commands in the order and with the values of their calls: bytes are copied
    /// when recorded, so a later change to the caller's array does not reach the replay.
    #[test]
    #[allow(unused_assignments)] // `pc[0] = 9` is the caller's later change the tape must not see
    fn tape_keeps_order_and_values() {
        let s = Store::default();
        let cb = s.open();
        assert!(is_virtual(cb));
        let mut pc = [1u8, 2, 3, 4];
        s.push(cb, Op::Dispatch(1, 2, 3));
        s.push_bytes(cb, &pc, |at, len| Op::Push { layout: vk::PipelineLayout::null(), stages: vk::ShaderStageFlags::ALL, offset: 0, at, len });
        pc[0] = 9;
        s.push(cb, Op::Draw(3, 1, 0, 0));
        let ops = s.ops_of(cb);
        assert!(matches!(ops[0], Op::Dispatch(1, 2, 3)));
        assert!(matches!(ops[1], Op::Push { at: 0, len: 4, .. }));
        assert!(matches!(ops[2], Op::Draw(3, 1, 0, 0)));
        let b = s.batch(&[cb], 7).unwrap();
        let t = b.tapes[0].lock().unwrap().take().unwrap();
        assert_eq!(t.bytes, [1, 2, 3, 4]);
        assert_eq!(s.stats.get(), [1, 3, 0]);
    }

    /// A command for a tape that is gone is counted, not recorded elsewhere.
    #[test]
    fn op_without_tape_is_counted() {
        let s = Store::default();
        let cb = s.open();
        s.clear();
        s.push(cb, Op::CopyBuffer(buf(1), buf(2), vec![]));
        assert_eq!(s.stats.get()[2], 1);
        assert!(s.batch(&[cb], 1).unwrap().tapes[0].lock().unwrap().is_none());
    }

    /// Several workers replay one batch in any order; the submission keeps the serial order of the
    /// command buffers (virtual ones out of id order, as an epoch's prologue after its body has), real
    /// ones stay in place, and a failed replay is left out and counted.
    #[test]
    fn parallel_replay_keeps_submission_order() {
        let s = Store::default();
        let (a, b, c, d) = (s.open(), s.open(), s.open(), s.open());
        for (k, cb) in [a, b, c, d].into_iter().enumerate() {
            for _ in 0..=k {
                s.push(cb, Op::Dispatch(k as u32, 0, 0));
            }
        }
        // d's tape is made to fail below (four ops).
        let real = vk::CommandBuffer::from_raw(0x1000);
        let order = vec![real, a, c, b, d];
        let batch = Arc::new(s.batch(&order, 5).unwrap());
        let failed = Arc::new(AtomicU64::new(0));
        let threads: Vec<_> = (0..3)
            .map(|_| {
                let (batch, failed) = (batch.clone(), failed.clone());
                std::thread::spawn(move || {
                    let mut st = WorkerState { pool: vk::CommandPool::null(), free: vec![], inflight: Default::default() };
                    // The "real" buffer of a tape: 0x2000 + the dispatch's x of its ops (its list).
                    st.run(&batch, &failed, |t, _| match t.ops.len() {
                        4 => None,
                        _ => match t.ops[0] {
                            Op::Dispatch(x, ..) => Some(vk::CommandBuffer::from_raw(0x2000 + u64::from(x))),
                            _ => None,
                        },
                    });
                })
            })
            .collect();
        let mut cbs = order.clone();
        resolve(&mut cbs, &[batch]);
        for t in threads {
            t.join().unwrap();
        }
        let raw: Vec<u64> = cbs.iter().map(|c| c.as_raw()).collect();
        assert_eq!(raw, [0x1000, 0x2000, 0x2002, 0x2001]);
        assert_eq!(failed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn real_drops_virtual() {
        let s = Store::default();
        let v = s.open();
        let r = vk::CommandBuffer::from_raw(0x7f00_0000_1000);
        assert_eq!(real(&[v, r]), [r]);
    }

    #[test]
    fn active_tape_switching_and_batch_flush() {
        let s = Store::default();
        let (a, b, c) = (s.open(), s.open(), s.open());
        // c is currently active; switch to a, then b, then back to a, then c.
        s.push(a, Op::Dispatch(1, 0, 0));
        s.push(a, Op::Dispatch(2, 0, 0));
        s.push(b, Op::Dispatch(10, 0, 0));
        s.push_bytes(a, &[0xaa, 0xbb], |at, len| Op::Push { layout: vk::PipelineLayout::null(), stages: vk::ShaderStageFlags::ALL, offset: 0, at, len });
        s.push(c, Op::Draw(3, 1, 0, 0));
        // Batch takes a and c (c is active!) while leaving b intact in Store.
        let batch = s.batch(&[c, a], 9).unwrap();
        let tc = batch.tapes[0].lock().unwrap().take().unwrap();
        let ta = batch.tapes[1].lock().unwrap().take().unwrap();
        assert_eq!(tc.ops.len(), 1);
        assert!(matches!(tc.ops[0], Op::Draw(3, 1, 0, 0)));
        assert_eq!(ta.ops.len(), 3);
        assert_eq!(ta.bytes, [0xaa, 0xbb]);
        // b is still retrievable and writable.
        s.push(b, Op::Dispatch(11, 0, 0));
        assert_eq!(s.ops_of(b).len(), 2);
    }

    #[test]
    fn alternating_cb_pro_avoids_hashmap_spills() {
        let s = Store::default();
        let cb = s.open();
        let pro = s.open();
        for i in 0..100u32 {
            s.push(cb, Op::Dispatch(i, 0, 0));
            s.push(pro, Op::Draw(i, 1, 0, 0));
        }
        assert!(s.inner.borrow().tapes.is_empty(), "alternating cb <-> pro must not spill into HashMap");
        assert_eq!(s.ops_of(cb).len(), 100);
        assert_eq!(s.ops_of(pro).len(), 100);
        let batch = s.batch(&[pro, cb], 12).unwrap();
        let t_pro = batch.tapes[0].lock().unwrap().take().unwrap();
        let t_cb = batch.tapes[1].lock().unwrap().take().unwrap();
        assert_eq!(t_pro.ops.len(), 100);
        assert_eq!(t_cb.ops.len(), 100);
        for i in 0..100u32 {
            assert!(matches!(t_cb.ops[i as usize], Op::Dispatch(x, 0, 0) if x == i));
            assert!(matches!(t_pro.ops[i as usize], Op::Draw(x, 1, 0, 0) if x == i));
        }
    }

    #[test]
    fn barrier2_uses_mem_barrier2_for_single_memory_barrier() {
        let mb = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ);
        let op = barrier2_op(vk::DependencyFlags::BY_REGION, &[mb], &[], &[]);
        match op {
            Op::MemBarrier2(flags, stored) => {
                assert_eq!(flags, vk::DependencyFlags::BY_REGION);
                assert_eq!(stored.src_stage_mask, mb.src_stage_mask);
                assert_eq!(stored.src_access_mask, mb.src_access_mask);
                assert_eq!(stored.dst_stage_mask, mb.dst_stage_mask);
                assert_eq!(stored.dst_access_mask, mb.dst_access_mask);
                assert!(stored.p_next.is_null());
            }
            _ => panic!("expected Op::MemBarrier2 for single memory barrier"),
        }
        // Multiple memory barriers or non-empty image/buffer barriers fall back to Op::Barrier2.
        let multi = barrier2_op(vk::DependencyFlags::empty(), &[mb, mb], &[], &[]);
        assert!(matches!(multi, Op::Barrier2(_, ref m, ref b, ref i) if m.len() == 2 && b.is_empty() && i.is_empty()));
        let ib = vk::ImageMemoryBarrier2::default();
        let with_img = barrier2_op(vk::DependencyFlags::empty(), &[mb], &[], &[ib]);
        assert!(matches!(with_img, Op::Barrier2(_, ref m, ref b, ref i) if m.len() == 1 && b.is_empty() && i.len() == 1));
    }
}
