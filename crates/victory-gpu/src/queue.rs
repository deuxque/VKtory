//! Command queues. Submissions, signals, waits and presents are recorded for vkback, which runs
//! them in order and answers the title's fences (`crate::vklive`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _this: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(windows)]
    let _creation = crate::record::creation!(crate::record::Entry::CreateQueue, _this, out, crate::record::Bytes::of(desc, 1), crate::record::Bytes::of(iid, 1));
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(windows)]
    let _creation = crate::record::creation!(crate::record::Entry::CreateQueueX, this, out, crate::record::Bytes::of(desc, 1), crate::record::Bytes::of(iid, 1));
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Queue>(this)
}

/// A submission: recorded; vkback runs the lists.
pub(crate) extern "system" fn execute(this: This, count: u32, lists: *const This) {
    // The heaps brought up to date first, so the slots this reads go to vkback with the Execute
    // (`record::slot`).
    #[cfg(windows)]
    if !lists.is_null() {
        crate::descriptor::sync_heaps();
    }
    #[cfg(windows)]
    crate::record::call!(crate::record::Entry::Execute, this, count, crate::record::Bytes::of(lists, count as usize));
    if lists.is_null() {
        return;
    }
    // vkback runs the lists; their recorded state is let go here.
    #[cfg(windows)]
    {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        crate::list::uploads_run_by(this, lists);
    }
    let _ = this;
}

/// The start of a present plane: frame token, then the plane's resources.
#[repr(C)]
/// One `D3D12XBOX_PRESENT_PLANE_PARAMETERS` entry (0x48-byte console stride).
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    _tail: [u8; 0x30],
}

const _: () = assert!(std::mem::size_of::<Plane>() == 0x48);

/// Collects non-null plane resource pointers across all `planes` entries at 0x48-byte stride
/// in plane order `[plane0, plane1, ...]`.
fn collect_plane_resources(planes: u32, plane_parameters: *const Plane) -> Vec<This> {
    if planes == 0 || plane_parameters.is_null() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity((planes as usize).min(4));
    for i in 0..(planes as usize).min(4) {
        // SAFETY: caller passes an array of `planes` `D3D12XBOX_PRESENT_PLANE_PARAMETERS` entries.
        let p = unsafe { &*plane_parameters.add(i) };
        if p.count == 0 || p.resources.is_null() {
            continue;
        }
        for j in 0..(p.count as usize).min(4) {
            // SAFETY: `p.resources` points to `p.count` `ID3D12Resource*` entries.
            let r = unsafe { *p.resources.add(j) };
            if !r.is_null() {
                out.push(r);
            }
        }
    }
    out
}
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers. Logged once, so a title that calls them shows up
/// (vkback would forward them as debug labels): the master build was not seen calling them, nor
/// the list's PIX slots (no "method not implemented" for them), 2026-11-27.
extern "system" fn marker(_: This) {
    static SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SEEN.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::info!("queue PIX marker or event called; dropped (profiler-only)");
    }
}
pub(crate) extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    #[cfg(windows)]
    crate::record::call!(crate::record::Entry::Signal, this, fence, value);
    if fence.is_null() {
        return E_INVALIDARG;
    }
    // vkback reaches the fence when its GPU has run what came before (`crate::vklive`'s watcher
    // sets it).
    #[cfg(windows)]
    {
        if crate::vklive::fence_log() {
            tracing::info!(queue = format_args!("{this:?}"), fence = format_args!("{fence:?}"), value, now = crate::fence::completed(fence), "fence log: queue signal");
        }
        // The upload blocks of lists this queue ran and the title has reset lie before it.
        crate::upload::signalled(this as usize, fence as usize, value);
    }
    let _ = (this, value);
    S_OK
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (recorded for vkback).
pub(crate) extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    #[cfg(windows)]
    crate::record::call!(crate::record::Entry::Wait, this, fence, value);
    if fence.is_null() {
        return E_INVALIDARG;
    }
    // vkback runs the queues' work in submission order and honours the wait itself.
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    // D3D12-path state the vkback route does not read; goes with TASKS.md "Slim victory-gpu".
    #[allow(dead_code)]
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        #[cfg(windows)]
        crate::timeline::told("written when its list had run", at as usize, value);
        // The GPU's write on the console: it may land in a GPU-only view, which has no CPU mapping here,
        // so it goes through the runtime's writer (victory-hle xmem `write_title`, boat30-3).
        let le = value.to_le_bytes();
        match crate::resource::title_writer() {
            Some(write) => {
                if !write(at as usize, &le[..bytes]) {
                    static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n <= 16 || n.is_power_of_two() {
                        tracing::error!(n, at = format_args!("{:#x}", at as usize), bytes, "rule32: a GPU write emulated by the CPU could not be written");
                    }
                }
            }
            // SAFETY: the title names writable GPU memory (unified with ours); no runtime writer: no GPU-only views.
            None => unsafe { std::ptr::copy_nonoverlapping(le.as_ptr(), at, bytes) },
        }
        // A fence's value: the events waiting for it are set (fork 85c425a97).
        crate::fence::written(at as usize, bytes);
    }
}



fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);


/// A present: recorded with all non-null plane resources `[plane0, plane1, ...]`;
/// vkback composites two planes (e.g. Series S 1080p world + 4K UI) or shows plane 0.
extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(windows)]
    {
        let res = collect_plane_resources(planes, plane_parameters);
        crate::record::call!(
            crate::record::Entry::Present,
            this,
            planes,
            crate::record::Bytes::of(plane_parameters, planes as usize),
            crate::record::Bytes::of(res.as_ptr(), res.len())
        );
    }
    let called = crate::timeline::span("the title's Present");
    #[cfg(windows)]
    crate::timeline::title_thread();
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    #[cfg(windows)]
    crate::record::at_present(frame);
    #[cfg(windows)]
    crate::vklive::frame_presented();
    #[cfg(windows)]
    crate::vklive::frame_note(frame);
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those that read their slots)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
        }
    }
    let _ = (this, planes, plane_parameters);
    called.end();
    #[cfg(windows)]
    frame_ends();
    S_OK
}

/// Diagnostics: the title's present is over.
#[cfg(windows)]
fn frame_ends() {
    crate::timeline::presented();
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// One page-mapping operation read from a batch at the call (40d8ca511's `PageOp`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PageOp {
    /// Map `len` consecutive pool bytes from `source` at `at`.
    Copy { at: u64, source: u64, len: u64 },
    /// Map the one pool page at `source` `count` times from `at` on.
    Fill { at: u64, source: u64, count: u64 },
    /// Unmap `len` bytes at `at`.
    Unmap { at: u64, len: u64 },
    /// A pool page out of the pool, an address overflow or an unknown range kind.
    Invalid,
}

impl PageOp {
    /// The destination range it changes.
    fn destination(self) -> Option<(u64, u64)> {
        match self {
            PageOp::Copy { at, len, .. } | PageOp::Unmap { at, len } => Some((at, len)),
            PageOp::Fill { at, count, .. } => Some((at, count * PAGE)),
            PageOp::Invalid => None,
        }
    }
}

/// The batches' operations, read now: the arrays are the title's (often on its stack).
///
/// # Safety
/// `batches` holds `count` batches, each with `count` ranges (or null).
unsafe fn read_batches(count: u32, batches: *const PageBatch, pool: u64, pool_pages: u32) -> Vec<PageOp> {
    let mut ops = Vec::new();
    if batches.is_null() || count == 0 {
        return ops;
    }
    // SAFETY: the caller's.
    let batches = unsafe { std::slice::from_raw_parts(batches, count as usize) };
    for b in batches {
        if b.ranges.is_null() || b.count == 0 {
            continue;
        }
        // SAFETY: the caller's.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            #[cfg(windows)]
            {
                crate::count_page_ops(3, u64::from(r.count));
                if r.kind == 1 {
                    crate::count_page_ops(4, u64::from(r.count));
                }
            }
            let len = u64::from(r.count) * PAGE;
            let Some(next) = at.checked_add(len) else {
                ops.push(PageOp::Invalid);
                break;
            };
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool.checked_add(u64::from(r.start) * PAGE);
            ops.push(match (r.kind, source) {
                (0, Some(source)) if inside(r.count) => PageOp::Copy { at, source, len },
                (1, Some(source)) if inside(1) => PageOp::Fill { at, source, count: u64::from(r.count) },
                (2, _) => PageOp::Unmap { at, len },
                (3, _) => {
                    at = next;
                    continue;
                }
                _ => PageOp::Invalid,
            });
            at = next;
        }
    }
    ops
}

/// Maps the operations (victory-hle xmem `map_alias` / `map_aliases`), in order.
pub(crate) fn apply_page_mappings(pool: u64, ops: &[PageOp]) {
    let Some(map) = crate::resource::page_mapper() else { return };
    let many = crate::resource::many_page_mapper();
    let mut gathered: Vec<(u64, u64, u64)> = Vec::new();
    let mut map = |to: u64, from: u64, len: u64| match many {
        Some(_) => {
            gathered.push((to, from, len));
            true
        }
        None => map(to, from, len),
    };
    let mut ok = true;
    for &op in ops {
        ok &= match op {
            PageOp::Copy { at, source, len } => map(at, source, len),
            PageOp::Fill { at, source, count } => (0..count).all(|k| map(at + k * PAGE, source, PAGE)),
            PageOp::Unmap { at, len } => map(at, 0, len),
            PageOp::Invalid => false,
        };
    }
    if let Some(many) = many {
        ok &= many(&gathered);
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed"));
    }
}

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). A queue operation on the console:
/// with vkback live it runs when the renderer reaches it in the queue's order
/// (`crate::maporder`), otherwise at once.
pub(crate) extern "system" fn copy_page_mappings(
    _this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    if crate::resource::page_mapper().is_none() {
        return E_INVALIDARG;
    }
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's CopyPageMappings");
    #[cfg(windows)]
    crate::count_page_ops(2, 1);
    // SAFETY: the title passes `count` batches with their ranges.
    let ops = unsafe { read_batches(count, batches, pool, pool_pages) };
    #[cfg(windows)]
    let ops = {
        use crate::record::{Arg, Bytes};
        let list: &[PageBatch] = if batches.is_null() || count == 0 {
            &[]
        } else {
            // SAFETY: the title passes `count` batches.
            unsafe { std::slice::from_raw_parts(batches, count as usize) }
        };
        // Each batch's ranges too: the title builds them for this call.
        let ranges: Vec<Bytes> = list.iter().map(|b| Bytes::of(b.ranges, b.count as usize)).collect();
        let batches_bytes = Bytes::of(batches, count as usize);
        let mut args: Vec<&dyn Arg> = vec![&count, &batches_bytes, &pool, &pool_pages, &_flags];
        args.extend(ranges.iter().map(|r| r as &dyn Arg));
        let dests: Vec<(u64, u64)> = ops.iter().filter_map(|o| o.destination()).collect();
        let mut ops = Some(ops);
        let mut now = None;
        if crate::vklive::live() {
            crate::record::record_queue_call_then(crate::record::Entry::CopyPageMappingsRanges, _this as *const (), &args, &mut |seq| {
                now = crate::maporder::registered(seq, pool, ops.take().unwrap_or_default(), &dests);
            });
        } else {
            crate::record::record_call(crate::record::Entry::CopyPageMappingsRanges, _this as *const (), &args);
            now = ops.take();
        }
        match now {
            Some(ops) => ops,
            None => return S_OK,
        }
    };
    apply_page_mappings(pool, &ops);
    S_OK
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

/// All 38 slots of the console's queue (0x00-0x128): the last two,
/// `EnableLiveDebuggingX` 0x120 and `WaitX` 0x128, log and fail like any
/// other slot we have not written, instead of reading past the table.
const fn queue_table(newer: bool) -> [*const (); 38] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 38>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<38> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<38> = Table(queue_table(true));
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::QUEUE);
const _: () = assert!(object::slots(&NEWER_FUNCTIONS) >= object::console_slots::QUEUE);

#[cfg(test)]
mod tests {
    use super::*;


    /// Both queue tables reach the console's last slot: `EnableLiveDebuggingX`
    /// 0x120 and `WaitX` 0x128 fail as unwritten slots do instead of
    /// jumping through what follows the table. The methods we answer sit
    /// where the console's `ID3D12CommandQueue` puts them in the
    /// newer layout.
    #[test]
    fn queue_tables_cover_every_console_slot() {
        for table in [&FUNCTIONS, &NEWER_FUNCTIONS] {
            for offset in [0x120, 0x128] {
                // SAFETY: an unwritten slot holds `object::missing`, which
                // takes no arguments.
                let f: extern "system" fn() -> HRESULT =
                    unsafe { std::mem::transmute(table.0[offset / 8]) };
                assert_eq!(f(), object::E_NOTIMPL, "{offset:#x}");
            }
        }
        let at = |offset: usize| NEWER_FUNCTIONS.0[offset / 8];
        for (offset, method, name) in [
            (0x50, execute as *const (), "ExecuteCommandLists"),
            (0x80, signal as *const (), "Signal"),
            (0x88, wait as *const (), "Wait"),
            (0x90, timestamp_frequency as *const (), "GetTimestampFrequency"),
            (0xe0, desc as *const (), "GetDesc"),
            (0xf8, copy_page_mappings as *const (), "CopyPageMappingsBatchX"),
            (0x100, present as *const (), "PresentX"),
            (0x110, signal2_x as *const (), "Signal2X"),
            (0x118, execute_x as *const (), "ExecuteCommandLists2X"),
        ] {
            assert_eq!(at(offset), method, "{name} at {offset:#x}");
        }
    }

    /// A batch is read into operations at the call (40d8ca511's test, without its queue): kinds 0-3,
    /// a pool page past the pool, and the destinations the renderer is told.
    #[test]
    fn page_batches_are_read_at_the_call() {
        let (pool, dst) = (0x1000_0000_u64, 0x2000_0000_u64);
        let ranges = [
            PageRange { kind: 0, start: 1, count: 2 },
            PageRange { kind: 1, start: 3, count: 2 },
            PageRange { kind: 2, start: 0, count: 1 },
            PageRange { kind: 3, start: 0, count: 1 },
            PageRange { kind: 0, start: 3, count: 2 },
        ];
        let batch = PageBatch { destination: dst, count: ranges.len() as u32, ranges: ranges.as_ptr() };
        // SAFETY: one batch with its ranges.
        let ops = unsafe { read_batches(1, &batch, pool, 4) };
        assert_eq!(
            ops,
            vec![
                PageOp::Copy { at: dst, source: pool + PAGE, len: 2 * PAGE },
                PageOp::Fill { at: dst + 2 * PAGE, source: pool + 3 * PAGE, count: 2 },
                PageOp::Unmap { at: dst + 4 * PAGE, len: PAGE },
                PageOp::Invalid,
            ]
        );
        let dests: Vec<_> = ops.iter().filter_map(|o| o.destination()).collect();
        assert_eq!(dests, vec![(dst, 2 * PAGE), (dst + 2 * PAGE, 2 * PAGE), (dst + 4 * PAGE, PAGE)]);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }


    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }

    #[test]
    fn collect_plane_resources_walks_0x48_stride_and_skips_nulls() {
        assert_eq!(std::mem::size_of::<Plane>(), 0x48);
        let r0: This = 0x749ce0 as This;
        let r1: This = 0x749bc0 as This;
        let p0_arr = [r0];
        let p1_arr = [std::ptr::null_mut(), r1];
        let planes = [
            Plane { token: 1, count: 1, resources: p0_arr.as_ptr(), _tail: [0; 0x30] },
            Plane { token: 2, count: 2, resources: p1_arr.as_ptr(), _tail: [0; 0x30] },
        ];
        assert_eq!(collect_plane_resources(2, planes.as_ptr()), vec![r0, r1]);
        assert_eq!(collect_plane_resources(1, planes.as_ptr()), vec![r0]);
        assert!(collect_plane_resources(0, planes.as_ptr()).is_empty());
        assert!(collect_plane_resources(2, std::ptr::null()).is_empty());
    }
}

