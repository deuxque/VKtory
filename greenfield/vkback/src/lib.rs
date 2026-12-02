#![deny(unsafe_op_in_unsafe_fn)]
//! `VulkanBackend`: drives the frame replayer's `Backend` on Vulkan (RADV),
//! with shaders from victory-shader -> dxil-spirv (greenfield/shaders).
//!
//! Descriptors: three persistent update-after-bind sets (0: one bindless
//! array per descriptor type, indexed by the title's descriptor slot number;
//! 1: samplers; 2: static samplers). Images stay in GENERAL layout; every
//! dispatch/draw is followed by a global barrier (correct, not fast).
/// `std::env::var(name)`, read once per call site: the per-op paths test debug variables, and a
/// read of the environment takes its lock and scans it (Wine's is long).
#[macro_export]
macro_rules! envc {
    ($name:literal) => {{
        static V: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
        V.get_or_init(|| std::env::var($name).ok().map(|v| &*Box::leak(v.into_boxed_str()))).ok_or(std::env::VarError::NotPresent)
    }};
}

pub mod collect;
pub mod tape;
mod cbpool;
mod desccheck;
pub mod dev;
pub mod tmem;
pub mod fmt;
pub mod shader;
pub mod viewdesc;
pub mod live;
pub mod switches;
mod triggers;
mod remade;
mod selfread;
pub mod present;
pub mod hotkey;
pub mod texwatch;
pub mod backoff;
pub mod pipejob;
pub mod layout;
pub mod pipestate;
mod census;
mod uav;
mod texback;
pub mod arena;
pub mod fx;
pub mod warm;
pub mod lat;
pub mod frec;
pub mod slotcache;
pub mod tick;
mod exact;
mod texcheck;
mod flatviews;
mod clear;
mod placed;
mod targets;
mod rtsize;
mod bufview;
mod descjob;
mod slotwrite;
mod skiplist;
mod pixprobe;
mod imgview;
mod idle;
mod residency;
mod srclife;
mod fill;
mod refresh;
mod fillgpu;
mod submit;
mod twin;
mod copysub;
mod viewport;
mod dump;
mod rtcheck;
mod watch;
mod coherent;
mod dualsrc;
mod valdump;
mod clampreport; mod tlcap;
use twin::{DepthTwin, PLANE_DEPTH, PLANE_STENCIL, PLANES};
mod listrec;
mod sync;
pub mod maporder;
pub(crate) mod gpuprof;
pub mod notes;
pub mod landing;
mod pipewait;
mod imgmake;
mod xlate;
pub mod shaderstore;
pub mod shaderdb;

use ash::vk;
use dev::{Buf, Dev};
use submit::Submitter;
use frame::backend::*;
use frame::d3d::{ResourceDesc, TexLoc};
use frame::hostbin::{self, HostIndex};
use frame::indirect::IndirectKind;
use frame::objects::{Kind, Object, PipelineInfo};
use frame::views::{ResolvedRef, ViewRef};
use shader::{Tools, Translated};
use fx::{FxNew, HashMap, HashSet};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Gives the texture description and contents of a key (the dry-run replayer behind it).
pub type TexProvider = Box<dyn FnMut(&frame::texture::TexKey) -> Option<(frame::texture::TextureInfo, Option<Vec<u8>>)>>;

pub struct Config {
    pub tools: Tools,
    pub capture: PathBuf,
    /// (stage, hash hex) per `ShaderIdx` of the object table.
    pub shaders: Vec<(String, String)>,
    /// Resources whose host.bin content must NOT be uploaded (reference outputs).
    pub skip_upload: HashSet<u64>,
    /// Entries per bindless array in set 0.
    pub heap_slots: u32,
    /// Title address of each memory heap object (for placed resources).
    pub heap_addrs: HashMap<u64, u64>,
}

/// One texture's GPU fill: detile dispatches (their pass, push constants, run count), then the image copy.
struct FillWork {
    dispatches: Vec<(vk::Pipeline, [u8; 32], u32)>,
    /// The byte runs (not on 4 bytes): buffer copies from the umem buffer behind them into `lin`.
    byte_copies: Vec<(vk::Buffer, vk::BufferCopy)>,
    lin: vk::Buffer,
    image: vk::Image,
    regions: Vec<vk::BufferImageCopy>,
    /// The title memory read, as backing ranges (address, length), for the write matching (`texwatch`).
    pieces: Vec<(u64, u64)>,
    /// Where the texture's linear contents begin in `lin` (`texcheck`).
    lin_off: u64,
    /// Bytes the fill writes (the setup job's size).
    bytes: u64,
    /// Read from the mapped part of the texture's memory, zeros for the rest (`fill::partial_fill_on`).
    partial: bool,
}

/// `tex_keys` hash of a texture the GPU fills from title memory (refreshed without a CPU read).
const GPU_FILLED: u64 = u64::MAX;
/// `tex_keys` hash of a texture the GPU is to fill from title memory whose first fill was refused
/// for now (`fill::Prepared::NotNow`: part of its memory is not umem's yet). It is watched and
/// its fill tried again (`refresh_dirty`); until one works it counts as not filled
/// (`tex_filled`): cleared, not evictable. Before 2026-11-28 such a texture had no key and no
/// watch, and stayed without contents for good (audit A1; 93 in the prison run n3).
const GPU_UNFILLED: u64 = u64::MAX - 1;

/// Raw twins sit this many slots above the title's slot (`emit::set_vkback_host`; checked
/// against `emit::VKBACK_RAW_VIEWS` by `t255_tests`).
pub const RAW_TWIN: u32 = 1 << 21;

const SCRATCH_SLOTS: u64 = 1 << 16;
/// Rect-list scratch: slots of four vertices of up to 64 words each.
const RECT_SLOTS: u64 = 4096;
const RECT_SLOT: u64 = 1024;
const TS_CAP: u32 = 16384;
pub(crate) const MK_CAP: u32 = 1 << 16;
/// Timestamp queries of the latency trace (a ring; two per merged submission).
const LAT_QUERIES: u32 = 4096;
const STAGE_SIZE: u64 = 192 << 20;
/// The op class of ExecuteIndirect (its clamp; the draw or dispatch registers as its own class).
const INDIRECT_CLASS: &str = "op: indirect (clamp + draw/dispatch)";

#[derive(Clone, Copy)]
struct Img {
    image: vk::Image,
    mem: vk::DeviceMemory,
    desc: ResourceDesc,
    fmt: vk::Format,
    bpp: u32,
    layers: u32,
    mips: u32,
    depth: bool,
    /// The title's level that is the image's level 0: placed textures read from a level other than 0
    /// get images of those levels only (`TextureInfo::base_level`, `held_from`), as victory-gpu's host
    /// copies (resource.rs `base_level`, `Made::base`). 0 for every other image.
    base: u32,
}

impl Img {
    /// The image's level that holds the title's level `mip`, if it has one.
    fn level(&self, mip: u32) -> Option<u32> {
        mip.checked_sub(self.base).filter(|&l| l < self.mips)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct ViewKey {
    image: vk::Image,
    ty: vk::ImageViewType,
    fmt: vk::Format,
    mip: u32,
    mips: u32,
    layer: u32,
    layers: u32,
    /// The SRV's ResourceMinLODClamp as f32 bits (0: none), when it lies inside the view's levels.
    min_lod: u32,
    /// Components and aspect (`viewdesc::components`; 0: identity, default aspect).
    comps: u32,
}

struct Pipe {
    pipeline: vk::Pipeline,
    /// Vertex buffer slots its input layout reads (strides are dynamic).
    vb_slots: listrec::VbSlots,
    /// 32-bit float words of a slot-0 vertex (rect lists' fourth corner).
    vb_floats: u32,
    /// Made for rectangle lists with the geometry stage that completes them (`rect_stage`).
    rect_gs: bool,
    /// Shared (cloned per draw), without SPIR-V (only the interface is read after building).
    trs: std::sync::Arc<Vec<Translated>>,
    layout: vk::PipelineLayout,
    set2_layout: vk::DescriptorSetLayout,
    samplers: Vec<vk::Sampler>,
}

/// A pipeline the workers are making: what goes with it once it is there.
struct PartPipe {
    vb_slots: listrec::VbSlots,
    vb_floats: u32,
    rect_gs: bool,
    trs: Vec<Translated>,
    layout: vk::PipelineLayout,
    set2_layout: vk::DescriptorSetLayout,
    samplers: Vec<vk::Sampler>,
}

/// A write the GPU must see in command order (descriptor memory, stride table).
struct PendingWrite {
    buf: vk::Buffer,
    off: u64,
    data: [u8; DESC_MAX],
    len: u8,
}

struct Heap {
    kind: u32,
    start: u64,
    count: u32,
}

#[derive(Debug)] enum DrawCall {
    Draw { vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32 },
    Indexed { index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32 },
    Mesh { x: u32, y: u32, z: u32 },
    Indirect { kind: IndirectKind, buffer: vk::Buffer, offset: u64 },
}

/// What one list did (per-pass status for the driver's log).
#[derive(Clone, Debug, Default)]
pub struct ListStatus {
    pub list: u64,
    pub dispatches: u64,
    pub draws: u64,
    pub indirects: u64,
    /// New issue counts during the list, by category.
    pub issues: BTreeMap<String, u64>,
}

pub struct VulkanBackend {
    /// What the list being recorded owns (listrec.rs), reset at every `begin_list`.
    rec: listrec::ListRec,
    pub status: Vec<ListStatus>,
    list_start: (u64, u64, u64, BTreeMap<String, u64>),
    pub d: Dev,
    pub cfg: Config,
    host: HostIndex,
    host_path: PathBuf,
    // layouts
    set_layouts: [vk::DescriptorSetLayout; 2],
    pipe_layout: vk::PipelineLayout,
    dbx: ash::ext::descriptor_buffer::Device,
    /// Descriptor sizes per set-0 binding, and the sampler descriptor size.
    dsz: [u64; 7],
    /// The null descriptor of each set-0 binding (made once in `null_fill`: a slot is nulled tens of
    /// thousands of times a frame, and each `vkGetDescriptorEXT` of the same constant cost a call).
    null_blobs: [Blob; 7],
    sampler_size: u64,
    boff: Vec<u64>,
    dbuf0: Buf,
    dbuf1: Buf,
    /// Host-visible staging for GPU-ordered descriptor and stride-table writes.
    stage: Buf,
    stage_head: u64,
    pending: Vec<PendingWrite>,
    /// A previous op wrote memory a later op may read.
    dirty: bool,
    timeline: vk::Semaphore,
    serial: u64,
    inflight: Vec<(u64, Vec<vk::CommandBuffer>)>,
    samplers: Vec<vk::Sampler>,
    // objects
    images: HashMap<u64, Img>,
    /// Objects destroyed once the timeline passes the serial (the last batch that may use them):
    /// images of destroyed resources and their views.
    retired: Vec<(u64, Vec<vk::ImageView>, Option<Img>)>,
    /// Live: image memory suballocated from large blocks (`arena`), by image.
    arena: arena::Arena,
    arena_of: HashMap<vk::Image, arena::Piece>,
    /// Live: the fills' linear staging, one persistent buffer handed out as a ring.
    fill_ring: Option<(Buf, arena::Ring)>,
    /// Zeros a partial fill reads where a texture's memory is not mapped (`fill::zero_pieces`), and the
    /// lifetime of copies by their source memory, the spill to GTT (`srclife`).
    /// (Not `zero_buf`: that one is the null views' stand-in, which a shader may write; this one only fills read.)
    fill_zeros: Option<Buf>,
    life: srclife::Life,
    /// Live: detile runs of textures split over several umem pieces (host visible, a ring).
    run_ring: Option<(Buf, arena::Ring)>,
    /// Live: staging of CPU-detiled uploads (host visible, a ring), and their count and bytes.
    upload_ring: Option<(Buf, arena::Ring)>,
    pub cpu_uploads: (u64, u64),
    /// Render-target views by subresource (one per target, not one per bind).
    attach_cache: HashMap<(ViewKey, u32), vk::ImageView>,
    /// Heap samplers by description (one per description, not one per slot write).
    sampler_cache: HashMap<[u32; 13], vk::Sampler>,
    views: HashMap<ViewKey, vk::ImageView>,
    /// The keys of `views` by image: an image's views go with it without a scan of every view
    /// (the scan per destroyed or let-go image was 2.5 % of the renderer in the world, p28).
    views_of: HashMap<vk::Image, Vec<ViewKey>>,
    /// `over_line`'s sum of target bytes and when it was taken.
    target_bytes: std::cell::Cell<(Option<std::time::Instant>, u64)>,
    pipelines: HashMap<u64, PipelineInfo>,
    built: HashMap<u64, Pipe>,
    heaps: HashMap<u64, Heap>,
    /// The view heaps' (start, end) addresses, for `slot_index` (a lookup per slot read).
    pub(crate) view_heaps: Vec<(u64, u64)>,
    pub(crate) primary_view_heap: (u64, u64),
    // state
    pub tm: Option<tmem::TitleMemory>,
    tex: Option<TexProvider>,
    placed_ids: HashMap<(u64, [u32; 14]), u64>,
    placed_next: u64,
    /// Live: textures the GPU writes, by the address of their memory (`alias_at`).
    targets: targets::Targets,
    /// The keys of `attach_cache` by image, for `destroy_object`. `destroy_object` scanned every attachment
    /// view and every GPU-written texture's address for each object gone; superseded placed textures go by the
    /// thousand in the stream-in. These two indexes name what to remove; the same entries go. It was the A/B
    /// switch `VKB_DESTROY_INDEX`, removed in the merge (rule 28; image-create ABBA: supersede_placed 193-206
    /// against 317-329 ms per 45 s of stream-in).
    attach_of: HashMap<vk::Image, Vec<(ViewKey, u32)>>,
    /// Live: placed textures by (address, id): the end of their memory at full size; their keys,
    /// and which slot shows which.
    placed_at: BTreeMap<(u64, u64), u64>,
    /// Live: placed textures read from a level other than 0: the first level filled and watched
    /// (`TextureInfo::hold_from`), the lowest any of their views has started at.
    held_from: HashMap<u64, u32>,
    /// The image each slot's descriptor shows (raw handle, 0: none) and how many slots show each
    /// image (`show_image`): an image retired while slots show it is kept for them (`retire_image`).
    shown: (Vec<u64>, HashMap<u64, u32>),
    /// Images retired while slots still show them, kept until the last of those is written (`retire_image`).
    kept_shown: HashMap<u64, (Vec<vk::ImageView>, Img)>,
    placed_keys: HashMap<u64, (u64, [u32; 14])>,
    /// By slot index (0: none). Dense: every descriptor write clears its slot's entry.
    slot_img: Vec<u64>,
    /// Live, the D3D12 path's budget and idle sweep (resource.rs `room`, `let_go_idle`): textures
    /// filled from title memory that are known but have no image now (let go or refused), how many
    /// slots name each image, the images no slot names (since when, which frame), the frame count.
    lazy: HashMap<u64, (ResourceDesc, frame::texture::TexKey)>,
    naming: HashMap<u64, u32>,
    unnamed: idle::Unnamed,
    frame_no: u64,
    room_at: residency::RoomGate,
    /// When the command pool was last trimmed (`trim_pool`).
    pool_trimmed: std::time::Instant,
    /// Textures let go idle, textures refused for want of room.
    pub let_go: (u64, u64),
    /// Colour twins of depth textures with unordered access (`depth_twin`), by the depth texture
    /// and plane (`PLANE_DEPTH`, `PLANE_STENCIL`); the slots whose unordered view shows a twin.
    twins: HashMap<(u64, u8), DepthTwin>,
    twin_slots: HashMap<u32, (u64, u8)>,
    /// Buffer views that do not start on 4 bytes (`exact`): their copies and the slots showing
    /// them; the buffer the copies live in.
    exact: exact::Homes,
    exact_buf: Option<Buf>,
    /// Packed per-slot flags (`slotcache::FLAG_*`): read hooks, buffer stride entry, shown image, pending retry.
    pub(crate) slot_flags: crate::slotcache::SlotFlags,
    /// A slot whose zero stride entries `slot_reset` owes until its write ends (`write_slot`).
    stride_owed: Option<u32>,
    /// Copies of unordered views to write back after the op (device addresses of the copy, of its
    /// snapshot and of the title bytes; bytes).
    exact_back: Vec<(u64, u64, u64, u64)>,
    /// Copies written back into title memory (`exact_write_back`).
    pub exact_backs: u64,
    /// Copies between depth textures and twins recorded at a use (`twin_bring`).
    pub twin_copies: u64,
    /// Copies of unaligned buffer views (`exact_copy_due`).
    pub exact_copies: u64,
    /// Live: the slots being written are ones picked by index (the Execute's resync, no table
    /// read names them). Only those textures are refused for want of room; a table read is
    /// always served (the D3D12 path bounds `heap_textures` only).
    pub index_slots: bool,
    /// Slots written null for want of room: Live forgets their words, so the next write of the
    /// same words is not skipped and makes the texture once there is room.
    pub uncache: Vec<u64>,
    /// Slots refused for want of texture room, to be written again from title memory now that
    /// there is room (`Live`, at the next Execute): victory-gpu sends a slot only when the title
    /// writes it (`descriptor::sent`), so nothing else would send these again.
    pub retry_slots: Vec<u64>,
    /// Slots left null for a cause that can pass (`slotwrite::Exit::Retry`), and when each is
    /// written again (`take_retry_slots`).
    pub(crate) slot_retry: backoff::Backoff,
    /// Slots nulled because the placed texture they showed was superseded (`supersede_placed`):
    /// Live takes their words out of its cache and remembers them (`Live::stale_words`).
    pub superseded: Vec<u64>,
    /// Slot rewrites vkback started itself, and those with a submission in flight (remade.rs).
    pub remade: remade::Remade,
    refused_slots: HashSet<u64>,
    img_slots: HashMap<u64, Vec<u32>>,
    pub placed_gone: u64,
    /// Placed textures filled again from a lower level for a view that starts lower (`hold_from`).
    pub held_refills: u64,
    /// Images made from a level other than 0 (`Img::base`), and replaced for a view that starts lower.
    pub base_images: u64,
    pub base_replaced: u64,
    /// Diagnostic: placed views at address 0, of them answered by a target registered at 0, and
    /// targets registered at 0.
    pub at_zero: (u64, u64, u64),
    /// Texture SRVs made with a ResourceMinLODClamp above their first level (`write_view`).
    pub min_lod_views: u64,
    /// Our root buffers: the stride table (t255) and a zeroed buffer.
    zero_buf: Option<Buf>,
    strides: Option<Buf>,
    /// `VKB_DBUF0_SENTINEL`: the old resource descriptor buffer, kept, and its canary (desccheck.rs).
    sentinel: Option<(Buf, Buf)>,
    buffers: HashMap<u64, (u64, u64)>,
    /// slot address -> title address of the buffer view there.
    view_addr: slotcache::Paged<u64>,
    /// View heap slot of the first view over title memory (`flatviews.rs`; user word 0x100).
    mem_base: u32,
    pub pstate: pipestate::Counts,
    last_vb_slots: listrec::VbSlots,
    last_vb_floats: u32,
    cb: Option<vk::CommandBuffer>,
    ended: Vec<vk::CommandBuffer>,
    attach_views: Vec<vk::ImageView>,
    buffer_views: Vec<vk::BufferView>,
    /// Every vkCmd* of the backend's own command buffers: straight to Vulkan, or taped for the recording threads (tape.rs).
    vk: tape::Tape,
    signatures: HashMap<u64, IndirectKind>,
    scratch: Option<Buf>,
    scratch_next: u64,
    clamp: (vk::Pipeline, vk::PipelineLayout),
    /// The clamp's report of records it changed (clampreport.rs) and the ops' tags.
    clamp_rep: Option<dev::Buf>,
    /// The past-the-window count shaders write and its value at the last report (`flatviews.rs`).
    flat_past: Option<dev::Buf>,
    flat_past_seen: u32,
    /// Per entry of the count's per-shader table: its count at the last report.
    flat_past_counts: Vec<u32>,
    clamp_tags: clampreport::Tags,
    /// The live present count (set by live.rs at each present): the frame in reports.
    pub(crate) present_no: u64,
    /// Live: the GPU detile pass (title memory runs to a linear buffer).
    detile: (vk::Pipeline, vk::PipelineLayout),
    /// Live: translation jobs not done, by key (xlate.rs).
    translating: xlate::Jobs,
    /// Detile runs by texture shape, flat and row-factored, and the row-factored pass (fill.rs).
    runs: fill::RunCaches,
    /// Live: textures filled by the GPU from title memory (and refreshed that way).
    pub gpu_filled: u64,
    /// Live: GPU fills with byte runs (buffer copies for runs off 4 bytes, `fill::byte_runs`) and those runs.
    pub byte_run_fills: (u64, u64),
    /// Rect lists (topology 17): the fourth corner of each rectangle, computed into `rect_buf`.
    rect: (vk::Pipeline, vk::PipelineLayout),
    /// Writes changed bytes of unordered-view copies back (`exact_write_back`, shaders/writeback.comp).
    writeback: (vk::Pipeline, vk::PipelineLayout),
    rect_buf: Option<Buf>,
    rect_next: u64,
    heap_samplers: Vec<vk::Sampler>,
    /// Render targets cleared or drawn to, in order of first touch.
    pub touched: Vec<u64>,
    pub issues: notes::Issues,
    pub dispatches: u64,
    pub indirects: u64,
    pub lost: bool,
    pub submits: u64,
    /// User word 0x106 (`USER_DISPATCH_THREADS_X`) of the dispatch being recorded: the threads
    /// along X that run, 0 for all of every group (victory-gpu `host_word`, `dispatch`).
    threads_x: u32,
    watch: Option<u64>,
    snap: Option<(u64, Vec<u8>)>,
    written: fx::FxSet<u32>,
    texback: texback::TexBack,
    pub slot_writes: (u64, u64),
    msdebug: Option<Buf>,
    mem_watch: HashMap<u64, Vec<u32>>,
    qpool: vk::QueryPool,
    qstats: bool,
    slot_dbg: HashMap<u32, String>,
    /// Watched ops saved so far (`watch_save`, VKB_WATCH_SAVE).
    watch_saved: u32,
    /// Batch many ops into one submit (off with `VKB_SYNC_OPS`): descriptor writes then also change what earlier recorded ops see.
    batch: bool,
    prev_pipe: u64,
    skip_pipes: HashSet<String>,
    /// `<shot>.probe`: the pixel history of the frame being probed (pixprobe.rs).
    probe: Option<pixprobe::Probe>,
    /// Pipelines of the ray-tracing structure builder (victory-gpu's decision, `Call::PipelineBuilder`).
    builders: HashSet<u64>,
    /// Compute shader hashes whose pipelines are dropped (VKB_NO_RTBUILD: the structure builder).
    pub skip_hashes: HashSet<String>,
    cur_seq: u64,
    pub draws: u64,
    /// Live: the GPU clock (100 MHz) for timestamp query results, set before each resolve.
    pub gpu_clock: u64,
    /// Live: timestamps written at record time that are written again once the GPU has run them
    /// (address, kind 1 GPU clock / 2 system clock, count, stride), as the D3D12 path writes
    /// them when the list has run. Taken by the live driver after each submission.
    pub stamps: Vec<(u64, u8, u32, u64)>,
    /// The pipeline `build_pipeline` is building.
    building: u64,
    pub live: bool,
    /// Live: textures filled from title memory, refreshed in turns at presents (the title streams
    /// and decodes into them after creation): id, key, hash of the last contents.
    tex_keys: BTreeMap<u64, (frame::texture::TexKey, u64)>,
    /// Live: the description of each GPU-filled texture, kept for its refills.
    fill_info: HashMap<u64, std::sync::Arc<frame::texture::TextureInfo>>,
    pub refreshed: (u64, u64),
    /// Live: the textures filled from title memory that the PE side's write reports mark dirty
    /// (`texwatch`); only those are filled again (`VKB_TEX_POLL=1`: the old turns at presents).
    pub texw: texwatch::TexWatch,
    /// Live: image clears, uploads and GPU fills, recorded here instead of a submit and an idle
    /// wait each; submitted ahead of the next batch (`flush_setup`, `submit`).
    setup: Option<vk::CommandBuffer>,
    setup_ops: u32,
    setup_temps: Vec<Buf>,
    /// Fills of the setup job, recorded at its end in two phases (`take_setup`), and their bytes.
    setup_fills: Vec<FillWork>,
    setup_bytes: u64,
    /// Temporary buffers of submitted setup work, freed once the timeline passes the serial.
    inflight_temps: Vec<(u64, Vec<Buf>)>,
    /// Live: textures by console tiling (linear, swizzled, XOR host-rendered, other, XOR from title memory) at creation.
    pub tex_tiling: [u64; 5],
    pub(crate) tex_in_place: imgmake::InPlace,
    /// The pipeline cache (saved under ~/.cache/victory/vkback, `pipejob`), and when it was last
    /// saved with how many pipelines built then.
    pcache: vk::PipelineCache,
    pcache_path: Option<PathBuf>,
    /// Why the shared pipeline cache is neither loaded nor saved in this run (capture tools), if it isn't.
    pcache_off: Option<&'static str>,
    pcache_saved: (std::time::Instant, usize),
    /// Live: pipelines made by workers (`pipejob`): queued ones by object, failures, the per-frame
    /// wait budget and what this frame waited.
    workers: Option<pipejob::Workers>,
    making: HashMap<u64, (u64, PartPipe)>,
    making_n: u64,
    pipe_failed: HashMap<u64, String>,
    /// Pipelines the driver refused with the rectangle geometry stage: made again without it, as
    /// victory-gpu pipeline/host.rs:838-845 does (`if made.is_err() && rect_gs.is_some()`).
    rect_refused: HashSet<u64>,
    /// Live: the compile hold and the game window's presenter (`pipewait`).
    hold: pipewait::Hold,
    /// The shader store (`shaderstore`): recording what draws use, and its warm-up.
    pub sstore: shaderstore::Store,
    /// Live: pipelines queued for the workers, draws/dispatches dropped while theirs was being made.
    pub pipe_stats: (u64, u64),
    /// CPU time per category (seconds, calls): VKB timing breakdown.
    /// CPU time per label: keyed by the label's address (a string compare per sample was a
    /// measurable cost at a million samples a second); labels are merged by text in the report.
    pub prof: std::cell::RefCell<crate::lat::Snap>,
    /// Labels timed lately that no enclosing label has claimed yet, as (start, length) in ns on the
    /// profile clock (`pf_span`): what gives each label its own time.
    prof_open: std::cell::RefCell<Vec<(u64, u64)>>,
    /// The descriptor bytes of an Execute's index slots, made on a helper thread (`descjob`).
    aside: std::cell::RefCell<descjob::Aside>,
    ts_pool: vk::QueryPool,
    ts_n: u32,
    /// GPU op-class timeline: (query, label, command buffer generation).
    mk_pool: vk::QueryPool,
    marks: Vec<(u32, &'static str, u64)>,
    cb_gen: u64,
    /// Precise sync (when batched; `VKB_SYNC_OPS` turns it off with batching).
    precise: bool,
    /// Live (`use_direct_descriptors`): descriptors and strides are written by the CPU straight
    /// into host-visible (BAR) buffers when the op that needs them is recorded, as the D3D12 path
    /// writes its shader-visible heap at record time; no staging copies, no epoch prologues, and
    /// the title's barriers are recorded in line.
    direct: bool,
    /// Live: command buffers of an Execute on their way to the submission thread, and the serial
    /// the submission signals (`flush_held`).
    held: std::cell::RefCell<(Vec<vk::CommandBuffer>, u64)>,
    held_failed: std::cell::Cell<bool>,
    /// The submission thread (`start_submitter`).
    submitter: Option<Submitter>,
    /// Live: the pipeline warm-up list (`warm`), and pipelines it started not yet drawn with.
    warm: Option<warm::Warm>,
    warm_started: HashSet<u64>,
    /// Pipelines the title created that the warm-up starts, with their key, before the backend
    /// object exists (Live makes objects at their first use).
    warm_infos: HashMap<u64, ([u8; 16], PipelineInfo)>,
    /// Pipeline objects put into `pipelines` by the warm-up (kept at the first use if the key
    /// matches).
    warm_inserted: HashSet<u64>,
    /// Latency trace (`lat`): timestamp queries around each merged submission, (serial, first
    /// query) not read yet, and the two command buffers of each, freed once done.
    lat_pool: vk::QueryPool,
    lat_next: std::cell::Cell<u32>,
    lat_pending: std::cell::RefCell<Vec<(u64, u32, [vk::CommandBuffer; 2])>>,
    fill_clock: fillgpu::FillClock,
    /// Precise: a global barrier is due before the next op (title barrier, copy, internal write).
    need_barrier: bool,
    /// Precise: the previous op was a copy or an internal write; barrier before the next op.
    after_barrier: bool,
    /// Precise: images drawn to or cleared since the last barrier (D3D12 orders those without barriers).
    att_written: HashSet<u64>,
    clear_att: Option<u64>,
    /// Precise: descriptor slots read by ops of the current epoch / by the op being set up.
    epoch_reads: fx::FxSet<u64>,
    cur_reads: fx::FxSet<u64>,
    /// A descriptor write hits a slot an op of this epoch already read: start a new epoch.
    conflict: bool,
    /// Descriptor copies (staging ring -> descriptor buffers) applied at the start of the epoch.
    epoch_copies: Vec<(vk::Buffer, vk::BufferCopy)>,
    /// Indirect-argument clamps (push constants) run in the epoch prologue.
    epoch_clamps: Vec<[u8; 32]>,
    /// Direct mode: the open command buffer with this epoch's clamps (sync.rs `clamp_prologue`).
    clamp_pro: Option<vk::CommandBuffer>,
    /// Direct mode: a draw or dispatch was recorded after the open clamp prologue took its place
    /// (gpu-hints #5 count in `execute_indirect`).
    wrote_after_pro: bool,
    /// Stages and write accesses of work recorded since the last barrier.
    since: (vk::PipelineStageFlags2, vk::AccessFlags2),
    /// Ops recorded in the current epoch body.
    body_ops: u32,
    pass_open: Option<(Vec<TargetRef>, Option<TargetRef>, vk::Extent2D)>,
    bound: (vk::CommandBuffer, [vk::Pipeline; 2], [vk::PipelineLayout; 2]),
    marks_on: bool,
    /// Per mark: (pipeline, list number, pass number) of the profiled frame (gpuprof.rs).
    mark_tags: Vec<(u64, u32, u32)>,
    /// gpuprof.rs: list and pass numbering of the profiled frame.
    prof_tags: gpuprof::ProfTags,
    /// gpuprof.rs: the profiled frame's indirect ops (pipeline, scratch slot offset, kind code), so
    /// the report can give the clamped argument sizes per pipeline.
    prof_indirect: Vec<(u64, u64, u32)>,
    /// The per-format clear value conversion (clear.rs `color_value`); always on since the
    /// float-bits A/B was answered.
    pub clear_convert: bool,
    pub sync_stats: SyncStats,
}

/// Counters of the precise sync mode.
#[derive(Default, Debug, Clone)]
pub struct SyncStats {
    pub epochs: u64,
    pub conflict_epochs: u64,
    pub barriers: u64,
    pub title_barriers: u64,
    pub title_barriers_skipped: u64,
    pub title_syncs: u64,
    pub attachment_barriers: u64,
    pub copy_barriers: u64,
    pub merged_draws: u64,
    pub skipped_prologues: u64,
    pub narrow_barriers: u64,
    pub ops: u64,
    /// ExecuteIndirect argument clamps, and the prologue command buffers that hold them (direct mode).
    pub clamps: u64,
    pub clamp_prologues: u64,
    /// `VKB_CLAMP_VERIFY=1`: in-line checks of indirect dispatches' records (sync.rs `verify_clamp`).
    pub clamp_verifies: u64,
}

impl VulkanBackend {
    pub fn new(cfg: Config) -> Result<VulkanBackend, String> {
        crate::tick::calibrate();
        Self::with_dev(cfg, Dev::new()?, None)
    }

    pub fn with_dev(cfg: Config, d: Dev, tm: Option<tmem::TitleMemory>) -> Result<VulkanBackend, String> {
        // VKB_VALDUMP: the intermediate-value buffer, before any pipeline is made (valdump.rs).
        valdump::init(&d);
        let host_path = cfg.capture.join("host.bin");
        // Live (no capture): no host.bin, the index is empty.
        let host = if host_path.exists() { hostbin::index(&host_path).map_err(|e| format!("host.bin: {e}"))? } else { HostIndex { packed: false, textures: vec![] } };
        let n = cfg.heap_slots;
        let e = |x: vk::Result| format!("vulkan: {x}");
        unsafe {
            let layout = layout::make(&d, n)?;
            let [l0, _] = layout.sets;
            let dbx = ash::ext::descriptor_buffer::Device::new(&d.instance, &d.dev);
            let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
            d.instance.get_physical_device_properties2(d.phys, &mut p2);
            let dsz = [
                props.sampled_image_descriptor_size as u64,
                props.storage_image_descriptor_size as u64,
                props.uniform_texel_buffer_descriptor_size as u64,
                props.storage_texel_buffer_descriptor_size as u64,
                props.storage_buffer_descriptor_size as u64,
                props.storage_buffer_descriptor_size as u64,
                props.uniform_buffer_descriptor_size as u64,
            ];
            let sampler_size = props.sampler_descriptor_size as u64;
            let boff: Vec<u64> = (0..7).map(|i| dbx.get_descriptor_set_layout_binding_offset(l0, i)).collect();
            let size0 = dbx.get_descriptor_set_layout_size(l0);
            let dbuf0 = d.buffer(size0, vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, false)?;
            let dbuf1 = d.buffer(2048 * sampler_size, vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, false)?;
            desccheck::set_bases(dbuf0.addr, dbuf1.addr);
            let stage = d.buffer(STAGE_SIZE, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
            let mut tl = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let timeline = d.dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl), None).map_err(e)?;
            // umem's sparse unbinds wait for this timeline at the last value submitted (`dev::submit_on`).
            if let Some(m) = &d.keep {
                m.set_reader_timeline(timeline); m.reader_reserve(1); // work recorded before the first submission signals 1 (`bump_serial`)
            }
            let (set_layouts, pipe_layout) = (layout.sets, layout.pipe);
            let samplers: Vec<vk::Sampler> = vec![];
            let mesh = ash::ext::mesh_shader::Device::new(&d.instance, &d.dev);
            let vk = tape::Tape::new(tape::Fns { dev: d.dev.clone(), m5: d.m5.clone(), mesh, dbx: dbx.clone() }, d.pool, d.family);
            let mut be = VulkanBackend {
                status: vec![],
                list_start: (0, 0, 0, BTreeMap::new()),
                d,
                cfg,
                host,
                host_path,
                set_layouts,
                pipe_layout,
                dbx,
                dsz,
                null_blobs: [Blob::new(0); 7],
                sampler_size,
                boff,
                dbuf0,
                dbuf1,
                stage,
                stage_head: 0,
                pending: vec![],
                dirty: true,
                timeline,
                serial: 0,
                inflight: vec![],
                samplers,
                images: HashMap::new(),
                retired: vec![],
                attach_cache: HashMap::new(),
                arena: Default::default(),
                arena_of: HashMap::new(),
                fill_ring: None,
                fill_zeros: None,
                life: Default::default(),
                run_ring: None,
                upload_ring: None,
                cpu_uploads: (0, 0),
                sampler_cache: HashMap::new(),
                views: HashMap::new(),
                views_of: HashMap::new(),
                target_bytes: Default::default(),
                pipelines: HashMap::new(),
                built: HashMap::new(),
                heaps: HashMap::new(),
                view_heaps: Vec::new(),
                primary_view_heap: (0, 0),
                tm,
                tex: None,
                placed_ids: HashMap::new(),
                placed_next: 0,
                targets: Default::default(),
                attach_of: HashMap::new(),
                placed_at: BTreeMap::new(),
                held_from: HashMap::new(),
                shown: Default::default(),
                kept_shown: HashMap::new(),
                placed_keys: HashMap::new(),
                slot_img: Vec::new(),
                lazy: HashMap::new(),
                naming: HashMap::new(),
                unnamed: Default::default(),
                frame_no: 0,
                room_at: residency::RoomGate::new(),
                pool_trimmed: std::time::Instant::now(),
                let_go: (0, 0),
                twins: HashMap::new(),
                twin_slots: HashMap::new(),
                exact: exact::Homes::default(),
                exact_buf: None,
                slot_flags: crate::slotcache::SlotFlags::new(SLOT_STRIDES_COUNT),
                stride_owed: None,
                exact_back: Vec::new(),
                exact_backs: 0,
                exact_copies: 0,
                twin_copies: 0,
                index_slots: false,
                uncache: vec![],
                retry_slots: vec![],
                slot_retry: Default::default(),
                superseded: vec![],
                remade: Default::default(),
                refused_slots: HashSet::new(),
                img_slots: HashMap::new(),
                held_refills: 0,
                base_images: 0,
                base_replaced: 0,
                at_zero: (0, 0, 0),
                placed_gone: 0,
                min_lod_views: 0,
                zero_buf: None,
                strides: None,
                sentinel: None,
                buffers: HashMap::new(),
                view_addr: Default::default(),
                mem_base: n.min(RAW_TWIN - flatviews::SLOTS - 1),
                rec: listrec::ListRec::new(),
                pstate: Default::default(),
                last_vb_slots: Default::default(),
                last_vb_floats: 0,
                cb: None,
                ended: vec![],
                attach_views: vec![],
                buffer_views: vec![],
                vk,
                signatures: HashMap::new(),
                scratch: None,
                scratch_next: 0,
                clamp: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                clamp_rep: None,
                flat_past: None,
                flat_past_seen: 0,
                flat_past_counts: Vec::new(),
                clamp_tags: clampreport::Tags::default(),
                present_no: 0,
                detile: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                translating: Default::default(),
                runs: Default::default(),
                byte_run_fills: (0, 0),
                gpu_filled: 0,
                rect: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                writeback: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                rect_buf: None,
                rect_next: 0,
                heap_samplers: vec![],
                touched: vec![],
                issues: Default::default(),
                dispatches: 0,
                threads_x: 0,
                indirects: 0,
                lost: false,
                submits: 0,
                qpool: vk::QueryPool::null(),
                qstats: false,
                snap: None,
                written: Default::default(),
                texback: Default::default(),
                slot_writes: (0, 0),
                msdebug: None,
                mem_watch: HashMap::new(),
                // VKB_WATCH_PIPELINE=<hex id>: dumps the push words of that pipeline's draws and
                // dispatches, and notes slot views for the dump. Owner: vkback (greenfield/main).
                // Reason: debugging one pass's bindings. Remove once the world renders as on the
                // D3D12 path and per-draw diffs (rule 8) replace hand dumps.
                watch: crate::envc!("VKB_WATCH_PIPELINE").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()),
                slot_dbg: HashMap::new(),
                watch_saved: 0,
                batch: crate::envc!("VKB_SYNC_OPS").is_err(),
                prev_pipe: 0,
                probe: None,
                skip_pipes: crate::envc!("VKB_SKIP_FILE").ok().and_then(|f| std::fs::read_to_string(f).ok()).map(|t| skiplist::parse(&t)).unwrap_or_default(),
                cur_seq: 0,
                draws: 0,
                gpu_clock: 0,
                stamps: Vec::new(),
                building: 0,
                live: false,
                tex_keys: BTreeMap::new(),
                fill_info: HashMap::new(),
                texw: Default::default(),
                setup: None,
                setup_ops: 0,
                setup_temps: vec![],
                setup_fills: vec![],
                setup_bytes: 0,
                inflight_temps: vec![],
                tex_tiling: [0; 5],
                tex_in_place: Default::default(),
                pcache: vk::PipelineCache::null(),
                pcache_path: None,
                pcache_off: None,
                pcache_saved: (std::time::Instant::now(), 0),
                workers: None,
                making: HashMap::new(),
                making_n: 0,
                pipe_failed: HashMap::new(),
                rect_refused: Default::default(),
                hold: pipewait::Hold::new(),
                sstore: Default::default(),
                pipe_stats: (0, 0),
                refreshed: (0, 0),
                skip_hashes: HashSet::new(),
                builders: HashSet::default(),
                prof: Default::default(),
                prof_open: Default::default(),
                aside: Default::default(),
                ts_pool: vk::QueryPool::null(),
                ts_n: 0,
                mk_pool: vk::QueryPool::null(),
                marks: vec![],
                cb_gen: 0,
                direct: false,
                held: Default::default(),
                held_failed: Default::default(),
                submitter: None,
                warm: None,
                warm_started: HashSet::new(),
                warm_infos: HashMap::new(),
                warm_inserted: HashSet::new(),
                lat_pool: vk::QueryPool::null(),
                lat_next: Default::default(),
                lat_pending: Default::default(),
                fill_clock: Default::default(),
                precise: crate::envc!("VKB_SYNC_OPS").is_err(),
                need_barrier: false,
                after_barrier: false,
                att_written: HashSet::new(),
                clear_att: None,
                epoch_reads: Default::default(),
                cur_reads: Default::default(),
                conflict: false,
                epoch_copies: vec![],
                epoch_clamps: vec![],
                clamp_pro: None,
                wrote_after_pro: false,
                since: (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                body_ops: 0,
                clear_convert: true,
                pass_open: None,
                bound: (vk::CommandBuffer::null(), [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]),
                marks_on: true,
                mark_tags: vec![],
                prof_tags: gpuprof::ProfTags::default(),
                prof_indirect: vec![],
                sync_stats: SyncStats::default(),
            };
            be.mk_pool = be.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(MK_CAP), None).map_err(|e| format!("timestamp pool: {e}"))?;
            let mp = be.mk_pool;
            be.d.one_shot(|cb| be.d.dev.cmd_reset_query_pool(cb, mp, 0, MK_CAP))?;
            be.ts_pool = be.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(TS_CAP), None).map_err(|e| format!("timestamp pool: {e}"))?;
            let tp = be.ts_pool;
            be.d.one_shot(|cb| be.d.dev.cmd_reset_query_pool(cb, tp, 0, TS_CAP))?;
            // The pipeline-statistics pool for live debugging (`debug_ops`), made at every start.
            let flags = vk::QueryPipelineStatisticFlags::CLIPPING_INVOCATIONS | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS | if be.d.mesh_queries { vk::QueryPipelineStatisticFlags::TASK_SHADER_INVOCATIONS_EXT | vk::QueryPipelineStatisticFlags::MESH_SHADER_INVOCATIONS_EXT } else { vk::QueryPipelineStatisticFlags::empty() };
            be.qpool = be.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::PIPELINE_STATISTICS).query_count(1).pipeline_statistics(flags), None).map_err(|e| format!("query pool: {e}"))?;
            be.pcache_path = if crate::envc!("VKB_NO_PIPELINE_CACHE").ok().map(std::ffi::OsStr::new).is_some() { None } else { pipejob::cache_path(&be.d.instance.get_physical_device_properties(be.d.phys)) };
            be.pcache_off = pipejob::cache_skip_reason(std::env::var("MESA_VK_TRACE").ok().as_deref(), std::env::var("ENABLE_VULKAN_RENDERDOC_CAPTURE").ok().as_deref());
            let (cache, how) = pipejob::load_cache(&be.d.dev, be.pcache_path.as_ref(), be.pcache_off);
            be.pcache = cache;
            match how {
                pipejob::CacheLoad::Empty => {}
                pipejob::CacheLoad::Loaded(n) => eprintln!("vkback: pipeline cache loaded: {:.1} MB", n as f64 / 1048576.0),
                pipejob::CacheLoad::TooBig(n) => {
                    let ex = format!("{:.1} MB > {} MB: {:?}", n as f64 / 1048576.0, pipejob::MAX_CACHE_BYTES >> 20, be.pcache_path);
                    eprintln!("vkback: pipeline cache not loaded (over the size limit): {ex}");
                    be.note("pipeline cache not loaded (over the size limit)", || ex);
                }
                pipejob::CacheLoad::Skipped(r) => {
                    eprintln!("vkback: pipeline cache neither loaded nor saved: {r}");
                    be.note("pipeline cache neither loaded nor saved (capture tool)", || r.to_owned());
                }
            }
            be.setup_root_buffers()?;
            Ok(be)
        }
    }

    /// t255, the zeroed buffer, and the views over title memory (`flatviews.rs`).
    fn setup_root_buffers(&mut self) -> Result<(), String> {
        self.null_fill()?;
        let dz = self.d.buffer(16 << 20, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false)?;
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, dz.buf, 0, vk::WHOLE_SIZE, 0) })?;
        self.zero_buf = Some(dz);
        // Device-local: entries are written in command order through the staging copies (a CPU write would race recorded ops).
        let st = self.d.buffer(SLOT_STRIDES_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, false)?;
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, st.buf, 0, vk::WHOLE_SIZE, 0) })?;
        let scratch = self.d.buffer(SCRATCH_SLOTS * 32, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER, true)?;
        self.scratch = Some(scratch);
        unsafe {
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/clamp.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
            let pl = self.d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).map_err(|e| e.to_string())?;
            // The report buffer's address as the shader's specialization constants 0 and 1 (clampreport.rs).
            let rep = self.d.buffer_readback(clampreport::BYTES, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            std::ptr::write_bytes(rep.ptr, 0, clampreport::BYTES as usize);
            let words = [rep.addr as u32, (rep.addr >> 32) as u32];
            let entries = [vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4), vk::SpecializationMapEntry::default().constant_id(1).offset(4).size(4)];
            let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let spec = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
            self.clamp_rep = Some(rep);
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main").specialization_info(&spec)).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.clamp = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/rect.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.rect = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/writeback.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.writeback = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/detile.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
            let pl2 = self.d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl2);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.detile = (p, pl2);
            self.runs.rows_pipe = self.make_detile_rows(pl2)?;
        }
        self.rect_buf = Some(self.d.buffer(RECT_SLOTS * RECT_SLOT, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER, false)?);
        self.strides = Some(st);
        self.write_flat_views();
        Ok(())
    }

    /// Descriptor blobs (the GPU's own format) for the descriptor types we write.
    fn img_blob(&self, binding: u32, view: vk::ImageView) -> Blob {
        let (ty, sz) = if binding == 0 { (vk::DescriptorType::SAMPLED_IMAGE, self.dsz[0]) } else { (vk::DescriptorType::STORAGE_IMAGE, self.dsz[1]) };
        let info = vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL);
        let mut out = Blob::new(sz);
        let g = if binding == 0 { vk::DescriptorGetInfoEXT::default().ty(ty).data(vk::DescriptorDataEXT { p_sampled_image: &info }) } else { vk::DescriptorGetInfoEXT::default().ty(ty).data(vk::DescriptorDataEXT { p_storage_image: &info }) };
        unsafe { self.dbx.get_descriptor(&g, &mut out) };
        out
    }

    fn sampler_blob(&self, s: vk::Sampler) -> Blob {
        let mut out = Blob::new(self.sampler_size);
        let g = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLER).data(vk::DescriptorDataEXT { p_sampler: &s });
        unsafe { self.dbx.get_descriptor(&g, &mut out) };
        out
    }

    fn desc_off(&self, binding: u32, index: u32) -> u64 {
        self.boff[binding as usize] + u64::from(index) * self.dsz[binding as usize]
    }

    /// `queue_write` (descjob.rs) without its `dbuf0` check: for `queue_desc` and the descriptor jobs' sink.
    pub(crate) fn queue_write_raw(&mut self, buf: vk::Buffer, off: u64, bytes: &[u8]) {
        if self.direct {
            // An Execute's slots made aside: behind the helper's jobs, in order (`descjob`).
            if self.collecting()
                && let Some(sel) = self.sel_of(buf)
            {
                let mut data = [0u8; DESC_MAX];
                data[..bytes.len()].copy_from_slice(bytes);
                self.desc_job(descjob::Job::Bytes { sel, len: bytes.len() as u8, off, data });
                return;
            }
            // (As `run_job`'s check, for the bytes written without a job: image and sampler
            // descriptors, audit A0.)
            if self.aside_in_flight() {
                let (index_slots, in_list) = (self.index_slots, self.cb.is_some());
                self.note("descriptor bytes written on the renderer while a helper batch is in flight (order lost)", || format!("+{off:#x} len {}; index slots {index_slots}, in a list {in_list}", bytes.len()));
            }
            let ptr = if buf == self.dbuf0.buf {
                self.dbuf0.ptr
            } else if buf == self.dbuf1.buf {
                self.dbuf1.ptr
            } else {
                self.strides.as_ref().filter(|b| b.buf == buf).map_or(std::ptr::null_mut(), |b| b.ptr)
            };
            if !ptr.is_null() {
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(off as usize), bytes.len()) };
                return;
            }
        }
        let mut data = [0u8; DESC_MAX];
        data[..bytes.len()].copy_from_slice(bytes);
        self.pending.push(PendingWrite { buf, off, data, len: bytes.len() as u8 });
    }

    fn queue_desc(&mut self, binding: u32, index: u32, blob: &[u8]) {
        // Past the binding's slots the bytes would land in the next binding or past the buffer:
        // not written, counted (desccheck.rs).
        if !desccheck::check_slot(binding, index, layout::desc_counts(self.cfg.heap_slots)[binding as usize]) {
            return;
        }
        self.aside_mark_desc(binding, index);
        let (off, buf) = (self.desc_off(binding, index), self.dbuf0.buf);
        self.queue_write_raw(buf, off, blob);
    }

    /// Fills a whole descriptor array with one blob (initial state), through staging, immediately.
    fn fill_array(&mut self, binding: u32, count: u32, blob: &[u8]) -> Result<(), String> {
        let sz = blob.len() as u64;
        let total = u64::from(count) * sz;
        let base = self.boff[binding as usize];
        if blob.iter().all(|b| *b == 0) {
            let buf = self.dbuf0.buf;
            return self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, buf, base, total, 0) });
        }
        let chunk = (STAGE_SIZE / sz) * sz;
        let mut done = 0;
        while done < total {
            let n = chunk.min(total - done);
            for i in 0..(n / sz) {
                unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), self.stage.ptr.add((i * sz) as usize), sz as usize) };
            }
            let (sb, db) = (self.stage.buf, self.dbuf0.buf);
            self.one_shot_timed(|cb| unsafe { self.vk.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: 0, dst_offset: base + done, size: n }]) })?;
            done += n;
        }
        Ok(())
    }

    /// Every descriptor starts as a null descriptor (robustness2) so a read of a slot the replay never wrote returns 0
    /// instead of faulting the GPU; samplers start as a default sampler.
    fn null_fill(&mut self) -> Result<(), String> {
        let counts = layout::desc_counts(self.cfg.heap_slots);
        for (b, &cnt) in counts.iter().enumerate() {
            let blob = if b < 2 { self.img_blob(b as u32, vk::ImageView::null()) } else { self.buf_blob(b as u32, 0, 0, vk::Format::UNDEFINED) };
            self.null_blobs[b] = blob;
            self.fill_array(b as u32, cnt, &blob)?;
        }
        self.desc_ctx_reset();
        let s = self.make_sampler(None, false)?;
        self.heap_samplers.push(s);
        let blob = self.sampler_blob(s);
        let sz = blob.len();
        let mut all = Vec::with_capacity(2048 * sz);
        for _ in 0..2048 {
            all.extend_from_slice(&blob);
        }
        unsafe { std::ptr::copy_nonoverlapping(all.as_ptr(), self.stage.ptr, all.len()) };
        let (sb, db) = (self.stage.buf, self.dbuf1.buf);
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: all.len() as u64 }]) })?;
        Ok(())
    }

    fn one_shot_timed(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<(), String> {
        self.flush_held();
        self.drain_submits();
        let t0 = crate::tick::Tick::now();
        let r = self.d.one_shot(f);
        self.pf("wait: one_shot submit+idle (image init/upload)", t0);
        r
    }

    /// Records setup work (image init, uploads, GPU fills): live, into the setup command buffer
    /// that goes ahead of the next batch, with a full barrier between pieces; otherwise one
    /// submission, waited for, as before.
    fn record_setup(&mut self, f: impl FnOnce(&Dev, vk::CommandBuffer)) -> Result<(), String> {
        if !self.live {
            return self.one_shot_timed(|cb| f(&self.d, cb));
        }
        let t0 = crate::tick::Tick::now();
        let cb = match self.setup {
            Some(cb) => cb,
            None => {
                let ta = crate::tick::Tick::now();
                // A setup buffer the GPU is done with, reset with its command-stream memory kept
                // (cbpool.rs), else a new one.
                let cb = self.vk.alloc_real()?;
                self.pf("rec:  setup command buffer allocated and begun", ta);
                self.setup = Some(cb);
                self.setup_ops = 0;
                cb
            },
        };
        // Before the first piece: earlier batches (which may still sample the old contents) are
        // done with the images. Pieces write different images (a clear only goes to an image no
        // fill covers), so no barrier between them; the fills' phases have theirs (`take_setup`).
        if self.setup_ops == 0 {
            self.barrier_all(cb);
        }
        f(&self.d, cb);
        self.setup_ops += 1;
        self.pf("rec: setup work (image init/upload/fills)", t0);
        Ok(())
    }

    pub fn pf(&self, k: &'static str, t0: impl crate::tick::Stamp) {
        let (d, end) = t0.span();
        self.pf_span(k, d, Some(end), 1);
    }

    /// A profile count without time.
    pub fn pf_count(&self, k: &'static str) {
        self.pf_span(k, std::time::Duration::ZERO, None, 1);
    }

    pub fn pf_count_n(&self, k: &'static str, n: u64) {
        if n > 0 {
            self.pf_span(k, std::time::Duration::ZERO, None, n);
        }
    }

    /// Time from elsewhere (other threads, the GPU, a sum of pieces) under a label: counted in its total,
    /// no own time (it is not one span of this thread, so it cannot hold or be held by other labels).
    fn pf_add(&self, k: &'static str, d: std::time::Duration) {
        self.pf_span(k, d, None, 1);
    }

    /// `d` under label `k`; `end` (profile clock, `tick::Tick::ns`) when it is one span of this thread
    /// that just ended; its own time is `lat::own_time`.
    fn pf_span(&self, k: &'static str, d: std::time::Duration, end: Option<u64>, n: u64) {
        let own = end.map_or(std::time::Duration::ZERO, |end| crate::lat::own_time(&mut self.prof_open.borrow_mut(), end, d));
        let mut p = self.prof.borrow_mut();
        // Few labels (about 80): a linear scan by address beats hashing the text; a hit moves one
        // place forward, so the per-op labels end up first.
        match p.iter().position(|e| std::ptr::eq(e.k, k)) {
            Some(i) => {
                let e = &mut p[i];
                e.t += d;
                e.n += n;
                e.own += own;
                if i > 0 {
                    p.swap(i, i - 1);
                }
            }
            None => p.push(crate::lat::Label { k, t: d, n, own }),
        }
    }

    /// GPU timestamp at a command buffer's start or end (pairs: start, end).
    fn ts(&mut self, cb: vk::CommandBuffer) {
        if self.ts_n < TS_CAP {
            unsafe { self.vk.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.ts_pool, self.ts_n) };
            self.ts_n += 1;
        }
    }

    /// Op-class timeline mark: the GPU time until the next mark in the same command buffer counts for `label`.
    fn mark(&mut self, cb: vk::CommandBuffer, label: &'static str) {
        let n = self.marks.len() as u32;
        if n < MK_CAP && self.marks_on {
            let t = self.prof_tags.tag(label);
            self.mark_tags.push((self.rec.cur_pipeline, t.0, t.1));
            unsafe { self.vk.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.mk_pool, n) };
            self.marks.push((n, label, self.cb_gen));
        }
    }

    /// Sum of the GPU time between each start/end timestamp pair, in seconds (after `finish`).
    pub fn gpu_seconds(&self) -> Option<f64> {
        let n = self.ts_n as usize & !1;
        if n == 0 {
            return None;
        }
        let mut r = vec![0u64; n];
        unsafe { self.d.dev.get_query_pool_results(self.ts_pool, 0, &mut r, vk::QueryResultFlags::TYPE_64) }.ok()?;
        let period = unsafe { self.d.instance.get_physical_device_properties(self.d.phys) }.limits.timestamp_period as f64;
        Some(r.chunks_exact(2).map(|p| p[1].saturating_sub(p[0]) as f64).sum::<f64>() * period * 1e-9)
    }

    /// Waits for every submitted batch (timeline semaphore).
    fn wait_gpu(&mut self) {
        if self.serial == 0 {
            return;
        }
        let t0 = crate::tick::Tick::now();
        self.wait_gpu_inner();
        self.pf("wait: wait_gpu (timeline)", t0);
    }

    fn wait_gpu_inner(&mut self) {
        self.flush_held();
        self.drain_submits();
        let sems = [self.timeline];
        let vals = [self.serial];
        let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
        if unsafe { self.d.dev.wait_semaphores(&info, u64::MAX) }.is_err() {
            self.lost = true;
        }
        self.retire();
    }

    /// Frees command buffers of finished batches.
    fn retire(&mut self) {
        let done = unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        self.lat_collect(done);
        self.fill_clock_collect(done);
        let mut keep = vec![];
        for (s, cbs) in std::mem::take(&mut self.inflight) {
            if s <= done {
                // Taped ones are the recording threads' (they reuse them, tape.rs). Setup buffers are
                // kept for the next setup work (cbpool.rs).
                self.vk.ledger.free(&self.d.dev, self.d.pool, &cbs, done);
            } else {
                keep.push((s, cbs));
            }
        }
        self.inflight = keep;
        self.cb_notes();
        self.trim_pool();
        let mut keep = vec![];
        for (s, bufs) in std::mem::take(&mut self.inflight_temps) {
            if s <= done {
                for b in bufs {
                    self.d.free_buf(b);
                }
            } else {
                keep.push((s, bufs));
            }
        }
        self.inflight_temps = keep;
        if let Some((_, r)) = self.fill_ring.as_mut() {
            r.retire(done);
        }
        self.exact.retire(done);
        if let Some((_, r)) = self.run_ring.as_mut() {
            r.retire(done);
        }
        if let Some((_, r)) = self.upload_ring.as_mut() {
            r.retire(done);
        }
        if self.retired.iter().any(|r| r.0 <= done) {
            // In place, so the list keeps its capacity: a partition into two new Vecs was a fresh
            // allocation per retire, 10 % of the renderer's minor faults (streaming.md, hand-off 4).
            let passed: Vec<_> = self.retired.extract_if(.., |r| r.0 <= done).collect();
            for (_, views, img) in passed {
                unsafe {
                    for v in views {
                        self.d.dev.destroy_image_view(v, None);
                    }
                    if let Some(i) = img {
                        self.d.dev.destroy_image(i.image, None);
                        self.d.dev.free_memory(i.mem, None);
                        if let Some(p) = self.arena_of.remove(&i.image) {
                            self.arena.free(p);
                        }
                        self.life.image_freed(i.image);
                    }
                }
            }
        }
    }

    /// Before an op: applies queued descriptor/stride writes in command order (staging copy + barriers),
    /// or a global barrier when only a previous op's writes are the hazard.
    /// Returns the command buffer to record the op into (precise mode may start a new epoch).
    fn pre_op(&mut self, cb: vk::CommandBuffer, class: &'static str) -> vk::CommandBuffer {
        // An indirect op leaves the pass to the draw or dispatch it issues when its clamp runs
        // out of line (precise: the epoch's prologue).
        let keeps = class == "op: draw" || (self.precise && class == INDIRECT_CLASS);
        if self.pass_open.is_some() && (!keeps || !self.same_pass()) {
            self.end_pass(cb);
        }
        self.mark(cb, "sync: barriers + descriptor copies");
        let cb = if self.precise { self.pre_op_precise(cb, class) } else { self.pre_op_inner(cb); cb };
        // Copies of unaligned views the op reads, after the descriptor writes and barriers above.
        self.exact_copy_due(cb);
        self.mark(cb, class);
        self.pf_count("rec: pre_op (descriptor staging; count only)");
        cb
    }

    fn same_pass(&self) -> bool {
        self.pass_open.as_ref().is_some_and(|(t, d, _)| *t == self.rec.targets && *d == self.rec.depth_target)
    }

    fn end_pass(&mut self, cb: vk::CommandBuffer) {
        if self.pass_open.take().is_some() {
            unsafe { self.vk.cmd_end_rendering(cb) };
        }
    }

    fn pre_op_inner(&mut self, cb: vk::CommandBuffer) {
        if self.pending.is_empty() {
            if self.dirty {
                self.barrier_all(cb);
                self.dirty = false;
            }
            return;
        }
        let total: u64 = self.pending.iter().map(|w| u64::from(w.len)).sum();
        if self.stage_head + total > STAGE_SIZE {
            self.note("descriptor staging ring overflow (writes dropped)", || format!("{total} bytes"));
            self.pending.clear();
            return;
        }
        let mut by_buf: HashMap<vk::Buffer, Vec<vk::BufferCopy>> = HashMap::new();
        for w in std::mem::take(&mut self.pending) {
            let at = self.stage_head;
            unsafe { std::ptr::copy_nonoverlapping(w.data.as_ptr(), self.stage.ptr.add(at as usize), w.len as usize) };
            self.stage_head += u64::from(w.len);
            let v = by_buf.entry(w.buf).or_default();
            match v.last_mut() {
                Some(l) if l.src_offset + l.size == at && l.dst_offset + l.size == w.off => l.size += u64::from(w.len),
                _ => v.push(vk::BufferCopy { src_offset: at, dst_offset: w.off, size: u64::from(w.len) }),
            }
        }
        unsafe {
            let pre = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
            self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&pre));
            for (buf, regions) in by_buf {
                self.vk.cmd_copy_buffer(cb, self.stage.buf, buf, &regions);
            }
            let post = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT)];
            self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&post));
        }
        self.dirty = false;
    }

    /// Binds pipeline and descriptor buffers, skipping what this command buffer already has bound.
    fn bind_cached(&mut self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
        let i = usize::from(bp == vk::PipelineBindPoint::COMPUTE);
        if self.bound.0 != cb {
            self.bound = (cb, [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]);
            self.rec.list_state.set.cb = vk::CommandBuffer::null();
        }
        unsafe {
            if self.bound.1[i] != pipeline {
                self.vk.cmd_bind_pipeline(cb, bp, pipeline);
                self.bound.1[i] = pipeline;
            }
        }
        if self.bound.2[i] != layout {
            self.bind_descriptors(cb, bp, layout);
            self.bound.2[i] = layout;
        } else if !self.vk.desc.has(cb, i) {
            // The cache says bound, the command buffer has no bind (desccheck.rs `Bound`): RADV would
            // run the shader with whatever set pointer its user SGPR held. Counted; bound now.
            // Our own cache disagreeing with the command buffer: a rule-32c invariant error.
            umem::loud::invariant("title draw/dispatch without descriptor buffers bound in its command buffer", || format!("vkback: {cb:?} bind point {i} pipeline {:#x}", self.rec.cur_pipeline));
            self.note("title draw/dispatch without descriptor buffers bound in its command buffer (bound now)", || format!("{cb:?} bind point {i}"));
            self.bind_descriptors(cb, bp, layout);
        }
    }

    fn bind_descriptors(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout) {
        // Both descriptor buffers, sets 0 and 1 at their starts, set 2's embedded samplers (tape.rs `Op::BindDescriptors`).
        unsafe { self.vk.bind_descriptor_buffers(cb, bp, layout, [self.dbuf0.addr, self.dbuf1.addr]) };
    }

    /// Title memory `[addr, addr + len)` as one GPU range (`TitleMemory::locate_span`). When the range runs past the
    /// run of its buffer object, the bytes past the run are not the title's next bytes: counted as `what` (rule 5).
    /// The caller must then bind or use at most `remaining` bytes, or refuse the operation; a caller that reads by
    /// raw device address past the run reads another object's bytes (spans review #8, #9).
    fn span(&mut self, addr: u64, len: u64, what: &'static str) -> Option<umem::GpuLocation> {
        let l = self.tm.as_ref().and_then(|t| t.locate_span(addr, len))?;
        if l.remaining < len {
            self.note(what, || format!("{addr:#x}+{len:#x} run {:#x}", l.remaining));
        }
        Some(l)
    }

    /// A placed footprint's bytes as one GPU range (`span`): from its first byte to the last row's last byte (the
    /// last row has no padding to the pitch). `None`, counted, when it is not committed (`uncommitted`) or when its
    /// run ends before the footprint does (`what`).
    #[allow(clippy::too_many_arguments)]
    fn footprint_span(&mut self, addr: u64, format: u32, width: u32, height: u32, depth: u32, row_pitch: u32, what: &'static str, uncommitted: &'static str) -> Option<umem::GpuLocation> {
        let len = copysub::footprint_len(format, width, height, depth, row_pitch);
        let Some(l) = self.span(addr, len, what) else {
            self.note(uncommitted, || format!("{addr:#x}"));
            return None;
        };
        (l.remaining >= len).then_some(l)
    }

    // ---- images ------------------------------------------------------------------

    pub fn set_texture_provider(&mut self, p: TexProvider) {
        self.tex = Some(p);
    }

    /// Records the prepared fills into the setup work at once (a full fill ring flushes the setup
    /// work, which must then hold every fill prepared so far) and hands their buffers to it.
    fn record_fills(&mut self, work: &mut Vec<FillWork>, temps: &mut Vec<Buf>) {
        let w = std::mem::take(work);
        if let Err(e) = self.gpu_fill_submit(w) {
            self.note("texture fill on the GPU failed", || e);
        }
        for t in std::mem::take(temps) {
            self.release_temp(t);
        }
    }

    /// A temporary buffer the recorded setup work reads: freed with the setup's batch (live), or
    /// now (the setup was submitted and waited for).
    fn release_temp(&mut self, b: Buf) {
        if self.live && self.setup.is_some() {
            self.setup_temps.push(b);
        } else if self.live {
            // The job that reads it was sent already (a full job flushes itself): with its serial.
            self.inflight_temps.push((self.serial, vec![b]));
        } else {
            self.d.free_buf(b);
        }
    }

    /// Fallback: the object's host.bin record (footprint layout).
    fn upload_host(&mut self, id: u64, img: &Img) -> Result<(), String> {
        let Some(t) = self.host.textures.iter().find(|t| t.resource == id && t.which == 0) else { return Ok(()) };
        let mut data = hostbin::read_data(&self.host_path, self.host.packed, t).map_err(|e| e.to_string())?;
        // Test hook: VKB_FILL=0xRES=value replaces an R32_FLOAT texture's contents with a constant ramp.
        if let Ok(f) = crate::envc!("VKB_FILL")
            && let Some((r, v)) = f.split_once('=')
            && u64::from_str_radix(r.trim_start_matches("0x"), 16) == Ok(id) && img.bpp == 4
        {
            let v: f32 = v.parse().unwrap_or(0.5);
            let w = img.desc.width as usize;
            for (i, c) in data.chunks_exact_mut(4).enumerate() {
                c.copy_from_slice(&(v * (1.0 + (i % w) as f32 / w as f32) / 2.0).to_le_bytes());
            }
        }
        let st = self.d.buffer(data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), st.ptr, data.len()) };
        let mut regions = vec![];
        let mut unmapped = None;
        for (k, fp) in t.footprints.iter().enumerate() {
            let (mip, layer) = (k as u32 % img.mips, k as u32 / img.mips);
            let Some((_, bpp)) = fmt::dxgi(fp.format, img.depth) else {
                unmapped = Some(fp.format);
                continue;
            };
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(fp.offset)
                    .buffer_row_length(if fmt::is_bc(img.fmt) { fp.row_pitch / bpp * 4 } else { fp.row_pitch / bpp })
                    .buffer_image_height(fp.height)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect_of(img.fmt, false)).mip_level(mip).base_array_layer(layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: fp.width, height: fp.height, depth: fp.depth }),
            );
        }
        if let Some(f) = unmapped {
            self.fail("host.bin footprint format unmapped", || format!("{f}"));
        }
        let (sb, image) = (st.buf, img.image);
        let r = self.record_setup(|d, cb| unsafe {
            d.dev.cmd_copy_buffer_to_image(cb, sb, image, vk::ImageLayout::GENERAL, &regions);
        });
        self.release_temp(st);
        r
    }

    /// Reads a texture's mip 0 (all layers/slices), tightly packed.
    /// Standalone check: dispatch one compute shader (by `ShaderIdx`) with every descriptor null/dummy and zero push data.
    pub fn test_dispatch(&mut self, shader: u32, groups: (u32, u32, u32)) -> Result<f64, String> {
        let info = PipelineInfo { shaders: vec![("compute".to_owned(), shader)], graphics: None, graphics_bad: false };
        self.pipelines.insert(1, info);
        self.rec.cur_pipeline = 1;
        self.batch = true;
        unsafe {
            let cb = self.d.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.d.pool).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
            self.d.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
            self.cb = Some(cb);
            self.dispatch_call(Some(groups), None);
            self.cb = None;
            self.d.dev.end_command_buffer(cb).map_err(|e| e.to_string())?;
            let t = crate::tick::Tick::now();
            let cbs = [cb];
            self.d.submit(&cbs, None, vk::Fence::null()).map_err(|e| e.to_string())?;
            self.d.dev.queue_wait_idle(self.d.queue).map_err(|e| e.to_string())?;
            Ok(t.elapsed().as_secs_f64() * 1e3)
        }
    }

    /// Waits for all submitted work.
    pub fn finish(&mut self) {
        self.wait_gpu();
    }

    /// Pages of the VKB_DIFFBUF region that changed since the first list began.
    pub fn diff_report(&self) {
        let Some((a, v)) = &self.snap else { return };
        let mut ranges: Vec<(u64, u64)> = vec![];
        for i in 0..v.len() / 4096 {
            let mut cur = [0u8; 4096];
            unsafe { std::ptr::copy_nonoverlapping((*a as usize + i * 4096) as *const u8, cur.as_mut_ptr(), 4096) };
            if cur[..] != v[i * 4096..(i + 1) * 4096] {
                let p = a + i as u64 * 4096;
                match ranges.last_mut() {
                    Some(l) if l.1 == p => l.1 = p + 4096,
                    _ => ranges.push((p, p + 4096)),
                }
            }
        }
        let total: u64 = ranges.iter().map(|r| r.1 - r.0).sum();
        println!("diff of {:#x}+{:#x}: {} KiB changed in {} ranges", a, v.len(), total >> 10, ranges.len());
        for r in ranges.iter().take(400) {
            println!("  changed {:#x}..{:#x} (+{:#x})", r.0, r.1, r.0 - a);
        }
    }

    pub fn applied_bytes(&self) -> u64 {
        self.tm.as_ref().map_or(0, |t| t.applied_bytes)
    }

    // ---- descriptors ----------------------------------------------------------------

    /// The image behind a texture resource (live present): image, width, height, format.
    pub fn image_of(&self, id: u64) -> Option<(vk::Image, u32, u32, vk::Format)> {
        self.images.get(&id).map(|i| (i.image, i.desc.width as u32, i.desc.height, i.fmt))
    }

    pub fn pipelines_built(&self) -> usize {
        self.built.len()
    }

    /// Live standalone: the timeline serial of the last submit (what a queue signal waits for).
    pub fn submitted_serial(&self) -> u64 {
        self.serial
    }

    /// Latency trace: the timestamp query pool (`VKB_LAT`).
    pub fn lat_init(&mut self) {
        if !lat::on() || self.lat_pool != vk::QueryPool::null() {
            return;
        }
        unsafe {
            if let Ok(p) = self.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(LAT_QUERIES), None) {
                self.lat_pool = p;
            }
            let props = self.d.instance.get_physical_device_properties(self.d.phys);
            lat::ev("period_ps", (props.limits.timestamp_period * 1000.0) as u64, 0);
        }
    }

    /// Latency trace: GPU start/end of the merged submissions the timeline has passed.
    fn lat_collect(&mut self, done: u64) {
        if self.lat_pool == vk::QueryPool::null() {
            return;
        }
        let mut pend = self.lat_pending.borrow_mut();
        let mut free = vec![];
        pend.retain(|&(serial, q, two)| {
            if serial > done {
                return true;
            }
            let mut r = [0u64; 2];
            if unsafe { self.d.dev.get_query_pool_results(self.lat_pool, q, &mut r, vk::QueryResultFlags::TYPE_64) }.is_ok() {
                lat::ev("gpu", serial, r[0]);
                lat::ev("gpuend", serial, r[1]);
            }
            free.extend(two);
            false
        });
        drop(pend);
        if !free.is_empty() {
            self.vk.ledger.free(&self.d.dev, self.d.pool, &free, done);
        }
    }

    /// Whether a held submission failed (the device is lost); taken.
    pub fn held_failed(&mut self) -> bool {
        if self.submitter.as_ref().is_some_and(|sub| umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).failed) {
            self.held_failed.set(true);
        }
        if self.held_failed.take() {
            self.note("submit failed (device lost?)", || "merged submission".into());
            self.lost = true;
        }
        self.lost
    }

    /// Live: moves the descriptor buffers and the stride table to host-visible VRAM and writes
    /// them from the CPU from now on (`direct`). Their contents so far are copied over. Off with
    /// Not when precise sync is off (the staged path then serves) or BAR memory is not there.
    /// Why direct writes are safe: learnings vkback-live-cpu.md (vkd3d-proton's heaps, D3D12's
    /// rule that descriptors in use stay unchanged).
    pub fn use_direct_descriptors(&mut self) {
        if !self.precise || self.direct {
            return;
        }
        let made = (|| -> Result<(Buf, Buf, Buf), String> {
            let u0 = vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
            let u1 = vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
            let us = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
            let st = self.strides.as_ref().ok_or("no stride table")?;
            Ok((self.d.buffer_bar(self.dbuf0.size, u0)?, self.d.buffer_bar(self.dbuf1.size, u1)?, self.d.buffer_bar(st.size, us)?))
        })();
        let (b0, b1, bs) = match made {
            Ok(x) => x,
            Err(e) => {
                self.note("direct descriptors unavailable (staged writes stay)", || e);
                return;
            }
        };
        self.wait_gpu();
        let st = self.strides.as_ref().unwrap().buf;
        let pairs = [(self.dbuf0.buf, b0.buf, self.dbuf0.size), (self.dbuf1.buf, b1.buf, self.dbuf1.size), (st, bs.buf, bs.size)];
        let r = self.d.one_shot(|cb| unsafe {
            for (src, dst, size) in pairs {
                self.vk.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size }]);
            }
        });
        if let Err(e) = r {
            self.note("direct descriptors unavailable (staged writes stay)", || e);
            for b in [b0, b1, bs] {
                self.d.free_buf(b);
            }
            return;
        }
        let canary = if desccheck::sentinel_on() {
            self.sentinel_prepare().map_err(|e| self.note("dbuf0 sentinel not made", || e)).ok()
        } else {
            None
        };
        let old0 = std::mem::replace(&mut self.dbuf0, b0);
        let old1 = std::mem::replace(&mut self.dbuf1, b1);
        let olds = self.strides.replace(bs).unwrap();
        desccheck::set_bases(self.dbuf0.addr, self.dbuf1.addr);
        // Staged writes not flushed yet name the old buffers, which go now: they land in the new
        // ones (host-visible), in queue order. Without this they were copied into freed buffers at
        // the next op (a RADV segfault in vkCmdCopyBuffer, flatimpl 2026-11-29: the views over title
        // memory are written at setup, before this switch) and were missing from the new heap.
        for w in std::mem::take(&mut self.pending) {
            let ptr = if w.buf == old0.buf {
                self.dbuf0.ptr
            } else if w.buf == old1.buf {
                self.dbuf1.ptr
            } else if w.buf == olds.buf {
                self.strides.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr)
            } else {
                std::ptr::null_mut()
            };
            if ptr.is_null() {
                self.fail("staged descriptor write to a buffer the direct switch does not know (dropped)", || format!("+{:#x} len {}", w.off, w.len));
                continue;
            }
            // SAFETY: the new buffers are host-mapped and as large as the old ones; the GPU is idle
            // (`wait_gpu` above) and no command names them yet.
            unsafe { std::ptr::copy_nonoverlapping(w.data.as_ptr(), ptr.add(w.off as usize), w.len as usize) };
        }
        match canary {
            Some(c) => {
                self.sentinel = Some((old0, c));
                self.d.free_buf(old1);
                self.d.free_buf(olds);
            }
            None => {
                for b in [old0, old1, olds] {
                    self.d.free_buf(b);
                }
            }
        }
        self.direct = true;
        self.desc_ctx_reset();
    }

    /// The CPU time profile (`pf`) so far by label: (seconds, count).
    /// The CPU time profile as it stands (a copy of the label list, no merging: `lat::prof_delta` compares two).
    pub fn prof_snap(&self) -> crate::lat::Snap {
        self.prof.borrow().clone()
    }

    pub fn prof_map(&self) -> BTreeMap<&'static str, (f64, u64)> {
        let mut m: BTreeMap<&'static str, (f64, u64)> = BTreeMap::new();
        for l in self.prof.borrow().iter() {
            let e = m.entry(l.k).or_insert((0.0, 0));
            e.0 += l.t.as_secs_f64();
            e.1 += l.n;
        }
        m
    }

    /// The CPU time profile (`pf`) so far, largest first, and resets it.
    pub fn prof_report(&self) -> String {
        let mut v: Vec<(&'static str, (f64, u64))> = self.prof_map().into_iter().collect();
        self.submit_thread_prof(&mut v);
        v.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap());
        self.prof.borrow_mut().clear();
        // The 24 costliest timed labels, then every count-only one (`pf_count`: no time to sort by).
        v.iter().filter(|(_, (t, _))| *t > 0.0).take(24).chain(v.iter().filter(|(_, (t, _))| *t == 0.0)).map(|(k, (t, n))| format!("{k} {:.0} ms/{n}", t * 1e3)).collect::<Vec<_>>().join("; ")
    }

    /// Live debugging: every op submitted and waited for alone, with pipeline statistics per draw.
    pub fn debug_ops(&mut self, on: bool) {
        self.batch = !on;
        self.qstats = on && self.qpool != vk::QueryPool::null();
    }

    /// A pipeline's graphics state and shaders, for the live trace.
    pub fn pipeline_desc(&self, id: u64) -> String {
        match self.pipelines.get(&id) {
            Some(p) => {
                let shaders: Vec<String> = p.shaders.iter().map(|(s, i)| format!("{s}:{}", self.cfg.shaders.get(*i as usize).map_or("?", |x| x.1.as_str()))).collect();
                let g = p.graphics.as_deref().map(|g| format!("inputs {:?} cull {} ccw {} depth {} rt {:?} blend0 {:?} clip {}", g.inputs, g.cull_mode, g.front_ccw, g.depth_enable, &g.rt_formats[..g.rt_count as usize], g.blend[0], g.depth_clip));
                format!("{shaders:?} {g:?}")
            }
            None => "unknown".into(),
        }
    }

    /// The resource a target handle resolved to, its image size and format (live trace).
    /// Diagnostics (live trace frame): every render target, depth or UAV texture (2D, one sample,
    /// not depth), mip 0 layer 0 read back after the GPU is idle: id, size, format, the share of
    /// sampled texels that are non-zero, and for 16-bit float formats the largest finite value and
    /// the NaN/Inf count. Finds the first stage of a frame whose outputs are empty.
    pub fn target_census(&mut self) -> Vec<String> {
        self.wait_gpu();
        let ids: Vec<u64> = self.images.iter().filter(|(_, i)| i.desc.flags & 7 != 0 && i.desc.dimension == 3 && i.desc.samples <= 1 && !i.depth).map(|(&id, _)| id).collect();
        let mut out = vec![];
        for id in ids {
            let Some(i) = self.images.get(&id) else { continue };
            let (img, w, h, fmt, bpp) = (i.image, i.desc.width as u32, i.desc.height.max(1), i.fmt, i.bpp.max(1));
            let bytes = u64::from(w) * u64::from(h) * u64::from(bpp);
            if bytes == 0 || bytes > (256 << 20) {
                continue;
            }
            let Ok(buf) = self.d.buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST, true) else { continue };
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            let r = self.d.one_shot(|cb| unsafe {
                let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
                self.vk.cmd_copy_image_to_buffer(cb, img, vk::ImageLayout::GENERAL, buf.buf, &[region]);
            });
            if r.is_ok() {
                let data = unsafe { std::slice::from_raw_parts(buf.ptr, bytes as usize) };
                let texels = (bytes / u64::from(bpp)) as usize;
                let step = (texels / 20000).max(1);
                let (mut nz, mut n, mut maxf, mut bad) = (0usize, 0usize, 0f32, 0usize);
                let half = matches!(fmt, vk::Format::R16G16B16A16_SFLOAT | vk::Format::R16G16_SFLOAT | vk::Format::R16_SFLOAT);
                let single = matches!(fmt, vk::Format::R32_SFLOAT | vk::Format::R32G32_SFLOAT | vk::Format::R32G32B32A32_SFLOAT);
                let (mut minf, mut maxs) = (f32::INFINITY, f32::NEG_INFINITY);
                for t in (0..texels).step_by(step) {
                    let px = &data[t * bpp as usize..(t + 1) * bpp as usize];
                    n += 1;
                    if px.iter().any(|&b| b != 0) {
                        nz += 1;
                    }
                    if single {
                        for c in px.chunks_exact(4) {
                            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            if v.is_finite() { minf = minf.min(v); maxs = maxs.max(v); } else { bad += 1; }
                        }
                    }
                    if half {
                        for c in px.chunks_exact(2) {
                            let v = half_to_f32(u16::from_le_bytes([c[0], c[1]]));
                            if v.is_finite() { maxf = maxf.max(v.abs()); } else { bad += 1; }
                        }
                    }
                }
                let flags = i.desc.flags & 7;
                out.push(format!("{id:#x} {w}x{h} {fmt:?} flags {flags} non-zero {:.1}%{}", 100.0 * nz as f64 / n.max(1) as f64, if half { format!(" max {maxf:.3} nan/inf {bad}") } else if single { format!(" min {minf} max {maxs} nan/inf {bad}") } else { String::new() }));
            }
            self.d.free_buf(buf);
        }
        out.sort();
        out
    }

    pub fn image_info(&self, id: u64) -> Option<(u32, u32, vk::Format)> {
        self.images.get(&id).map(|i| (i.desc.width as u32, i.desc.height, i.fmt))
    }

    /// Live standalone: the timeline semaphore the submits signal.
    pub fn timeline(&self) -> vk::Semaphore {
        self.timeline
    }

    /// Live: victory-gpu's decisions for pipeline `id` (`Call::PipelineBuilder`).
    pub fn set_builder(&mut self, id: u64, builder: bool) {
        if builder {
            self.builders.insert(id);
        } else {
            self.builders.remove(&id);
        }
    }

    /// After a lost device: frees what recording holds (ended and in-flight command buffers,
    /// setup work and its buffers); nothing runs on this device any more.
    pub fn release_after_loss(&mut self) {
        // An open clamp prologue is in `ended` already.
        self.clamp_pro = None;
        let (dev, pool) = (&self.d.dev, self.d.pool);
        self.vk.ledger.free_lost(dev, pool, &std::mem::take(&mut self.ended));
        if let Some(cb) = self.cb.take() {
            self.vk.ledger.free_lost(dev, pool, &[cb]);
        }
        self.vk.store.clear();
        self.vk.pending.borrow_mut().clear();
        if let Some(cb) = self.setup.take() {
            self.vk.ledger.free_lost(dev, pool, &[cb]);
        }
        for (_, cbs) in std::mem::take(&mut self.inflight) {
            self.vk.ledger.free_lost(dev, pool, &cbs);
        }
        for b in std::mem::take(&mut self.setup_temps) {
            self.d.free_buf(b);
        }
        for (_, bufs) in std::mem::take(&mut self.inflight_temps) {
            for b in bufs {
                self.d.free_buf(b);
            }
        }
    }

    /// Live: the last serial the GPU has completed (the timeline's value).
    pub fn completed_serial(&self) -> u64 {
        unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0)
    }

    /// Live: forget per-list bookkeeping that would grow without end.
    pub fn trim(&mut self) {
        self.status.clear();
        self.touched.clear();
    }

    /// Live: whether `id` is a texture filled from title memory that only slots keep alive (not a
    /// render target, depth or UAV texture, nothing the GPU wrote, not bound in place).
    fn evictable(&self, id: u64) -> bool {
        self.live && self.tex_filled(id) && self.images.get(&id).is_some_and(|i| i.desc.flags & 7 == 0)
    }

    /// A copy read `id`: idle from now on, not since its last slot went.
    fn used_now(&mut self, id: u64) {
        // Row 5 parity question: a partly filled texture used as a copy's source (data, not only sampled).
        self.life.partial_copied += u64::from(self.texw.is_partial(id));
        self.unnamed.touch(id, std::time::Instant::now(), self.frame_no);
    }

    /// Debug (VKB_MSDEBUG): a mesh shader that also stores every SV_Position component into a host-visible buffer
    /// at ((workgroup * 128 + vertex) * 4 + component), by device address constant.
    fn patch_mesh_debug(&mut self, spirv: &[u32], hash: &str) -> Result<Vec<u32>, String> {
        if self.msdebug.is_none() {
            let b = self.d.buffer(8192 * 128 * 28 + 8192 * 64, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
            unsafe { std::ptr::write_bytes(b.ptr, 0xFF, b.size as usize) };
            self.msdebug = Some(b);
        }
        let va = self.msdebug.as_ref().unwrap().addr;
        let dir = self.cfg.tools.scratch.join("msdebug");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let (inp, asm, out) = (dir.join(format!("{hash}.spv")), dir.join(format!("{hash}.spvasm")), dir.join(format!("{hash}.dbg.spv")));
        let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&inp, bytes).map_err(|e| e.to_string())?;
        let o = std::process::Command::new("spirv-dis").arg(&inp).arg("-o").arg(&asm).output().map_err(|e| e.to_string())?;
        if !o.status.success() {
            return Err("spirv-dis failed".into());
        }
        let text = std::fs::read_to_string(&asm).map_err(|e| e.to_string())?;
        let lines: Vec<&str> = text.lines().collect();
        let mut chains: std::collections::HashMap<String, (String, String)> = Default::default();
        let mut ichains: std::collections::HashMap<String, String> = Default::default();
        let mut ssbo_chains: std::collections::HashSet<String> = Default::default();
        let mut nloads = 0usize;
        let mut outl: Vec<String> = vec![];
        let mut k = 0;
        for l in &lines {
            outl.push((*l).to_owned());
            let t: Vec<&str> = l.split_whitespace().collect();
            if t.len() >= 5 && t[1] == "=" && t[2] == "OpAccessChain" && t[3] == "%_ptr_StorageBuffer_uint" {
                ssbo_chains.insert(t[0].to_owned());
            }
            if t.len() == 5 && t[1] == "=" && t[2] == "OpLoad" && t[3] == "%uint" && ssbo_chains.contains(t[4]) && nloads < 16 {
                let j = nloads;
                nloads += 1;
                k += 1;
                outl.push(format!("%aA{k} = OpAccessChain %_ptr_Input_uint %gl_WorkGroupID %uint_0"));
                outl.push(format!("%aB{k} = OpLoad %uint %aA{k}"));
                outl.push(format!("%aC{k} = OpIMul %uint %aB{k} %dbg_c16"));
                outl.push(format!("%aD{k} = OpIAdd %uint %aC{k} %dbg_j{j}"));
                outl.push(format!("%aG{k} = OpUConvert %ulong %aD{k}"));
                outl.push(format!("%aH{k} = OpIMul %ulong %aG{k} %dbg_l4"));
                outl.push(format!("%aI{k} = OpIAdd %ulong %dbg_abase %aH{k}"));
                outl.push(format!("%aJ{k} = OpConvertUToPtr %_ptr_PhysicalStorageBuffer_uint %aI{k}"));
                outl.push(format!("OpStore %aJ{k} {} Aligned 4", t[0]));
            }
            if t.len() >= 6 && t[1] == "=" && t[2] == "OpAccessChain" && t[4] == "%indices" {
                ichains.insert(t[0].to_owned(), t[5].to_owned());
            }
            if t.len() >= 7 && t[1] == "=" && t[2] == "OpAccessChain" && t[4] == "%SV_Position" {
                chains.insert(t[0].to_owned(), (t[5].to_owned(), t[6].to_owned()));
            }
            if t.len() == 3 && t[0] == "OpStore" {
                if let Some(v) = ichains.get(t[1]) {
                    k += 1;
                    for c in 0..3 {
                        outl.push(format!("%iA{k}_{c} = OpAccessChain %_ptr_Input_uint %gl_WorkGroupID %uint_0"));
                        outl.push(format!("%iB{k}_{c} = OpLoad %uint %iA{k}_{c}"));
                        outl.push(format!("%iC{k}_{c} = OpIMul %uint %iB{k}_{c} %uint_128"));
                        outl.push(format!("%iD{k}_{c} = OpIAdd %uint %iC{k}_{c} {v}"));
                        outl.push(format!("%iE{k}_{c} = OpIMul %uint %iD{k}_{c} %dbg_c3"));
                        outl.push(format!("%iF{k}_{c} = OpIAdd %uint %iE{k}_{c} %dbg_c{c}"));
                        outl.push(format!("%iG{k}_{c} = OpUConvert %ulong %iF{k}_{c}"));
                        outl.push(format!("%iH{k}_{c} = OpIMul %ulong %iG{k}_{c} %dbg_l4"));
                        outl.push(format!("%iI{k}_{c} = OpIAdd %ulong %dbg_ibase %iH{k}_{c}"));
                        outl.push(format!("%iJ{k}_{c} = OpConvertUToPtr %_ptr_PhysicalStorageBuffer_uint %iI{k}_{c}"));
                        outl.push(format!("%iK{k}_{c} = OpCompositeExtract %uint {} {c}", t[2]));
                        outl.push(format!("OpStore %iJ{k}_{c} %iK{k}_{c} Aligned 4"));
                    }
                }
                if let Some((v, c)) = chains.get(t[1]) {
                    k += 1;
                    let comp = c.trim_start_matches("%uint_");
                    outl.push(format!("%dbgA{k} = OpAccessChain %_ptr_Input_uint %gl_WorkGroupID %uint_0"));
                    outl.push(format!("%dbgB{k} = OpLoad %uint %dbgA{k}"));
                    outl.push(format!("%dbgC{k} = OpIMul %uint %dbgB{k} %uint_128"));
                    outl.push(format!("%dbgD{k} = OpIAdd %uint %dbgC{k} {v}"));
                    outl.push(format!("%dbgE{k} = OpIMul %uint %dbgD{k} %dbg_c4"));
                    outl.push(format!("%dbgF{k} = OpIAdd %uint %dbgE{k} %dbg_c{comp}"));
                    outl.push(format!("%dbgG{k} = OpUConvert %ulong %dbgF{k}"));
                    outl.push(format!("%dbgH{k} = OpIMul %ulong %dbgG{k} %dbg_l4"));
                    outl.push(format!("%dbgI{k} = OpIAdd %ulong %dbg_base %dbgH{k}"));
                    outl.push(format!("%dbgJ{k} = OpConvertUToPtr %_ptr_PhysicalStorageBuffer_float %dbgI{k}"));
                    outl.push(format!("OpStore %dbgJ{k} {} Aligned 4", t[2]));
                }
            }
        }
        if k == 0 {
            return Err("no SV_Position stores found".into());
        }
        let consts = [
            "%dbg_c4 = OpConstant %uint 4".to_owned(),
            "%dbg_c0 = OpConstant %uint 0".to_owned(),
            "%dbg_c1 = OpConstant %uint 1".to_owned(),
            "%dbg_c2 = OpConstant %uint 2".to_owned(),
            "%dbg_c3 = OpConstant %uint 3".to_owned(),
            "%dbg_l4 = OpConstant %ulong 4".to_owned(),
            format!("%dbg_base = OpConstant %ulong {va}"),
            format!("%dbg_ibase = OpConstant %ulong {}", va + 8192 * 128 * 16),
            format!("%dbg_abase = OpConstant %ulong {}", va + 8192 * 128 * 28),
            "%dbg_c16 = OpConstant %uint 16".to_owned(),
            "%_ptr_PhysicalStorageBuffer_uint = OpTypePointer PhysicalStorageBuffer %uint".to_owned(),
        ];
        let mut consts = consts.to_vec();
        // Types the patch needs that a shader may not declare (9 shaders in vk25 had no %ulong:
        // "Type for Constant must be a scalar"); declared ahead of the constants.
        let has = |l: &str| outl.iter().any(|x| x.trim() == l);
        if !has("%ulong = OpTypeInt 64 0") {
            consts.insert(0, "%ulong = OpTypeInt 64 0".to_owned());
            if !has("OpCapability Int64") {
                outl.insert(0, "OpCapability Int64".to_owned());
            }
        }
        if !outl.iter().any(|x| x.contains("%_ptr_PhysicalStorageBuffer_float = OpTypePointer")) {
            consts.push("%_ptr_PhysicalStorageBuffer_float = OpTypePointer PhysicalStorageBuffer %float".to_owned());
        }
        let at = outl.iter().position(|l| l.contains("= OpFunction")).ok_or("no function")?;
        for j in 0..16 {
            consts.push(format!("%dbg_j{j} = OpConstant %uint {j}"));
        }
        for (i, c) in consts.iter().enumerate() {
            outl.insert(at + i, c.clone());
        }
        std::fs::write(&asm, outl.join("\n")).map_err(|e| e.to_string())?;
        let o = std::process::Command::new("spirv-as").arg("--target-env").arg("vulkan1.3").arg(&asm).arg("-o").arg(&out).output().map_err(|e| e.to_string())?;
        if !o.status.success() {
            return Err(format!("spirv-as: {}", String::from_utf8_lossy(&o.stderr)));
        }
        let b = std::fs::read(&out).map_err(|e| e.to_string())?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// Prints what the mesh shader wrote to SV_Position during the last mesh draw, and resets the buffer.
    fn msdebug_report(&mut self, label: &str) {
        let Some(b) = &self.msdebug else { return };
        let n = 8192 * 128;
        let w = unsafe { std::slice::from_raw_parts(b.ptr as *const u32, n * 4) };
        let (mut written, mut nan, mut wle0, mut outside, mut zout, mut ok) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut xmin, mut xmax, mut ymin, mut ymax, mut zmin, mut zmax, mut wmin, mut wmax) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN, f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        let mut first = None;
        for i in 0..n {
            let v = &w[i * 4..i * 4 + 4];
            if v[3] == 0xFFFF_FFFF {
                continue;
            }
            written += 1;
            let f: Vec<f32> = v.iter().map(|x| f32::from_bits(*x)).collect();
            if first.is_none() {
                first = Some(f.clone());
            }
            if f.iter().any(|x| !x.is_finite()) {
                nan += 1;
                continue;
            }
            if f[3] <= 0.0 {
                wle0 += 1;
                continue;
            }
            let (x, y, z) = (f[0] / f[3], f[1] / f[3], f[2] / f[3]);
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
            zmin = zmin.min(z);
            zmax = zmax.max(z);
            wmin = wmin.min(f[3]);
            wmax = wmax.max(f[3]);
            if x.abs() > 1.0 || y.abs() > 1.0 {
                outside += 1;
            } else if !(0.0..=1.0).contains(&z) {
                zout += 1;
            } else {
                ok += 1;
            }
        }
        // primitives: non-degenerate index triples whose three vertices are all finite with w > 0, and their screen area
        let idx = unsafe { std::slice::from_raw_parts((b.ptr as *const u32).add(n * 4), n * 3) };
        let (mut prims, mut degen, mut zero_area, mut cw, mut ccw, mut big) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let mut shown = 0;
        for g in 0..8192usize {
            if w[(g * 128) * 4 + 3] == 0xFFFF_FFFF && idx[g * 128 * 3] == 0xFFFF_FFFF {
                continue;
            }
            for p in 0..128usize {
                let t = &idx[(g * 128 + p) * 3..(g * 128 + p) * 3 + 3];
                if t[0] == 0xFFFF_FFFF {
                    continue;
                }
                prims += 1;
                if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                    degen += 1;
                    continue;
                }
                let v = |i: u32| {
                    let q = &w[(g * 128 + (i as usize).min(127)) * 4..(g * 128 + (i as usize).min(127)) * 4 + 4];
                    [f32::from_bits(q[0]), f32::from_bits(q[1]), f32::from_bits(q[2]), f32::from_bits(q[3])]
                };
                let (a, bq, c) = (v(t[0]), v(t[1]), v(t[2]));
                if a[3] <= 0.0 || bq[3] <= 0.0 || c[3] <= 0.0 || !a[3].is_finite() || !bq[3].is_finite() || !c[3].is_finite() {
                    if shown < 3 {
                        shown += 1;
                        eprintln!("[ms skipped prim] group {g} prim {p} idx {t:?} verts {a:?} {bq:?} {c:?}");
                    }
                    continue;
                }
                let (ax, ay, bx, by, cx, cy) = (a[0] / a[3], a[1] / a[3], bq[0] / bq[3], bq[1] / bq[3], c[0] / c[3], c[1] / c[3]);
                let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
                if shown < 12 {
                    shown += 1;
                    eprintln!("[ms prim] group {g} prim {p} idx {t:?} ndc ({ax:.4},{ay:.4}) ({bx:.4},{by:.4}) ({cx:.4},{cy:.4}) area {area:e}");
                }
                if area == 0.0 || area.is_nan() {
                    zero_area += 1;
                } else if area > 0.0 {
                    ccw += 1;
                } else {
                    cw += 1;
                }
                if area.abs() * 1.0e6 > 1.0 {
                    big += 1;
                }
            }
        }
        let aux = unsafe { std::slice::from_raw_parts((b.ptr as *const u32).add(n * 7), 8192 * 16) };
        let g0: Vec<String> = (0..16).map(|j| format!("{:x}", aux[j])).collect();
        let g1: Vec<String> = (0..16).map(|j| format!("{:x}", aux[16 + j])).collect();
        eprintln!("[ms loads] {label}: group0 {g0:?} group1 {g1:?}");
        eprintln!("[ms prims] {label}: written {prims}, degenerate indices {degen}, zero-area {zero_area}, ccw {ccw}, cw {cw}, area>1e-6 {big}");
        eprintln!("[ms pos] {label}: written {written}, nonfinite {nan}, w<=0 {wle0}, xy outside {outside}, z outside {zout}, inside {ok}; ndc x {xmin:.3}..{xmax:.3} y {ymin:.3}..{ymax:.3} z {zmin:.3}..{zmax:.3} w {wmin:.3}..{wmax:.3}; first {first:?}");
        unsafe { std::ptr::write_bytes(b.ptr, 0xFF, b.size as usize) };
        // (only the written prefix is cleared; groups are written from index 0 upwards)
    }

    fn build_pipeline(&mut self, id: u64) -> Result<(), pipewait::NotMade> {
        use pipewait::{Being, NotMade};
        if self.warm_started.remove(&id) {
            self.pf_count("warm: a draw's pipeline was started early (built or being made)");
        }
        if self.built.contains_key(&id) {
            return Ok(());
        }
        if self.hold.is_stuck(id) {
            // Given up before: not waited for again (pipewait.rs `stuck_draw`).
            return self.stuck_draw(id);
        }
        // A draw wants it: its key goes on the warm-up list for the next run.
        if let Some(k) = self.pipelines.get(&id).and_then(|info| warm::key(info, &self.cfg.shaders)) {
            self.warm_used(k);
        }
        self.store_used(id);
        self.hold_want(id);
        let t0 = crate::tick::Tick::now();
        let mut r = self.build_pipeline_inner(id, true);
        if r == Err(NotMade::Being(Being::AgainWithoutRect)) {
            // Refused with the rectangle geometry stage: made again without it, waited for too.
            r = self.build_pipeline_inner(id, true);
        }
        self.wait_over();
        self.pf("build: pipeline (translate lookup + vkCreate)", t0);
        // Only a wait given up (pipewait `STUCK`), or a job past it, leaves a pipeline being made
        // here: the draw is dropped and the pipeline is stuck from now on (`stuck_draw`).
        if let Err(NotMade::Being(_)) = r {
            self.gave_up(id);
        }
        r
    }

    /// Live: the warm-up list (`warm`), empty until the start read brings the store's pipelines
    /// (`warm_loaded`). None without a pipeline cache, as before.
    pub fn warm_init(&mut self) {
        self.warm = self.pcache_path.is_some().then(warm::Warm::default);
    }

    /// Live: the title created pipeline `id` (at the event, before its first use): started early
    /// if a draw used it in an earlier run.
    pub fn warm_title_created(&mut self, id: u64, info: &PipelineInfo) {
        let Some(w) = self.warm.as_mut() else { return };
        let Some(k) = warm::key(info, &self.cfg.shaders) else { return };
        if w.created(id, k, info) == Some(true) {
            self.warm_infos.insert(id, (k, info.clone()));
            w.pending.push(id);
        }
    }

    /// Live: the title released object `id`: a pipeline the warm-up started for it is let go.
    pub fn warm_gone(&mut self, id: u64) {
        let listed = self.warm_infos.remove(&id).is_some();
        if let Some(w) = self.warm.as_mut() {
            w.gone(id, listed);
        }
        if self.warm_inserted.remove(&id) {
            self.pipelines.remove(&id);
            self.making.remove(&id);
            self.warm_started.remove(&id);
            // (As create_object does with a replaced pipeline: the entry goes, the Vulkan pipeline
            // is not destroyed, recorded work may still use it.)
            self.built.remove(&id);
        }
    }

    /// Live, at each present: starts the pipelines the title created whose keys draws used in
    /// earlier runs, for up to 4 ms a present (starting one reads its translation's interface and
    /// makes its layout: 256 at once held a present for 150-410 ms, g31/g32), without waiting
    /// for them.
    fn warm_step(&mut self) {
        let Some(w) = self.warm.as_mut() else { return };
        let mut todo = std::mem::take(&mut w.pending);
        let mut keep = vec![];
        let began = crate::tick::Tick::now();
        for id in todo.drain(..) {
            if began.elapsed() > std::time::Duration::from_millis(4) {
                keep.push(id);
                continue;
            }
            if self.built.contains_key(&id) || self.making.contains_key(&id) || self.pipe_failed.contains_key(&id) {
                continue;
            }
            if !self.pipelines.contains_key(&id) {
                let Some((_, info)) = self.warm_infos.get(&id) else { continue };
                self.pipelines.insert(id, info.clone());
                self.warm_inserted.insert(id);
            }
            match self.build_pipeline_inner(id, false) {
                Ok(()) => {
                    self.warm_started.insert(id);
                    self.pf_count("warm: pipeline started early");
                }
                // Shaders or the rectangle geometry stage still being made: tried again at the
                // next present.
                Err(pipewait::NotMade::Being(b)) if b != pipewait::Being::Stuck => keep.push(id),
                Err(_) => self.pf_count("warm: pipeline could not be started early (made at its first draw)"),
            }
        }
        if let Some(w) = self.warm.as_mut() {
            w.pending.extend(keep);
        }
    }

    fn build_pipeline_inner(&mut self, id: u64, wait: bool) -> Result<(), pipewait::NotMade> {
        if let Some(e) = self.pipe_failed.get(&id) {
            return Err(pipewait::NotMade::Failed(e.clone()));
        }
        if self.making.contains_key(&id) {
            if !wait {
                return Ok(());
            }
            // Queued by the warm-up and still waiting for a worker: first in line now.
            if let Some(w) = self.workers.as_ref() {
                w.promote(id);
            }
            return self.wait_made(id);
        }
        let info = self.pipelines.get(&id).ok_or("pipeline object unknown")?.clone();
        // Live: shaders not translated yet are translated on background threads (translate-dir and
        // dxil-spirv are processes, 0.1-1 s each). A draw waits for them until they are done
        // (pipewait.rs: no drops): victory-gpu translates on the worker that makes the pipeline
        // (pipeline/host.rs:502-504 `s.translated()?` in `HostPipeline::new`) and `ready` drops past
        // `wait_budget` (pipeline/make.rs:352-401, 433-490); vkback does not drop (pipewait.rs).
        if self.live {
            while self.translations_pending(&info, wait)? {
                if !wait || !self.wait_translation("wait: shaders translating") {
                    return Err(pipewait::NotMade::Being(pipewait::Being::Translating));
                }
            }
        }
        let rect_gs = if self.rect_refused.contains(&id) { None } else { self.rect_stage(&info, wait)? };
        self.building = id;
        let mut trs = vec![];
        let mut stages = vec![];
        for (stage, idx) in &info.shaders {
            let (cstage, hash) = self.cfg.shaders[*idx as usize].clone();
            let t1 = crate::tick::Tick::now();
            // Live without the mesh debug patch: the interface only, from memory (no file is read
            // here); the maker reads the SPIR-V on its own thread (`pipejob::Code::Db`). An entry
            // a maker found unusable meanwhile is being made again: not ready.
            let in_place = self.live && crate::envc!("VKB_MSDEBUG").is_err();
            let tr = if in_place { self.cfg.tools.ready(&cstage, &hash).map(|t| (*t).clone()).ok_or(pipewait::NotMade::Being(pipewait::Being::Translating))? } else { self.cfg.tools.translate(&cstage, &hash).map_err(|e| format!("{stage} {hash}: {e}"))? };
            self.pf("build:  of which translate lookup (cache read)", t1);
            if let Some(why) = &tr.kept_per_lane {
                umem::loud::fail(
                    "pipeline with a program whose lane branches stayed per lane (lanes that skip them read old scalars, lane writes lost)",
                    || format!("vkback: {stage} {hash}: the wave-wide form was refused: {why}"),
                );
            }
            let st = match stage.as_str() {
                "compute" => vk::ShaderStageFlags::COMPUTE,
                "vertex" => vk::ShaderStageFlags::VERTEX,
                "pixel" => vk::ShaderStageFlags::FRAGMENT,
                "mesh" => vk::ShaderStageFlags::MESH_EXT,
                "amplification" | "task" => vk::ShaderStageFlags::TASK_EXT,
                o => return Err(format!("stage {o} not supported yet").into()),
            };
            let code = if in_place {
                pipejob::Code::Db(self.cfg.tools.clone(), cstage, hash.clone())
            } else {
                let mut code = tr.spirv.clone();
                // VKB_MSDEBUG=1 patches every mesh shader; a list of hash prefixes only those.
                let wanted = crate::envc!("VKB_MSDEBUG").is_ok_and(|v| v == "1" || v.split(',').any(|h| !h.is_empty() && hash.starts_with(h)));
                if st == vk::ShaderStageFlags::MESH_EXT && wanted {
                    match self.patch_mesh_debug(&tr.spirv, &hash) {
                        Ok(c) => code = c,
                        Err(e) => self.note("mesh debug patch failed", || e),
                    }
                }
                pipejob::Code::Words(code)
            };
            stages.push((st, code, tr.waves));
            trs.push(tr);
        }
        if let Some(gs) = &rect_gs {
            stages.push((vk::ShaderStageFlags::GEOMETRY, pipejob::Code::Shared(gs.clone()), None));
        }
        let (layout, set2_layout, samplers) = self.pipeline_layout(&trs)?;
        let gfx = info.graphics.as_deref().map(|g| {
            let (vbinds, vattrs) = self.vertex_input(g);
            self.last_vb_slots = listrec::VbSlots::from_iter(vbinds.iter().map(|b| b.binding));
            let (g, notes) = pipestate::host_state(g, self.d.depth_bounds, self.d.conservative);
            for (what, ex) in notes {
                self.note(what, || format!("pipeline {id:#x}: {ex}"));
            }
            pipejob::Gfx { g, vbinds, vattrs }
        });
        let part = PartPipe { vb_slots: std::mem::take(&mut self.last_vb_slots), vb_floats: std::mem::take(&mut self.last_vb_floats), rect_gs: rect_gs.is_some(), trs, layout, set2_layout, samplers };
        self.making_n += 1;
        let job = pipejob::Job { id, n: self.making_n, stages, layout, gfx };
        if self.live {
            // Live: made by the workers; a draw waits for it (`wait_made`, no drops).
            if self.workers.is_none() {
                // All the busy count made, the play count at work (pipewait `workers_busy`).
                self.workers = Some(pipejob::Workers::new(&self.d.dev, self.pcache, pipejob::busy_threads(), pipejob::play_threads()));
                self.hold_workers_made();
            }
            match self.workers.as_ref().unwrap().send(job, wait) {
                Ok(()) => {
                    self.pipe_stats.0 += 1;
                    self.making.insert(id, (self.making_n, part));
                    return if wait { self.wait_made(id) } else { Ok(()) };
                }
                Err(job) => {
                    // Made here, on the renderer: a stall like the waits (`overlay_tick`).
                    self.overlay_tick();
                    return self.pipe_made(id, pipejob::make(&self.d.dev, self.pcache, &job), part);
                }
            }
        }
        let r = pipejob::make(&self.d.dev, self.pcache, &job);
        self.pipe_made(id, r, part)
    }

    /// A pipeline is made (or failed): into `built`, or noted failed (not tried again).
    fn pipe_made(&mut self, id: u64, r: Result<vk::Pipeline, String>, part: PartPipe) -> Result<(), pipewait::NotMade> {
        match r {
            Ok(pipeline) => {
                let PartPipe { vb_slots, vb_floats, rect_gs, mut trs, layout, set2_layout, samplers } = part;
                for t in &mut trs {
                    t.spirv = Vec::new();
                }
                self.built.insert(id, Pipe { pipeline, vb_slots, vb_floats, rect_gs, trs: std::sync::Arc::new(trs), layout, set2_layout, samplers });
                Ok(())
            }
            Err(e) => {
                unsafe {
                    self.d.dev.destroy_pipeline_layout(part.layout, None);
                    self.d.dev.destroy_descriptor_set_layout(part.set2_layout, None);
                    for s in part.samplers {
                        self.d.dev.destroy_sampler(s, None);
                    }
                }
                if part.rect_gs {
                    // Made again without the geometry stage at its next draw (the rectangles then
                    // fall back, noted at the draw).
                    self.note("pipeline refused with the rectangle geometry stage (made again without it)", || format!("{id:#x}: {e}"));
                    self.rect_refused.insert(id);
                    return Err(pipewait::NotMade::Being(pipewait::Being::AgainWithoutRect));
                }
                if self.live {
                    self.pipe_failed.insert(id, e.clone());
                }
                Err(pipewait::NotMade::Failed(e))
            }
        }
    }

    /// Pipeline layout whose set 2 holds this pipeline's static samplers (s0..s8 as its shaders
    /// declare them; `layout::with_samplers`).
    fn pipeline_layout(&mut self, trs: &[Translated]) -> Result<(vk::PipelineLayout, vk::DescriptorSetLayout, Vec<vk::Sampler>), String> {
        let mut descs: [Option<shader::SamplerDesc>; 9] = [None; 9];
        let n = layout::sampler_slots(trs.iter().map(|t| t.static_samplers));
        for tr in trs {
            for (i, q) in tr.samplers.iter().enumerate().take(n) { descs[i].get_or_insert(*q); }
        }
        layout::with_samplers(&self.d, self.set_layouts, &descs[..n])
    }

    /// A D3D12 sampler (static description or heap sampler) as a Vulkan sampler (`layout::sampler`).
    fn make_sampler(&self, q: Option<&shader::SamplerDesc>, border_enum: bool) -> Result<vk::Sampler, String> {
        let _ = border_enum;
        layout::sampler(&self.d, q)
    }

    /// The pipeline's input layout as Vulkan bindings (one per slot, stride set at draw time) and
    /// attributes (location = the vertex shader's input register, from its container's signature).
    fn vertex_input(&mut self, g: &frame::gfx::GraphicsState) -> (Vec<vk::VertexInputBindingDescription>, Vec<vk::VertexInputAttributeDescription>) {
        let (mut binds, mut attrs) = (vec![], vec![]);
        if g.inputs.is_empty() {
            return (binds, attrs);
        }
        let Some(sig) = self.vs_signature() else {
            self.fail("vertex inputs without a vertex shader signature", || format!("{} elements", g.inputs.len()));
            return (binds, attrs);
        };
        let mut next_offset = [0u32; 16];
        for e in &g.inputs {
            let slot = e.slot.min(15);
            if e.slot > 15 {
                // D3D12 has 32 input slots; our bindings stop at 16, so this element reads slot 15's buffer (rule 32).
                self.fail("vertex input slot over 15 (reads slot 15's buffer)", || format!("slot {} format {} semantic index {:?}", e.slot, e.format, e));
            }
            let Some((f, bpp)) = fmt::dxgi(e.format, false) else {
                self.fail("vertex input format unmapped", || format!("{} {}", e.name, e.format));
                continue;
            };
            let offset = if e.offset == u32::MAX { next_offset[slot as usize] } else { e.offset };
            next_offset[slot as usize] = offset + bpp;
            let Some(&(_, _, reg, _)) = sig.iter().find(|(n, i, _, sv)| n.eq_ignore_ascii_case(&e.name) && *i == e.semantic_index && *sv == 0) else {
                continue; // not read by the shader
            };
            if !binds.iter().any(|b: &vk::VertexInputBindingDescription| b.binding == slot) {
                if e.class == 1 && e.step_rate > 1 {
                    self.fail("instance step rate > 1 ignored", || format!("{}", e.step_rate));
                }
                binds.push(vk::VertexInputBindingDescription::default().binding(slot).stride(0).input_rate(if e.class == 1 { vk::VertexInputRate::INSTANCE } else { vk::VertexInputRate::VERTEX }));
            }
            attrs.push(vk::VertexInputAttributeDescription::default().location(reg).binding(slot).format(f).offset(offset));
            if slot == 0 && matches!(e.format, 2 | 6 | 16 | 41) {
                for w in offset / 4..(offset + bpp) / 4 {
                    if w < 32 {
                        self.last_vb_floats |= 1 << w;
                    }
                }
            }
        }
        (binds, attrs)
    }

    /// The input signature of the vertex shader of the pipeline being built.
    fn vs_signature(&self) -> Option<Vec<(String, u32, u32, u32)>> {
        let info = self.pipelines.get(&self.building)?;
        let (_, idx) = info.shaders.iter().find(|(s, _)| s == "vertex")?;
        let (cstage, hash) = &self.cfg.shaders[*idx as usize];
        // From the translation's interface in memory (`shader::Translated::inputs`): the container
        // was read here, on the renderer, for every graphics pipeline.
        self.cfg.tools.ready(cstage, hash)?.inputs.clone()
    }

    /// The attachment view a target record names: its format, mip and slices, as the D3D12
    /// path's `RtvRecord::host_desc` makes the host view (an undescribed record: mip 0, slice 0,
    /// the resource's format). Returns the view, the mip's extent and the layers it covers.
    fn attach_view(&mut self, t: &TargetRef) -> Result<(vk::ImageView, vk::Extent2D, u32), String> {
        let (image, fmt, mip, layer, layers, ext, aspect) = self.target_sub(t)?;
        let ty = if layers > 1 { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let key = (ViewKey { image, ty, fmt, mip, mips: 1, layer, layers, min_lod: 0, comps: 0 }, aspect.as_raw());
        if let Some(&v) = self.attach_cache.get(&key) {
            return Ok((v, ext, layers));
        }
        // The view's usage is its attachment use only, as vkd3d-proton's RTV and DSV views (resource.c:8892,
        // 9008, through `vkd3d_setup_texture_view`'s VkImageViewUsageCreateInfo, 5834): inherited, a storage
        // image's STORAGE usage is invalid on a view in a format without storage (an sRGB target view, also of
        // the sRGB images `storage_needs_extended_usage` gives STORAGE; VUID-VkImageViewCreateInfo-usage-02275).
        let only = if aspect.contains(vk::ImageAspectFlags::COLOR) { vk::ImageUsageFlags::COLOR_ATTACHMENT } else { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(only);
        let ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(ty)
            .format(fmt)
            .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).base_mip_level(mip).level_count(1).base_array_layer(layer).layer_count(layers))
            .push_next(&mut usage);
        let v = unsafe { self.d.dev.create_image_view(&ci, None) }.map_err(|e| e.to_string())?;
        self.attach_cache.insert(key, v);
        self.attach_of.entry(image).or_default().push(key);
        Ok((v, ext, layers))
    }

    /// What a target record names of its image: (image, view format, mip, first layer, layers,
    /// the mip's extent, aspects).
    #[allow(clippy::type_complexity)]
    fn target_sub(&self, t: &TargetRef) -> Result<(vk::Image, vk::Format, u32, u32, u32, vk::Extent2D, vk::ImageAspectFlags), String> {
        let resource = t.resource;
        let img = self.images.get(&resource).ok_or_else(|| format!("target {resource:#x} has no image"))?;
        let (mut mip, mut layer, mut layers) = (0, 0, 1);
        let mut fmt = img.fmt;
        if let Some(d) = t.desc {
            (mip, layer, layers) = viewdesc::target(t.depth, &d);
            // The view's format where it is the image's size class (MUTABLE_FORMAT images);
            // depth images keep their own (the D3D12 path's DSV formats map to the same).
            if d[0] != 0 && !img.depth
                && let Some((f, bpp)) = fmt::dxgi(pc_format(d[0]), false)
                && bpp == img.bpp
            {
                fmt = f;
            }
        }
        let mip = mip.min(img.mips.saturating_sub(1));
        let total = if img.desc.dimension == 4 { u32::from(img.desc.depth_or_array).max(1) >> mip } else { img.layers }.max(1);
        let layer = layer.min(total - 1);
        let layers = if layers == 0 || layers == u32::MAX { total - layer } else { layers.min(total - layer) }.max(1);
        let ext = vk::Extent2D { width: ((img.desc.width as u32) >> mip).max(1), height: (img.desc.height >> mip).max(1) };
        Ok((img.image, fmt, mip, layer, layers, ext, aspect_of(img.fmt, true)))
    }

    /// The push block the shader expects: root descriptor VAs, then user data.
    fn push_block(&mut self, stage: Stage, trs: &[Translated]) -> ([u32; 64], usize) {
        let (mut w, mut len) = ([0u32; 64], 0usize);
        for tr in trs {
            self.push_one(stage, tr, &mut w);
            len = len.max(tr.push_base as usize + 2 * tr.roots.len() + tr.user_dwords as usize);
        }
        if len > 64 {
            self.note("push block does not fit 256 bytes", || format!("{len} words"));
        }
        (w, len.min(64))
    }

    fn push_one(&mut self, stage: Stage, tr: &Translated, w: &mut [u32]) {
        for (i, (c, slot)) in tr.roots.iter().enumerate() {
            let va = match (*c, *slot) {
                ('s', 255) => self.strides.as_ref().map(|b| b.addr),
                _ => match self.rec.root_view(stage, *slot) {
                    Some(a) => match self.tm.as_ref().and_then(|t| t.device_address(a)) {
                        Some(d) => Some(d),
                        None => {
                            self.fail("root view over memory that is not committed", || format!("{c}{slot} = {a:#x}"));
                            None
                        }
                    },
                    None => {
                        self.fail("root view not set", || format!("{c}{slot}"));
                        None
                    }
                },
            };
            // A root view with nothing behind it reads/writes a zeroed scratch buffer instead of address 0 (a GPU fault).
            let va = va.or_else(|| self.zero_buf.as_ref().map(|z| z.addr)).unwrap_or(0);
            if va == 0 {
                let pipe = self.rec.cur_pipeline;
                self.fail("address 0 handed to the GPU: root view (no zero buffer)", || format!("pipeline {pipe:#x} {c}{slot}"));
            }
            let at = tr.push_base as usize + 2 * i;
            if at + 1 < w.len() {
                w[at] = va as u32;
                w[at + 1] = (va >> 32) as u32;
            }
        }
        let (base, start) = (tr.push_base as usize + 2 * tr.roots.len(), self.rec.cbv_heap_start);
        for u in &tr.user_words {
            let v = match u.root {
                0 => self.rec.root_const(stage, u.slot, u.dword),
                2 => self.rec.root_table(stage, u.slot).wrapping_sub(start) as u32,
                r if r >= 6 => match r - 6 {
                    0x100 => {
                        if self.mem_base == 0 {
                            let pipe = self.rec.cur_pipeline;
                            self.fail("address 0 handed to the GPU: memory base (user word 0x100)", || format!("pipeline {pipe:#x}"));
                        }
                        self.mem_base
                    }
                    k @ (0x101 | 0x102) => {
                        let t = self.rec.root_table(stage, u.slot);
                        let a = self.view_addr.get(t + u64::from(u.dword) * 4);
                        // Address 0 handed to a shader: it reads title address 0 (victory-gpu
                        // `host_word` gives 0 too, and warns).
                        if a == 0 && k == 0x101 {
                            let pipe = self.rec.cur_pipeline;
                            self.fail("address 0 handed to the GPU: view address (user word 0x101)", || format!("pipeline {pipe:#x} table {t:#x} dword {}", u.dword));
                        }
                        if k == 0x101 { a as u32 } else { (a >> 32) as u32 }
                    }
                    0x103 => 0,
                    0x106 => self.threads_x,
                    k @ (0x104 | 0x105) => {
                        let set = self.rec.root_view(stage, u.slot);
                        let a = set.unwrap_or(0);
                        if a == 0 && k == 0x104 {
                            let pipe = self.rec.cur_pipeline;
                            if set.is_some() {
                                // The title bound root view 0 itself: the console's program gets the same 0 (no
                                // guess of ours; the D3D12 path passes it as is, linux/avatarmanz victory-gpu draw.rs), so a note (rule 5), not a rule-32
                                // error. In prison and boat every hit was this (loud-fail n2, 2026-11-29).
                                self.note("root view address 0 bound by the title (user word 0x104)", || format!("pipeline {pipe:#x} slot {}", u.slot));
                            } else {
                                // Never set in this list: a view we did not record, the program reads title address 0.
                                self.fail("address 0 handed to the GPU: root address never set (user word 0x104)", || format!("pipeline {pipe:#x} slot {}", u.slot));
                            }
                        }
                        if k == 0x104 { a as u32 } else { (a >> 32) as u32 }
                    }
                    k => {
                        self.fail("host user word unknown", || format!("{k:#x}"));
                        0
                    }
                },
                r => {
                    self.fail("user word kind not filled", || format!("root code {r}"));
                    0
                }
            };
            if base + (u.index as usize) < w.len() {
                w[base + u.index as usize] = v;
            }
        }
    }

    fn draw_call(&mut self, call: DrawCall) {
        let t0 = crate::tick::Tick::now();
        self.draw_call_inner(call);
        self.pf("rec: draw/dispatch recording (incl. pipeline build, pre_op)", t0);
    }

    fn draw_call_inner(&mut self, call: DrawCall) {
        let call_kind_mesh = matches!(call, DrawCall::Mesh { .. } | DrawCall::Indirect { kind: IndirectKind::DispatchMesh, .. }); crate::tlcap::call(&call);
        let Some(cb) = self.cb else { return };
        let id = self.rec.cur_pipeline;
        if self.skip_listed(id) {
            self.note("pipeline skipped (skip list)", || format!("{id:#x}"));
            return;
        }
        if let Err(e) = self.build_pipeline(id) {
            self.fail("graphics pipeline unavailable", || e.to_string());
            return;
        }
        self.census_draw();
        let trs = self.built[&id].trs.clone();
        let (pipeline, layout) = (self.built[&id].pipeline, self.built[&id].layout);
        // Rectangles (topology 17) without the geometry stage that completes them (`rect_stage`):
        // as victory-gpu's `draw` without one. Direct ones are expanded below; indexed ones are not
        // drawn (draw.rs `draw_indexed`: "indexed rectangles not drawn"); indirect ones are drawn as
        // their first triangle when the pipeline has no per-vertex inputs, else not at all
        // (draw.rs `indirect`, `made_rects`).
        let rect_gs = self.built[&id].rect_gs;
        if self.rec.topology == 17 && !rect_gs && !call_kind_mesh {
            let inputs = !self.built[&id].vb_slots.is_empty();
            match call {
                DrawCall::Indexed { .. } => {
                    self.fail("indexed rectangles not drawn (no geometry stage)", || format!("pipeline {id:#x}"));
                    return;
                }
                DrawCall::Indirect { .. } if inputs => {
                    self.fail("indirect rectangles with vertex inputs not drawn (no geometry stage)", || format!("pipeline {id:#x}"));
                    return;
                }
                DrawCall::Indirect { .. } => self.fail("indirect rectangles drawn as their first triangle (no geometry stage)", || format!("pipeline {id:#x}")),
                _ => {}
            }
        }
        let cb = self.pre_op(cb, "op: draw");
        let (push_words, push_len) = self.push_block(Stage::Graphics, &trs);
        let words = &push_words[..push_len];
        if self.qstats {
            eprintln!("[draw push] pipeline {id:#x} words {words:x?} heap start {:#x?}", self.rec.bound_heaps.iter().filter_map(|i| self.heaps.get(i)).map(|x| (x.kind, x.start)).collect::<Vec<_>>());
        }
        if self.watched(id) {
            self.watch_dump(id, words);
        }
        let keep = self.precise && !self.qstats;
        let merged = keep && self.same_pass() && !(self.rec.topology == 17 && !rect_gs);
        let mut colors = [vk::RenderingAttachmentInfo::default(); 8];
        let (mut ncolors, mut depth_att, mut has_stencil, mut att_layers) = (0usize, None, false, u32::MAX);
        // With no target the render area must not clip: D3D11.3 spec 3.5.6.4, "the viewport/scissor identify the
        // pixel dimensions"; the device's largest framebuffer, as vkd3d-proton (command.c:15282). A target sets it below.
        let lim = &self.d.limits;
        let mut ext = if merged { self.pass_open.as_ref().unwrap().2 } else { vk::Extent2D { width: lim.max_framebuffer_width, height: lim.max_framebuffer_height } };
        if !merged {
            // The render area is the smallest extent of all targets, as vkd3d-proton (command.c:15282-15304: the
            // device's largest framebuffer, then the min over every RTV and the DSV). D3D lets targets of different
            // sizes be bound together; letting the last one decide made the area larger than a smaller view
            // (VUID-VkRenderingInfo-pNext-06079/-06080, issue #37).
            for t in &self.rec.targets { if !self.touched.contains(&t.resource) { self.touched.push(t.resource); } }
            if let Some(d) = self.rec.depth_target && !self.touched.contains(&d.resource) { self.touched.push(d.resource); }
            let nt = self.rec.targets.len();
            if nt > colors.len() { self.fail("more than 8 color targets (the rest left out)", || format!("{nt}")); }
            for i in 0..nt.min(colors.len()) {
                let t = self.rec.targets[i];
                if !self.images.contains_key(&t.resource) {
                    if let Some(att) = self.null_target(&t) { colors[ncolors] = att; ncolors += 1; }
                    continue;
                }
                match self.attach_view(&t) {
                    Ok((v, e, l)) => {
                        ext = vk::Extent2D { width: ext.width.min(e.width), height: ext.height.min(e.height) };
                        att_layers = att_layers.min(l);
                        colors[ncolors] = vk::RenderingAttachmentInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
                        ncolors += 1;
                    }
                    Err(e) => { self.fail("color target unavailable", || e); return; }
                }
            }
            if let Some(t) = self.rec.depth_target {
                match self.attach_view(&t) {
                    Ok((v, e, l)) => {
                        ext = vk::Extent2D { width: ext.width.min(e.width), height: ext.height.min(e.height) };
                        att_layers = att_layers.min(l);
                        depth_att = Some(vk::RenderingAttachmentInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE));
                    }
                    Err(e) => { self.fail("depth target unavailable", || e); return; }
                }
                has_stencil = self.images.get(&t.resource).is_some_and(|i| fmt::has_stencil(i.fmt));
            }
        }
        let (vp, sc) = viewport::rects(&self.rec.viewports, &self.rec.scissors, ext);
        let topo = pipestate::topology(self.rec.topology);
        if crate::envc!("VKB_TRACE").is_ok() {
            eprintln!("[draw state] viewport {vp:?} scissor {sc:?} ext {ext:?} topo {}", self.rec.topology);
        }
        // Rect lists: each three vertices become a 4-vertex strip (the fourth corner computed
        // from the title's vertex buffer, or vertex id 3 for shaders without one).
        let mut rects: Option<(Vec<u64>, u64)> = None;
        if self.rec.topology == 17 && !rect_gs
            && let DrawCall::Draw { vertex_count, start_vertex, .. } = call
        {
            let (slots, floats) = (self.built[&id].vb_slots, self.built[&id].vb_floats);
            let n = (vertex_count / 3).min(64);
            if vertex_count / 3 > 64 {
                // Our expansion's cap, not the console's: the rectangles past 64 are not drawn (rule 32).
                self.fail("rect list over 64 rectangles (the rest not drawn)", || format!("vertex_count {vertex_count} start_vertex {start_vertex} pipeline {id:#x}"));
            }
            if slots.is_empty() {
                rects = Some((vec![], 0));
            } else if slots.is_slot_zero_only() {
                let v = self.rec.vertex_views[0];
                let need = (u64::from(start_vertex) + 3 * u64::from(n)) * v.map_or(0, |v| u64::from(v.stride));
                // The compute pass reads the vertices by raw device address, unbounded: a run (or a view)
                // shorter than the vertices it reads is not expanded (counted by `span`, then the triangle-list
                // fallback below), since it would read another object's bytes (spans review #8).
                let located = v.and_then(|v| self.span(v.address, need, "rect vertices past their buffer object run").map(|l| (l, v)));
                if let Some((l, v)) = located.filter(|(l, v)| l.remaining >= need && need <= u64::from(v.size)) {
                    let words = v.stride / 4;
                    if words > 0 && words <= 64 && v.stride % 4 == 0 {
                        let rb = self.rect_buf.as_ref().unwrap().addr;
                        let mut offs = vec![];
                        // A compute pass cannot run inside a render pass (merged passes stay open).
                        self.end_pass(cb);
                        // The bind cache does not know about this compute pipeline.
                        self.bound.1[1] = vk::Pipeline::null();
                        self.bound.2[1] = vk::PipelineLayout::null();
                        unsafe {
                            self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.rect.0);
                            for r in 0..n {
                                let off = (self.rect_next % RECT_SLOTS) * RECT_SLOT;
                                self.rect_next += 1;
                                let src = l.device_address + (u64::from(start_vertex) + 3 * u64::from(r)) * u64::from(v.stride);
                                let mut pc = [0u8; 24];
                                pc[..8].copy_from_slice(&src.to_le_bytes());
                                pc[8..16].copy_from_slice(&(rb + off).to_le_bytes());
                                pc[16..20].copy_from_slice(&words.to_le_bytes());
                                pc[20..24].copy_from_slice(&floats.to_le_bytes());
                                self.vk.cmd_push_constants(cb, self.rect.1, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                                self.vk.cmd_dispatch(cb, 1, 1, 1);
                                offs.push(off);
                            }
                            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::VERTEX_ATTRIBUTE_READ);
                            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::VERTEX_INPUT, vk::DependencyFlags::empty(), &[b], &[], &[]);
                        }
                        rects = Some((offs, u64::from(v.stride)));
                    }
                }
            }
            if rects.is_none() {
                self.fail("rect list drawn as a triangle list", || format!("pipeline {id:#x} slots {slots:?}"));
            }
        }
        let topo = if rects.is_some() { vk::PrimitiveTopology::TRIANGLE_STRIP } else { topo };
        unsafe {
            if !merged && !(keep && self.same_pass()) {
                let mut ri = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: ext }).layer_count(if att_layers == u32::MAX { 1 } else { att_layers }).color_attachments(&colors[..ncolors]);
                if let Some(d) = depth_att.as_ref() {
                    ri = ri.depth_attachment(d);
                    if has_stencil { ri = ri.stencil_attachment(d); }
                }
                if self.qstats { self.vk.cmd_reset_query_pool(cb, self.qpool, 0, 1); }
                self.vk.cmd_begin_rendering(cb, &ri);
                self.prof_render_pass(ext);
                if keep { self.pass_open = Some((self.rec.targets.clone(), self.rec.depth_target, ext)); }
            }
            if self.qstats {
                self.vk.cmd_begin_query(cb, self.qpool, 0, vk::QueryControlFlags::empty());
            }
            self.bind_cached(cb, vk::PipelineBindPoint::GRAPHICS, pipeline, layout);
            // The words as bytes, in place (little-endian host).
            let bytes = std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4);
            self.vk.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, 0, bytes);
            self.pstate.pipeline = id;
            self.rec.list_state.record(&self.vk, cb, self.pipelines.get(&id).and_then(|p| p.graphics.as_deref()), topo, call_kind_mesh, &vp, &sc, &mut self.pstate);
            // Before the vertex binds: a pipeline without dynamic strides in between took them (a mesh
            // draw binds no vertex buffers and counts as one).
            let vb_slots = self.built[&id].vb_slots;
            self.rec.list_state.set.pipeline(!call_kind_mesh && pipejob::strides_dynamic(vb_slots.len()));
            if !call_kind_mesh {
                for s in vb_slots.iter() {
                    // Bound with at most its run (reads 0 past it, robustness2); a cut one is counted (spans review #7).
                    let vv = self.rec.vertex_views[s as usize];
                    let (buf, off, size, stride) = match vv.and_then(|v| self.span(v.address, u64::from(v.size), "vertex buffer past its buffer object run").map(|l| (l, v))) {
                        Some((l, v)) => (l.buffer, l.offset, u64::from(v.size).min(l.remaining), u64::from(v.stride)),
                        None => {
                            let (a, tl) = (vv.map(|v| v.address), vv.map_or(String::new(), |v| umem::timeline::hole("vertex buffer over no title memory", v.address))); self.fail("vertex buffer over memory that is not committed", || format!("slot {s} {a:x?} {tl}"));
                            match self.zero_buf.as_ref() {
                                Some(z) => (z.buf, 0, z.size, 0),
                                None => continue,
                            }
                        }
                    };
                    if self.rec.list_state.set.vertex_changed(s, buf, off, size, stride) { self.vk.cmd_bind_vertex_buffers2(cb, s, &[buf], &[off], Some(&[size]), Some(&[stride])); }
                }
            }
            // Indexed draws, direct or by ExecuteIndirect, read the bound index buffer: the indirect
            // ones once ran with none bound in the command buffer (GE1 page faults at address 0,
            // port2 vk2-vk9) or with an earlier draw's.
            if matches!(call, DrawCall::Indexed { .. } | DrawCall::Indirect { kind: IndirectKind::DrawIndexed, .. }) {
                // Bound with the view's size, cut at its buffer object run (counted in `span`), as victory-gpu's
                // draw.rs:392 (`SizeInBytes: v.size`) and vkd3d-proton's command.c:9201 (vkCmdBindIndexBuffer2KHR):
                // indices past it read 0 (robustness2), not the object's next bytes (spans review #6).
                let iv = self.rec.index_view.and_then(|v| self.span(v.address, u64::from(v.size), "index buffer past its buffer object run").map(|l| (l, v)));
                match iv {
                    Some((l, v)) => {
                        let (ty, isz) = if v.format == 57 { (vk::IndexType::UINT16, 2) } else { (vk::IndexType::UINT32, 4) };
                        let size = u64::from(v.size).min(l.remaining) / isz * isz;
                        match (self.d.m5.clone(), self.zero_buf.as_ref().map(|z| z.buf)) {
                            (Some(_), _) if size > 0 => if self.rec.list_state.set.index_changed(l.buffer, l.offset, size, ty) { self.vk.cmd_bind_index_buffer2(cb, l.buffer, l.offset, size, ty) },
                            // An empty index view: zero indices, as robust reads of an empty view give.
                            (Some(_), Some(z)) => {
                                self.fail("index buffer of size 0 (zero indices)", || format!("{:#x}", v.address));
                                if self.rec.list_state.set.index_changed(z, 0, isz, ty) { self.vk.cmd_bind_index_buffer2(cb, z, 0, isz, ty); }
                            }
                            // Without maintenance5 (not on RADV): the bind reaches the object's end.
                            _ => {
                                self.note("index buffer bound without a size (no maintenance5)", || format!("{:#x}+{:#x}", v.address, v.size));
                                if self.rec.list_state.set.index_changed(l.buffer, l.offset, u64::MAX, ty) { self.vk.cmd_bind_index_buffer(cb, l.buffer, l.offset, ty); }
                            }
                        }
                    }
                    None => {
                        let a = self.rec.index_view.map(|v| v.address); let tl = a.map_or(String::new(), |a| umem::timeline::hole("index buffer over no title memory", a));
                        self.fail("index buffer over memory that is not committed", || format!("{a:x?} {tl}"));
                        if keep {
                            self.end_pass(cb);
                        } else {
                            self.vk.cmd_end_rendering(cb);
                        }
                        return;
                    }
                }
            }
            match (call, rects) {
                (DrawCall::Draw { vertex_count, instance_count, start_instance, .. }, Some((offs, stride))) => {
                    if offs.is_empty() {
                        for _ in 0..(vertex_count / 3).max(1) {
                            self.vk.cmd_draw(cb, 4, instance_count, 0, start_instance);
                        }
                    } else {
                        let rb = self.rect_buf.as_ref().unwrap().buf;
                        for off in offs {
                            self.rec.list_state.set.forget_vertex(0); self.vk.cmd_bind_vertex_buffers2(cb, 0, &[rb], &[off], Some(&[4 * stride]), Some(&[stride]));
                            self.vk.cmd_draw(cb, 4, instance_count, 0, start_instance);
                        }
                    }
                }
                (call, _) => match call {
                DrawCall::Indexed { index_count, instance_count, start_index, base_vertex, start_instance } => {
                    self.vk.cmd_draw_indexed(cb, index_count, instance_count, start_index, base_vertex, start_instance)
                }
                DrawCall::Draw { vertex_count, instance_count, start_vertex, start_instance } => {
                    self.vk.cmd_draw(cb, vertex_count, instance_count, start_vertex, start_instance)
                }
                DrawCall::Mesh { x, y, z } => self.vk.cmd_draw_mesh_tasks(cb, x, y, z),
                DrawCall::Indirect { kind: IndirectKind::Draw, buffer, offset } => self.vk.cmd_draw_indirect(cb, buffer, offset, 1, 16),
                DrawCall::Indirect { kind: IndirectKind::DrawIndexed, buffer, offset } => self.vk.cmd_draw_indexed_indirect(cb, buffer, offset, 1, 20),
                DrawCall::Indirect { buffer, offset, .. } => self.vk.cmd_draw_mesh_tasks_indirect(cb, buffer, offset, 1, 12),
                },
            }
            if self.qstats {
                self.vk.cmd_end_query(cb, self.qpool, 0);
            }
            if !keep {
                self.vk.cmd_end_rendering(cb);
            }
        }
        self.dirty = true;
        self.draws += 1;
        let (p, t) = (self.rec.cur_pipeline, self.touched.len());
        self.prev_pipe = p;
        self.sync_op(|| format!("draw pipeline {p:#x} targets {t}"));
        // Live: only in the trace frame's per-op mode, where the draw has run by now (`sync_op`).
        let ms_listed = |me: &Self| crate::envc!("VKB_MSDEBUG").is_ok_and(|v| v == "1" || { let d = me.pipeline_desc(p); v.split(',').any(|h| !h.is_empty() && d.contains(h)) });
        if self.msdebug.is_some() && call_kind_mesh && !self.lost && !(self.live && self.batch) && ms_listed(self) {
            self.msdebug_report(&format!("pipeline {p:#x}"));
        }
        if self.qstats && !self.lost {
            let mut r = [0u64; 4];
            let ok = unsafe { self.d.dev.get_query_pool_results(self.qpool, 0, &mut r, vk::QueryResultFlags::TYPE_64) };
            eprintln!("[stats] draw {p:#x} {ok:?} clip {} frag {} task {} mesh {}", r[0], r[1], r[2], r[3]);
        }
    }

    fn dispatch_call(&mut self, direct: Option<(u32, u32, u32)>, indirect: Option<(vk::Buffer, u64)>) {
        let t0 = crate::tick::Tick::now();
        self.dispatch_call_inner(direct, indirect);
        self.pf("rec: draw/dispatch recording (incl. pipeline build, pre_op)", t0);
    }

    fn dispatch_call_inner(&mut self, direct: Option<(u32, u32, u32)>, indirect: Option<(vk::Buffer, u64)>) {
        let Some(cb) = self.cb else { return };
        let id = self.rec.cur_pipeline;
        if self.skip_listed(id) {
            self.note("pipeline skipped (skip list)", || format!("{id:#x}"));
            return;
        }
        if let Err(e) = self.build_pipeline(id) {
            self.fail("compute pipeline unavailable", || e.to_string());
            return;
        }
        let tr = self.built[&id].trs.clone();
        let (pipeline, layout) = (self.built[&id].pipeline, self.built[&id].layout);
        if self.builders.contains(&id) {
            self.rt_dispatch(id, direct);
        }
        // Counted in threads: whole groups of them, and the program told how many of the last
        // one run (victory-gpu draw.rs `dispatch`, `dispatch_groups`).
        let mut direct = direct;
        if let Some(threads) = self.rec.counted_threads.take() {
            let Some(size) = tr.first().and_then(|t| t.threads) else {
                self.fail("dispatch counted in threads without the program's group size (dropped)", || format!("{id:#x}"));
                return;
            };
            direct = Some((threads[0].div_ceil(size[0].max(1)), threads[1].div_ceil(size[1].max(1)), threads[2].div_ceil(size[2].max(1))));
            self.threads_x = threads[0];
        }
        let cb = self.pre_op(cb, "op: dispatch");
        let (push_words, push_len) = self.push_block(Stage::Compute, &tr);
        let words = &push_words[..push_len];
        self.threads_x = 0;
        if self.watched(id) {
            self.watch_dump(id, words);
        }
        unsafe {
            self.bind_cached(cb, vk::PipelineBindPoint::COMPUTE, pipeline, layout);
            // The words as bytes, in place (little-endian host).
            let bytes = std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4);
            self.vk.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, 0, bytes);
            match (direct, indirect) {
                (Some((x, y, z)), _) => self.vk.cmd_dispatch(cb, x, y, z),
                (_, Some((b, o))) => self.vk.cmd_dispatch_indirect(cb, b, o),
                _ => {}
            }
        }
        self.dirty = true;
        self.dispatches += 1;
        let p = self.rec.cur_pipeline;
        self.prev_pipe = p;
        self.sync_op(|| format!("dispatch pipeline {p:#x} {direct:?}"));
    }

    /// Debug: with VKB_SYNC_OPS every dispatch/draw is submitted and waited for alone, so a GPU fault names its op.
    fn sync_op(&mut self, what: impl FnOnce() -> String) {
        self.exact_write_back();
        if self.lost || self.batch {
            return;
        }
        let Some(cb) = self.cb else { return };
        let label = what();
        let t0 = crate::tick::Tick::now();
        let tq = t0;
        self.mark(cb, "end");
        self.ts(cb);
        unsafe {
            self.d.dev.end_command_buffer(cb).unwrap();
            let cbs = [cb];
            let r = self.d.submit(&cbs, None, vk::Fence::null()).and_then(|_| self.d.dev.queue_wait_idle(self.d.queue));
            match r {
                Ok(()) => {
                    // An empty submit: does the queue still answer?
                    let probe = self.d.dev.queue_submit(self.d.queue, &[], vk::Fence::null()).and_then(|_| self.d.dev.queue_wait_idle(self.d.queue));
                    if let Err(e) = probe {
                        eprintln!("[op LATE FAULT] {label}: {e}");
                        eprintln!("[culprit] pipeline {:#x}", self.prev_pipe);
                        self.lost = true;
                        self.cb = None;
                        return;
                    }
                    eprintln!("[op ok] {label} ({:.1} ms)", t0.elapsed().as_secs_f64() * 1e3);
                    // VKB_WATCH (per-op mode): which op changes these bytes; VKB_RTCHECK: or a structure's header.
                    watch::after_op(&label, self.rec.cur_pipeline);
                    self.rt_after_op(&label);
                    self.probe_after_op(&label);
                    // VKB_WATCHMEM=<addr hex>[,...]: the op after which 16 bytes there change.
                    // Owner, reason and removal as `VKB_WATCH` (watch.rs).
                    if let Ok(list) = crate::envc!("VKB_WATCHMEM") {
                        for a in list.split(',') {
                            let Ok(a) = u64::from_str_radix(a.trim_start_matches("0x"), 16) else { continue };
                            if !self.tm.as_ref().is_some_and(|t| t.is_committed(a, 16)) {
                                continue;
                            }
                            let w: Vec<u32> = (0..4).map(|i| std::ptr::read_volatile((a as *const u32).add(i))).collect();
                            if self.mem_watch.get(&a) != Some(&w) {
                                eprintln!("[mem change] {a:#x}: {:x?} -> {w:x?} after {label}", self.mem_watch.get(&a));
                                self.mem_watch.insert(a, w);
                            }
                        }
                    }
                    self.d.dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).unwrap();
                    self.d.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
                    self.bound.0 = vk::CommandBuffer::null();
                    self.ts(cb);
                    self.cb_gen += 1;
                    self.mark(cb, "other (list start, non-op commands)");
                    self.pf("wait: per-op submit+idle (VKB_SYNC_OPS)", tq);
                }
                Err(e) => {
                    eprintln!("[op FAILED] {label}: {e} after {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
                    eprintln!("[culprit] pipeline {:#x}", self.prev_pipe);
                    self.lost = true;
                    self.cb = None;
                }
            }
        }
    }

    /// Copies title memory to title memory (split at the umem mappings' ends).
    fn copy_memory_range(&mut self, cb: vk::CommandBuffer, mut dst: u64, mut src: u64, mut len: u64) {
        let (dst0, src0, len0) = (dst, src, len);
        rtcheck::copy(dst, src, len);
        crate::maporder::check(src, len, crate::maporder::COPY_SRC);
        crate::maporder::check(dst, len, crate::maporder::COPY_DST);
        let cb = self.pre_op(cb, "op: copy");
        while len > 0 {
            let (Some(d), Some(s)) = (self.tm.as_ref().and_then(|t| t.locate(dst)), self.tm.as_ref().and_then(|t| t.locate(src))) else {
                self.fail("memory copy over memory that is not committed", || format!("{dst:#x} <- {src:#x}"));
                return;
            };
            let n = len.min(d.remaining).min(s.remaining);
            unsafe { self.vk.cmd_copy_buffer(cb, s.buffer, d.buffer, &[vk::BufferCopy { src_offset: s.offset, dst_offset: d.offset, size: n }]) };
            dst += n;
            src += n;
            len -= n;
        }
        self.dirty = true;
        self.sync_op(|| format!("memory copy {dst0:#x} <- {src0:#x} len {len0:#x}"));
    }

    /// Whether an op of pipeline `id` dumps its bindings ([`Self::watch_dump`]): `VKB_WATCH_PIPELINE`,
    /// or `VKB_WATCH_SHADER=<hash prefix>[,...]` matching one of its shaders, in per-op mode only
    /// (the live trace frame). Owner, reason and removal as `VKB_WATCH` (watch.rs).
    fn watched(&self, id: u64) -> bool {
        if self.watch == Some(id) {
            return true;
        }
        let Ok(list) = crate::envc!("VKB_WATCH_SHADER") else { return false };
        if self.batch {
            return false;
        }
        let desc = self.pipeline_desc(id);
        list.split(',').any(|h| !h.is_empty() && desc.contains(h))
    }

    fn watch_dump(&mut self, id: u64, words: &[u32]) {
            eprintln!("[watch] pipeline {id:#x} push words {words:x?}");
            let start = self.rec.cbv_heap_start;
            for (k, t) in self.rec.all_root_tables() {
                let base = (t.wrapping_sub(start) / 32) as u32;
                eprintln!("[watch] table {k:?} handle {t:#x} slot {base}");
                for j in 0..10u32 {
                    let i = base + j;
                    let sd = self.strides.as_ref().map(|b| unsafe { std::ptr::read_volatile((b.ptr as *const u32).add(i as usize)) }).unwrap_or(0);
                    eprintln!("[watch]   slot {i}: stride {sd:#x} view {}", self.slot_dbg.get(&i).cloned().unwrap_or_else(|| "(none)".into()));
                    // The first dwords at the view's start, for buffer views (in-memory start
                    // address: Placed desc[10] low | desc[11] << 32 as vkback reads it; Constant's
                    // address): compared against the D3D12 path's listing.
                    // All of a view up to 1 KiB (the culling's 288/456-byte constants), as words and floats.
                    if let Some(a) = self.slot_dbg.get(&i).and_then(|d| watch_view_address(d)) {
                        let n = self.slot_dbg.get(&i).and_then(|d| watch_view_len(d)).unwrap_or(32).clamp(32, 1024) as usize;
                        let mut b = vec![0u8; n.next_multiple_of(4)];
                        if crate::live::peek_small(a, &mut b) {
                            let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                            eprintln!("[watch]     at {a:#x}: {w:x?}");
                            if n > 32 {
                                let f: Vec<String> = w.iter().map(|x| format!("{:.5}", f32::from_bits(*x))).collect();
                                eprintln!("[watch]     as floats: {}", f.join(" "));
                            }
                        } else {
                            eprintln!("[watch]     at {a:#x}: unreadable");
                        }
                    }
                }
            }
            eprintln!("[watch] consts {:?}", self.rec.all_root_consts());
            // Root constants a shader may use as heap indices (bindless): the slot each names,
            // read as an index and as a byte offset (the D3D12 listing shows both readings).
            for w in words.iter().copied().filter(|&w| w != 0 && w < (1 << 26)) {
                for i in [w, w / 32] {
                    if let Some(v) = self.slot_dbg.get(&i) {
                        eprintln!("[watch] word {w:#x} -> slot {i}: {v}");
                        // A table named by a byte offset: its next entries too.
                        if i == w / 32 && i != w {
                            for k in i + 1..i + 6 {
                                if let Some(v) = self.slot_dbg.get(&k) {
                                    eprintln!("[watch]   then slot {k}: {v}");
                                }
                            }
                        }
                    }
                }
            }
            eprintln!("[watch] root views {:x?}; zero_buf {:x?}", self.rec.all_root_views(), self.zero_buf.as_ref().map(|z| z.addr));
            let (mut zero, mut nonzero, mut shown) = (0, 0, 0);
            let mut keys: Vec<_> = self.slot_dbg.keys().copied().collect();
            keys.sort();
            for k in keys {
                let d = &self.slot_dbg[&k];
                let Some(rest) = d.strip_prefix("Constant { address: ") else { continue };
                let Some((a, sz)) = rest.split_once(", size: ") else { continue };
                let (Ok(a), Ok(sz)) = (a.parse::<u64>(), sz.trim_end_matches(" }").parse::<u64>()) else { continue };
                if !self.tm.as_ref().is_some_and(|t| t.is_committed(a, 64)) || a == 0 {
                    continue;
                }
                let w: Vec<u32> = (0..16).map(|i| unsafe { std::ptr::read_volatile((a as *const u32).add(i)) }).collect();
                if w.iter().all(|x| *x == 0) { zero += 1 } else { nonzero += 1 }
                if shown < 6 && sz >= 128 {
                    shown += 1;
                    eprintln!("[watch] cbv slot {k} addr {a:#x} size {sz}: {:x?}", &w[..8]);
                }
            }
            eprintln!("[watch] cbv views seen: {zero} all-zero, {nonzero} non-zero (first 64 bytes)");
            self.watch_save(words);
    }


    fn barrier_all(&self, cb: vk::CommandBuffer) {
        let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        unsafe { self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[b], &[], &[]) };
    }
}

/// Largest descriptor any binding writes (RDNA2 RADV: sampled image 64 bytes; RDNA4: 32).
pub(crate) const DESC_MAX: usize = 64;

/// A descriptor blob (at most [`DESC_MAX`] bytes), without a heap allocation per descriptor.
#[derive(Clone, Copy)]
struct Blob {
    data: [u8; DESC_MAX],
    len: usize,
}

impl Blob {
    fn new(len: u64) -> Blob {
        assert!(len <= DESC_MAX as u64, "descriptor of {len} bytes");
        Blob { data: [0; DESC_MAX], len: len as usize }
    }
}

impl std::ops::Deref for Blob {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.data[..self.len]
    }
}

impl std::ops::DerefMut for Blob {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.data[..self.len]
    }
}

pub(crate) fn hash_bytes(b: &[u8]) -> u64 {
    // FNV-1a over 8-byte words: cheap, enough to see a texture change.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut words = b.chunks_exact(8);
    for w in &mut words {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x100_0000_01b3);
    }
    for &x in words.remainder() {
        h = (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
    }
    h ^ b.len() as u64
}

fn aspect_of(f: vk::Format, all: bool) -> vk::ImageAspectFlags {
    if fmt::is_depth(f) {
        if all && fmt::has_stencil(f) { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH }
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

/// The t255 buffer's layout, as victory-shader's `emit::shader` has it (checked against it in
/// `tests::slot_tables_match_the_translator`): one stride dword per view heap slot, then from
/// `VIEW_ADDRESSES` two dwords per slot, the title address of the buffer view there (0 for any
/// other view). Shaders that pick a buffer view at a computed index and walk the memory behind it
/// read its address from the second table. vkback had only the first (8 MiB): those reads went past
/// the buffer's end.
const SLOT_STRIDES_COUNT: u64 = 1 << 21;
const VIEW_ADDRESSES: u64 = SLOT_STRIDES_COUNT * 4;
const SLOT_STRIDES_BYTES: u64 = VIEW_ADDRESSES + SLOT_STRIDES_COUNT * 8;

/// Why `view_range` has no range: the two causes end differently (`slotwrite::Exit`), and were one
/// `None` counted as "view dimension not supported" until 2026-11-28 (audit A2).
enum NoRange {
    /// `viewdesc::range` does not know the view's dimension: for good.
    Dimension,
    /// The view starts below the image's first level (`Img::base`): until the image has it.
    BelowBase,
}

/// Mip/layer range and view type of a D3D12 SRV/UAV description (`viewdesc::range`), in the
/// image's levels (`Img::base`).
fn view_range(srv: bool, d: &[u32; 10], img: &Img) -> Result<(vk::ImageViewType, u32, u32, u32, u32), NoRange> {
    let (ty, mip, mips, layer, layers) = viewdesc::range(srv, d, img.mips + img.base, img.layers).ok_or(NoRange::Dimension)?;
    Ok((ty, mip.checked_sub(img.base).ok_or(NoRange::BelowBase)?, mips, layer, layers))
}

impl Backend for VulkanBackend {
    fn tick(&mut self, seq: u64) {
        // The Execute's own tick is the largest so far: the lists it runs were recorded earlier.
        self.cur_seq = self.cur_seq.max(seq);
    }

    fn create_object(&mut self, obj: &Object) {
        let t0 = crate::tick::Tick::now();
        let mut body = || {
        match &obj.kind {
            Kind::DescriptorHeap { kind, count, start, flags } => {
                // Only shader-visible heaps own slots of the descriptor buffers (all of them share
                // its index space). A CPU-only heap's slots, written there, landed on the bound
                // heap's slots of the same index: heapsync/hs3-hs4, once every heap was made at its
                // creation (dozens of the title's staging heaps), culled the world's near geometry.
                if flags & 1 == 0 {
                    return;
                }
                // Placed in title memory (`start`, only when victory-gpu's test says so:
                // `objects::placed_heap_start`), else victory-gpu's own memory, whose address it
                // notes with the creation.
                if let Some(s) = start.or(obj.addresses.first().copied()) {
                    // A live heap whose range the new one overlaps (rule 32: two live heaps never
                    // share memory; a released one is gone from `heaps`, `destroy_object`).
                    let bytes = |k: u32, n: u32| u64::from(n) * if k == 0 { 32 } else { 16 };
                    let end = s + bytes(*kind, *count);
                    if let Some(o) = self.heaps.values().find(|h| h.start < end && s < h.start + bytes(h.kind, h.count)) {
                        let ex = format!("new kind {kind} {s:#x}+{:#x}, live kind {} {:#x}+{:#x}", end - s, o.kind, o.start, bytes(o.kind, o.count));
                        self.note("shader-visible descriptor heap made over a live one", || ex);
                    }
                    self.heaps.insert(obj.id, Heap { kind: *kind, start: s, count: *count });
                    self.rebuild_view_heaps();
                }
            }
            Kind::Signature { args, .. } => {
                if let Some(t) = args.first() {
                    self.signatures.insert(obj.id, IndirectKind::from_type(*t));
                }
            }
            Kind::Pipeline(p) => {
                // Started by the warm-up for this same pipeline: what is built or being made stays.
                let warmed = self.warm_inserted.remove(&obj.id) && self.warm_infos.remove(&obj.id).is_some_and(|(k, _)| warm::key(p, &self.cfg.shaders) == Some(k));
                self.pipelines.insert(obj.id, p.clone());
                if !warmed {
                    self.built.remove(&obj.id);
                    self.making.remove(&obj.id);
                }
            }
            Kind::Resource(r) => {
                if let Some(d) = r.desc.filter(|d| !d.is_buffer()) {
                    if self.images.contains_key(&obj.id) {
                        return;
                    }
                    if self.live && d.flags & 7 == 0 && !self.room_for_textures() {
                        // Made when a slot or a copy needs it and there is room (`ensure_image`).
                        self.let_go.1 += 1;
                        self.lazy.insert(obj.id, (d, frame::texture::TexKey::Object(obj.id)));
                        return;
                    }
                    match self.make_image(&d, obj.id, Some(frame::texture::TexKey::Object(obj.id))) {
                        Ok(i) => {
                            self.image_made(obj.id, i);
                            // Written by the GPU: what views placed at its address show (`alias_at`).
                            if d.flags & 7 != 0
                                && let Some(a) = r.address.or(obj.addresses.first().copied()).or_else(|| r.heap.and_then(|(h, off)| self.cfg.heap_addrs.get(&h).map(|b| b + off)))
                            {
                                if a == 0 {
                                    self.at_zero.2 += 1;
                                }
                                self.targets.insert(a, obj.id);
                            }
                        }
                        Err(e) => self.note("image creation failed", || format!("{:#x}: {e}", obj.id)),
                    }
                } else if let Some(a) = r.address.or_else(|| r.heap.and_then(|(h, off)| self.cfg.heap_addrs.get(&h).map(|b| b + off))) {
                    self.buffers.insert(obj.id, (a, r.size));
                } else {
                    let known = r.heap.map(|(h, _)| self.cfg.heap_addrs.contains_key(&h));
                    self.fail("buffer resource without an address", || format!("{:#x} entry {:?} heap {:?} (heap address known {known:?}) size {} noted {:x?}", obj.id, obj.entry, r.heap, r.size, obj.addresses));
                }
            }
            _ => {}
        }
    };
        body();
        self.pf("be: create_object (incl. images)", t0);
    }

    fn destroy_object(&mut self, id: Id) {
        // A shader-visible heap the title released no longer resolves slot addresses: a heap made
        // later over the same memory with another start must not find this one first
        // (`slot_index`, the sampler lookup in slotwrite.rs). As victory-gpu's descriptor.rs
        // `Heap::drop`, which takes the heap out of SHADER_HEAPS (and fork 53126284e /
        // 47747d623, a released heap's state serving the next heap at its address). Counted.
        if let Some(h) = self.heaps.remove(&id) {
            self.rebuild_view_heaps();
            self.note("shader-visible descriptor heap released (its slots resolve no more)", || format!("kind {} start {:#x} count {}", h.kind, h.start, h.count));
        }
        // An image goes with its views (a new image may get the same handle), once the GPU is past
        // the last batch that may use them. Descriptors written earlier may still name the views,
        // but the title no longer reads a destroyed resource through them (as on D3D12).
        if let Some(img) = self.images.remove(&id) {
            let mut views = self.take_views(img.image);
            let indexed = self.attach_of.remove(&img.image);
            let akeys: Vec<(ViewKey, u32)> = match indexed {
                Some(k) => k,
                _ => self.attach_cache.keys().filter(|k| k.0.image == img.image).copied().collect(),
            };
            views.extend(akeys.iter().filter_map(|k| self.attach_cache.remove(k)));
            self.retire_image(img, views, "image destroyed or superseded while descriptors show it");
        }
        if self.texw.watched(id) {
            self.texw.remove(id);
            self.texw.publish();
        }
        self.tex_keys.remove(&id);
        self.fill_info.remove(&id);
        self.held_from.remove(&id);
        self.lazy.remove(&id);
        for p in PLANES {
            if let Some(t) = self.twins.remove(&(id, p)) {
                // The twin goes with its depth texture, once the GPU is past them.
                let views = self.take_views(t.image);
                self.retire_image(Img { image: t.image, mem: t.mem, desc: t.desc, fmt: t.fmt, bpp: 0, layers: 1, mips: 1, depth: false, base: 0 }, views, "depth twin destroyed while descriptors show it");
                self.inflight_temps.push((self.serial + 1, vec![t.buf]));
            }
        }
        self.twin_slots.retain(|_, v| v.0 != id);
        self.texback_gone(id);
        self.targets.remove(id);
        self.naming.remove(&id);
        crate::slotwrite::destroyed(id, self.frame_no);
        self.unnamed.remove(id);
        self.buffers.remove(&id);
        self.pipelines.remove(&id);
        // A pipeline being made for it is dropped when it comes (`collect_made`).
        self.making.remove(&id);
        self.pipe_failed.remove(&id);
        self.hold.gone(id);
        self.rect_refused.remove(&id);
    }

    fn slot_read(&mut self, v: &SlotView) {
        self.slot_read_at(v.addr);
    }
    fn barrier(&mut self, b: &[frame::d3d::ResBarrier]) {
        use frame::d3d::ResBarrier as B;
        // D3D12 states: these bits are write states; any other non-zero state only reads.
        const WRITES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000;
        let read_only = |s: u32| s != 0 && s & WRITES == 0;
        let needed = b.iter().any(|x| match *x {
            // A split barrier's BEGIN_ONLY half needs no synchronisation; its END_ONLY half does.
            B::Transition { flags, .. } if flags & 1 != 0 => false,
            // Read state to read state: no memory hazard and no write to order against.
            B::Transition { before, after, .. } if read_only(before) && read_only(after) => false,
            _ => true,
        });
        self.sync_stats.title_barriers += 1; self.tlcap_barrier(b);
        if needed {
            self.need_barrier = true;
        } else {
            self.sync_stats.title_barriers_skipped += 1;
        }
    }
    fn barrier_groups(&mut self, g: &[frame::d3d::BarrierGroup]) {
        self.need_barrier = true; self.tlcap_groups(g);
        self.sync_stats.title_barriers += 1;
    }
    fn sync(&mut self, _a: u32, _b: u32, _c: u64, _d: u64) {
        self.need_barrier = true; self.tlcap_groups(&[]);
        self.sync_stats.title_syncs += 1;
    }
    fn write_view(&mut self, v: &SlotView) {
        self.write_slot(v);
    }

    fn set_heaps(&mut self, h: &[Id]) {
        self.rec.bound_heaps.clear();
        self.rec.bound_heaps.extend_from_slice(h);
        self.rec.cbv_heap_start = h.iter().filter_map(|i| self.heaps.get(i)).find(|x| x.kind == 0).map_or(0, |x| x.start);
    }
    fn set_pipeline(&mut self, p: Id) {
        self.rec.cur_pipeline = p;
    }
    fn set_root_constants(&mut self, stage: Stage, slot: u32, offset: u32, values: &[u32]) {
        self.rec.set_root_constants(stage, slot, offset, values);
    }
    fn set_root_table(&mut self, stage: Stage, slot: u32, handle: u64) {
        self.rec.set_root_table(stage, slot, handle);
    }
    fn set_root_view(&mut self, stage: Stage, slot: u32, address: u64) {
        if let Some(c) = crate::envc!("VKB_COVER").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
            && address <= c && c < address + (1 << 24)
        {
            eprintln!("[cover] root view {stage:?}{slot} = {address:#x} (<=16MiB before {c:#x}) pipeline {:#x}", self.rec.cur_pipeline);
        }
        self.rec.set_root_view(stage, slot, address);
    }

    fn set_targets(&mut self, t: &[TargetRef], depth: Option<TargetRef>) {
        self.rec.targets.clear();
        self.rec.targets.extend_from_slice(t);
        self.targets.bound(t.iter().chain(depth.as_ref()).map(|r| r.resource), self.frame_no);
        // The read-only planes of the DSV: the draws' depth writes and stencil write mask
        // (`pipestate::ListState::record`, as vkd3d-proton command.c:15350).
        let ro = depth.as_ref().and_then(|d| d.desc).map_or((false, false), |w| viewdesc::dsv_read_only(&w));
        self.rec.list_state.dsv_read_only = ro;
        if let Some(d) = &depth {
            self.depth_written(d.resource, [!ro.0, !ro.1]);
        }
        self.rec.depth_target = depth;
    }
    fn set_viewports(&mut self, v: &[frame::d3d::Viewport]) {
        self.rec.viewports.clear();
        self.rec.viewports.extend_from_slice(v);
    }
    fn set_scissors(&mut self, r: &[frame::d3d::Rect]) {
        self.rec.scissors.clear();
        self.rec.scissors.extend_from_slice(r);
    }
    fn set_topology(&mut self, t: u32) {
        self.rec.topology = t;
    }
    fn set_stencil_ref(&mut self, r: u32) {
        self.rec.list_state.stencil_ref = r;
    }
    fn set_depth_bounds(&mut self, min: f32, max: f32) {
        self.pstate.set_bounds(min, max);
        self.rec.list_state.depth_bounds = [min, max];
    }

    fn clear_rtv(&mut self, t: TargetRef, color: [f32; 4], rects: &[frame::d3d::Rect]) {
        self.clear_color(t, color, rects);
    }
    fn clear_dsv(&mut self, t: TargetRef, flags: u32, depth: f32, stencil: u8, rects: &[frame::d3d::Rect]) {
        self.clear_depth(t, flags, depth, stencil, rects);
    }

    fn draw(&mut self, vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32) {
        self.draw_call(DrawCall::Draw { vertex_count, instance_count, start_vertex, start_instance });
    }
    fn draw_indexed(&mut self, index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32) {
        self.draw_call(DrawCall::Indexed { index_count, instance_count, start_index, base_vertex, start_instance });
    }
    fn set_vertex_buffers(&mut self, first: u32, views: &[frame::d3d::VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(s) = self.rec.vertex_views.get_mut(first as usize + i) {
                *s = Some(*v);
            }
        }
    }
    fn set_index_buffer(&mut self, view: Option<frame::d3d::IndexView>) {
        self.rec.index_view = view;
    }
    fn set_blend_factor(&mut self, f: Option<[f32; 4]>) {
        self.rec.list_state.blend_constants = f.unwrap_or([1.0; 4]);
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)` as victory-gpu's list.rs takes it: `x`
    /// groups; one whose group count is in GPU memory (indirect) is dropped there too.
    fn dispatch_mesh_x(&mut self, groups: u32, _flags: u64, indirect: u64, _payload: u64) {
        if indirect != 0 {
            self.fail("indirect DispatchMeshX dropped (as on the D3D12 path)", || format!("{indirect:#x}"));
            return;
        }
        self.dispatch_mesh(groups, 1, 1);
    }

    /// `DispatchMesh(x, y, z)`: the title's mesh programs are one-dimensional and take `x` groups only,
    /// as victory-gpu's list.rs `dispatch_mesh` -> draw.rs `DispatchMesh(x, 1, 1)` (y and z counted when not 1,
    /// there warned once); the indirect records likewise (clamp.comp, shore-jar).
    fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        if y != 1 || z != 1 {
            self.fail("mesh dispatch with y or z groups not 1 (run as x, 1, 1)", || format!("{x} {y} {z}"));
        }
        self.draw_call(DrawCall::Mesh { x, y: 1, z: 1 });
    }

    fn execute_indirect(&mut self, sig: Id, max: u32, args: Id, args_offset: u64, count: Id, count_offset: u64) {
        let Some(cb) = self.cb else { return };
        let cb = self.pre_op(cb, INDIRECT_CLASS);
        let Some(&kind) = self.signatures.get(&sig) else {
            self.fail("ExecuteIndirect with an unknown signature", || format!("{sig:#x}"));
            return;
        };
        if max != 1 {
            self.fail("ExecuteIndirect with max != 1 (first record only)", || format!("max {max}"));
        }
        // The count buffer, as victory-gpu's clamp reads it: a count of 0 runs the record empty.
        let count_address = if count != 0 {
            match self.buffers.get(&count).and_then(|&(b, _)| self.tm.as_ref().and_then(|t| t.locate(b + count_offset))) {
                Some(l) => l.device_address,
                None => {
                    self.fail("ExecuteIndirect count buffer over memory that is not committed (record runs as written)", || format!("{count:#x}+{count_offset:#x}"));
                    0
                }
            }
        } else {
            0
        };
        let Some(&(base, _)) = self.buffers.get(&args) else {
            self.fail("indirect arguments in an unknown buffer", || format!("{args:#x}"));
            return;
        };
        // The record's own size (D3D12_DRAW_ARGUMENTS 16 B, DRAW_INDEXED 20 B, DISPATCH 12 B).
        let need = match kind {
            IndirectKind::Draw => 16,
            IndirectKind::DrawIndexed => 20,
            _ => 12,
        };
        let Some(loc) = self.span(base + args_offset, need, "indirect arguments past their buffer object run") else {
            self.fail("indirect arguments over memory that is not committed", || format!("{:#x}", base + args_offset));
            return;
        };
        // The clamp reads the record by raw device address: a record cut by its run would be read from another
        // object's bytes, so the op is not run (counted by `span` above; spans review #9).
        if loc.remaining < need {
            return;
        }
        let code = match kind {
            IndirectKind::Draw => 0u32,
            IndirectKind::DrawIndexed => 1,
            IndirectKind::Dispatch | IndirectKind::DispatchSingle => 2,
            IndirectKind::DispatchMesh => 3,
            IndirectKind::Other(t) => {
                self.fail("indirect argument type not supported", || format!("{t}"));
                return;
            }
        };
        if crate::envc!("VKB_TRACE").is_ok() {
            let p = (base + args_offset) as *const u32;
            let w: Vec<u32> = (0..5).map(|i| unsafe { std::ptr::read_volatile(p.add(i)) }).collect();
            eprintln!("[indirect] {kind:?} args {args:#x}+{args_offset:#x} words {w:x?} pipeline {:#x}", self.rec.cur_pipeline);
        }
        let (sbuf, saddr) = {
            let s = self.scratch.as_ref().unwrap();
            (s.buf, s.addr)
        };
        let off = (self.scratch_next % SCRATCH_SLOTS) * 32;
        self.scratch_next += 1;
        let mut pc = [0u8; 32];
        pc[..8].copy_from_slice(&loc.device_address.to_le_bytes());
        pc[8..16].copy_from_slice(&(saddr + off).to_le_bytes());
        pc[16..20].copy_from_slice(&code.to_le_bytes());
        let tag = self.clamp_tags.tag(self.scratch_next, self.rec.cur_pipeline, self.present_no);
        pc[20..24].copy_from_slice(&tag.to_le_bytes());
        pc[24..32].copy_from_slice(&count_address.to_le_bytes());
        if self.marks_on && self.prof_indirect.len() < MK_CAP as usize {
            self.prof_indirect.push((self.rec.cur_pipeline, off, code));
        }
        if self.precise && !self.direct {
            // Under D3D12 rules the arguments are final at the epoch's barrier: clamp them in its prologue.
            self.epoch_clamps.push(pc);
        } else if self.direct {
            // gpu-hints #5 (fork 631400f59/3e04ca0af/15c3d0ea7, "clamp right before it runs"): a
            // draw or dispatch that wrote in this epoch before the op (no title barrier between)
            // ran after the prologue's clamp read the arguments. The prologue takes its place in
            // submission order at the epoch's first indirect op (sync.rs `clamp_prologue`), so the
            // ops at risk are later indirects of the epoch with a draw or dispatch recorded in
            // between. Copies and label writes are epochs of their own (`pre_op_precise`). Counted
            // as an upper bound (the writes may be to other memory), with the pipeline.
            let at_risk = self.clamp_pro.is_some() && self.wrote_after_pro;
            if at_risk {
                let p = self.rec.cur_pipeline;
                self.note("ExecuteIndirect clamped in its epoch's prologue after shader writes in that epoch (args may be read early)", || format!("pipeline {p:#x} kind {kind:?}"));
            }
            // In the epoch's clamp prologue (sync.rs `clamp_prologue`): the arguments are final
            // since the epoch's barrier, and the op keeps its render pass and bindings.
            let (pro, inline) = self.clamp_prologue(cb);
            unsafe {
                self.vk.cmd_push_constants(pro, self.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.vk.cmd_dispatch(pro, 1, 1, 1);
            }
            if inline {
                self.clamp_barrier(pro);
            }
            self.sync_stats.clamps += 1;
            // (owner, reason and removal at `verify_clamp`; dispatches only: a draw's check would end
            // its render pass)
            if at_risk && crate::envc!("VKB_CLAMP_VERIFY").is_ok_and(|v| v == "1") && matches!(kind, IndirectKind::Dispatch | IndirectKind::DispatchSingle) {
                let body = self.cb.unwrap_or(cb);
                self.verify_clamp(body, &pc);
            }
        } else {
            unsafe {
                self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.clamp.0);
                self.vk.cmd_push_constants(cb, self.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.vk.cmd_dispatch(cb, 1, 1, 1);
            }
            self.bound.0 = vk::CommandBuffer::null();
        }
        self.dirty = true;
        if !self.batch {
            self.sync_op(|| "clamp".to_string());
            if let Some(sc) = &self.scratch {
                let w: Vec<u32> = (0..5).map(|i| unsafe { std::ptr::read_volatile((sc.ptr.add(off as usize) as *const u32).add(i)) }).collect();
                // Per-op mode (the live trace frame): the record in title memory now, every op before
                // it having run (the clamp itself runs in the epoch's prologue, later).
                let mut raw = [0u8; 20];
                let ok = crate::live::peek_small(base + args_offset, &mut raw);
                let r: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                let _ = &w;
                eprintln!("[indirect-src] {kind:?} {} {:x?} pipeline {:#x} at {base:#x}+{args_offset:#x} buffer {args:#x}", if ok { "read" } else { "unreadable" }, r, self.rec.cur_pipeline);
            }
            if self.cb.is_none() {
                return;
            }
        }
        let cb = self.cb.unwrap_or(cb);
        let _ = cb;
        match kind {
            IndirectKind::Dispatch | IndirectKind::DispatchSingle => self.dispatch_call(None, Some((sbuf, off))),
            k => self.draw_call(DrawCall::Indirect { kind: k, buffer: sbuf, offset: off }),
        }
        self.indirects += 1;
    }

    fn copy_buffer_region(&mut self, dst: Id, dst_offset: u64, src: Id, src_offset: u64, len: u64) {
        let Some(cb) = self.cb else { return };
        let (Some(&(db, _)), Some(&(sb, _))) = (self.buffers.get(&dst), self.buffers.get(&src)) else {
            self.fail("buffer copy of an unknown buffer", || format!("{dst:#x} <- {src:#x}"));
            return;
        };
        self.copy_memory_range(cb, db + dst_offset, sb + src_offset, len);
    }

    fn resolve_queries(&mut self, _heap: Id, kind: u32, _first: u32, count: u32, buffer: Id, offset: u64) {
        self.resolve_query_data(kind, count, buffer, offset);
    }

    fn write_value(&mut self, address: u64, value: u64, bits: u8) {
        self.write_label(address, value, bits);
    }

    fn copy_memory(&mut self, dst: u64, src: u64, len: u64, _flags: u32) {
        let Some(cb) = self.cb else { return };
        self.copy_memory_range(cb, dst, src, len);
    }

    fn copy_resource(&mut self, dst: Id, src: Id) {
        self.ensure_image(dst, true);
        self.ensure_image(src, true);
        self.used_now(src);
        self.census_copy_dst(dst);
        self.gpu_wrote(dst);
        self.twin_copy_use(dst, src);
        if dst == src {
            // D3D12 requires two different resources; a copy onto itself leaves the bytes as they were, so skipping it is the
            // console's result (Vulkan rejects the overlap, VUID-vkCmdCopyImage-pRegions-00124). Loud: the title broke the rule.
            self.fail("CopyResource onto itself (skipped: the result is unchanged bytes)", || format!("{dst:#x}"));
            return;
        }
        let Some(cb) = self.cb else { return };
        let cb = self.pre_op(cb, "op: copy");
        if let (Some(&(db, dsz)), Some(&(sb, ssz))) = (self.buffers.get(&dst), self.buffers.get(&src)) {
            self.copy_memory_range(cb, db, sb, dsz.min(ssz));
            return;
        }
        let ext = |i: &Img| match i.desc.dimension {
            4 => vk::Extent3D { width: i.desc.width as u32, height: i.desc.height, depth: u32::from(i.desc.depth_or_array) },
            _ => vk::Extent3D { width: i.desc.width as u32, height: i.desc.height.max(1), depth: 1 },
        };
        let (Some(&d), Some(&s)) = (self.images.get(&dst), self.images.get(&src)) else { self.fail("CopyResource of unknown resources", || format!("{dst:#x} <- {src:#x}")); return; };
        if d.depth != s.depth {
            // Depth with colour: each mip and layer of the depth plane through a buffer (copysub.rs).
            for n in 0..d.mips.min(s.mips) * d.layers.min(s.layers) {
                let (m, l) = (n % d.mips.min(s.mips), n / d.mips.min(s.mips));
                let e = ext(&s);
                let r = vk::ImageCopy::default().src_subresource(copysub::sub_layers(s.fmt, s.mips, s.layers, l * s.mips + m)).dst_subresource(copysub::sub_layers(d.fmt, d.mips, d.layers, l * d.mips + m)).extent(vk::Extent3D { width: (e.width >> m).max(1), height: (e.height >> m).max(1), depth: (e.depth >> m).max(1) });
                self.copy_image_region(cb, &s, &d, r);
            }
            self.dirty = true;
            self.sync_op(|| format!("copy resource {dst:#x} <- {src:#x}"));
            return;
        }
        let regions: Vec<_> = (0..d.mips.min(s.mips))
            .map(|m| {
                let sub = |i: &Img| vk::ImageSubresourceLayers::default().aspect_mask(if s.fmt != d.fmt && i.depth { vk::ImageAspectFlags::DEPTH } else { aspect_of(i.fmt, true) }).mip_level(m).layer_count(i.layers.min(d.layers));
                let e = ext(&s);
                vk::ImageCopy::default().src_subresource(sub(&s)).dst_subresource(sub(&d)).extent(vk::Extent3D { width: (e.width >> m).max(1), height: (e.height >> m).max(1), depth: (e.depth >> m).max(1) })
            })
            .collect();
        self.copy_image_regions(cb, &s, &d, &regions);
        self.dirty = true;
        self.sync_op(|| format!("copy resource {dst:#x} <- {src:#x}"));
    }

    fn copy_texture_region(&mut self, dst: Option<TexLoc>, x: u32, y: u32, z: u32, src: Option<TexLoc>, b: Option<frame::d3d::Box3>) {
        let Some(cb) = self.cb else { return };
        if let (Some(d), Some(s)) = (dst, src) {
            self.twin_copy_use(d.resource, s.resource);
        }
        let cb = self.pre_op(self.cb.unwrap_or(cb), "op: copy");
        let (Some(dst), Some(src)) = (dst, src) else { return };
        // An empty source box copies nothing, in every direction (D3D12; vkd3d-proton
        // command.c:11151-11155 returns on `!validate_d3d12_box(src_box)`). Counted: the extents
        // below were plain subtractions of the title's words before.
        if let Some(bx) = b.filter(|bx| matches!(copysub::box_extent(bx), (0, _, _) | (_, 0, _) | (_, _, 0))) {
            self.fail("texture copy with an empty source box (nothing copied)", || format!("{bx:?}: {:#x} <- {:#x}", dst.resource, src.resource));
            return;
        }
        self.ensure_image(dst.resource, true);
        self.ensure_image(src.resource, true);
        self.used_now(src.resource);
        self.census_copy_dst(dst.resource);
        self.gpu_wrote(dst.resource);
        use frame::d3d::TexLocKind::*;
        match (dst.what, src.what) {
            (Subresource(n), Placed { offset, width, height, depth, row_pitch, format }) => {
                let (Some(_), Some(&(base, _))) = (self.images.get(&dst.resource), self.buffers.get(&src.resource)) else {
                    self.fail("texture upload of unknown resources", || format!("{:#x} <- {:#x}", dst.resource, src.resource));
                    return;
                };
                // One GPU range (`upload_source`; memory umem does not back is a rule-32 error).
                let Some((sbuf, soff)) = self.upload_source(base + offset, format, width, height, depth, row_pitch, dst.resource) else {
                    return;
                };
                let img = &self.images[&dst.resource];
                let sub = copysub::sub_layers(img.fmt, img.mips, img.layers, n);
                let bpp = copysub::plane_texel_bytes(img.fmt, sub.aspect_mask).or(fmt::dxgi(format, false).map(|f| f.1)).unwrap_or(img.bpp);
                // The source box: its corner is an offset into the footprint (`footprint_corner`, as
                // vkd3d-proton command.c:9551-9557 adds it; until 2026-11-28 the copy read the
                // footprint's top-left texels whatever the box named, audit A27), its extent the
                // copy's. The corner is counted in the footprint's own format, as the reference's
                // `src_format`; the image's where that format is not mapped.
                let (w, h, d) = b.map_or((width, height, depth), |b| copysub::box_extent(&b));
                let mut corner = 0;
                if let Some(b) = b {
                    if b.right > width || b.bottom > height || b.back > depth.max(1) {
                        // Not valid in D3D12, and its rows would be read past the memory
                        // `upload_source` found for the footprint.
                        self.fail("texture upload with a source box outside its footprint (not copied)", || format!("box {b:?} of {width}x{height}x{depth} into {:#x}", dst.resource));
                        return;
                    }
                    if (b.left, b.top, b.front) != (0, 0, 0) {
                        let (fbc, fbytes) = fmt::dxgi(format, false).map_or((fmt::is_bc(img.fmt), bpp), |f| (fmt::is_bc(f.0), f.1));
                        corner = copysub::footprint_corner(fbc, fbytes, row_pitch, height, (b.left, b.top, b.front));
                        self.note("texture upload with a source box whose corner is not (0, 0, 0) (offset into the footprint)", || format!("box {b:?} of {width}x{height}x{depth} pitch {row_pitch}: +{corner:#x} into {:#x}", dst.resource));
                    }
                }
                let img = &self.images[&dst.resource];
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(soff + corner)
                    .buffer_row_length(if fmt::is_bc(img.fmt) { row_pitch / bpp * 4 } else { row_pitch / bpp })
                    .buffer_image_height(height)
                    .image_subresource(sub)
                    .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: d.max(1) });
                unsafe { self.vk.cmd_copy_buffer_to_image(cb, sbuf, img.image, vk::ImageLayout::GENERAL, &[region]) };
            }
            (Placed { offset, row_pitch, width, height, format, depth }, Subresource(n)) => {
                let (Some(_), Some(&(base, _))) = (self.images.get(&src.resource), self.buffers.get(&dst.resource)) else {
                    self.fail("texture readback of unknown resources", || format!("{:#x} -> {:#x}", src.resource, dst.resource));
                    return;
                };
                self.read_back(cb, src.resource, n, base + offset, (format, width, height, depth, row_pitch), (x, y, z), b);
            }
            (Subresource(dn), Subresource(sn)) => {
                let (Some(&d), Some(&s)) = (self.images.get(&dst.resource), self.images.get(&src.resource)) else {
                    self.fail("texture copy of unknown resources", || format!("{:#x} <- {:#x}", dst.resource, src.resource));
                    return;
                };
                let e = |v: u32| (v >> (sn % s.mips)).max(1);
                let (w, h, dp) = match s.desc.dimension {
                    4 => (e(s.desc.width as u32), e(s.desc.height), e(u32::from(s.desc.depth_or_array))),
                    _ => (e(s.desc.width as u32), e(s.desc.height), 1),
                };
                let (bx, by, bz) = b.map_or((0, 0, 0), |b| (b.left, b.top, b.front));
                let (bw, bh, bd) = b.map_or((w, h, dp), |b| copysub::box_extent(&b));
                let region = vk::ImageCopy::default()
                    .src_subresource(copysub::sub_layers(s.fmt, s.mips, s.layers, sn))
                    .src_offset(vk::Offset3D { x: bx as i32, y: by as i32, z: bz as i32 })
                    .dst_subresource(copysub::sub_layers(d.fmt, d.mips, d.layers, dn))
                    .dst_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
                    .extent(vk::Extent3D { width: bw, height: bh, depth: bd.max(1) });
                self.copy_image_region(cb, &s, &d, region);
            }
            _ => self.fail("texture copy kind not supported", String::new),
        }
        self.dirty = true;
        self.sync_op(|| format!("texture copy {:#x} <- {:#x}", dst.resource, src.resource));
    }

    /// ResolveSubresource. Arguments used: both subresources, clipped to the smaller extent
    /// (`resolve_extent`). Ignored, against the reference: `format`. vkd3d-proton picks the path
    /// from it and the resources' formats (command.c:12755-12810
    /// `d3d12_command_list_resolve_subresource` -> `select_resolve_path(.., format, mode)`), with a
    /// render-pass or compute resolve in the given typed format; here it is vkCmdResolveImage in
    /// the images' own format, and a typeless image is an integer one in vkback (fmt.rs `dxgi`),
    /// which Vulkan resolves by taking one sample, not the average: unresolved edges. Not proven
    /// that the title does this; the note below counts it (audit A28). If it fires: resolve
    /// through a pass with views in `format`.
    fn resolve(&mut self, dst: Id, dst_sub: u32, src: Id, src_sub: u32, format: u32) {
        self.gpu_wrote(dst);
        self.twin_copy_use(dst, src);
        let Some(cb) = self.cb else { return };
        let cb = self.pre_op(cb, "op: copy");
        let (Some(&d), Some(&s)) = (self.images.get(&dst), self.images.get(&src)) else {
            self.fail("resolve of unknown resources", || format!("{dst:#x} <- {src:#x}"));
            return;
        };
        // vkCmdResolveImage takes colour images of one format; others are counted, not recorded (invalid).
        if s.depth || d.depth || s.fmt != d.fmt {
            self.fail("resolve not recorded (depth, or formats differ: needs a render-pass resolve)", || format!("{dst:#x} {:?} <- {src:#x} {:?}", d.fmt, s.fmt));
            return;
        }
        if fmt::is_vk_integer(s.fmt) && !fmt::is_integer(format) {
            self.fail("resolve of an integer-mapped (typeless) image in a format that is not an integer one: one sample taken, not the average", || format!("{dst:#x} <- {src:#x} {:?} (resource format {}), resolve format {format}", s.fmt, s.desc.format));
        }
        let (ss, ds) = (copysub::sub_layers(s.fmt, s.mips, s.layers, src_sub), copysub::sub_layers(d.fmt, d.mips, d.layers, dst_sub));
        let ext = copysub::resolve_extent((s.desc.width as u32, s.desc.height), (d.desc.width as u32, d.desc.height), ss.mip_level, ds.mip_level);
        let r = vk::ImageResolve::default().src_subresource(ss).dst_subresource(ds).extent(ext);
        unsafe { self.vk.cmd_resolve_image(cb, s.image, vk::ImageLayout::GENERAL, d.image, vk::ImageLayout::GENERAL, &[r]) };
        self.dirty = true;
    }

    fn begin_list(&mut self, list: Id, _allocator: Id, pipeline: Id) {
        // A list starts from the default state, as victory-gpu's `State::reset` (draw.rs:960,
        // `*self = State::default(); self.pipeline = pipeline`) and D3D12's Reset: no heaps,
        // roots, buffers or targets, the default viewports, topology, stencil reference and
        // blend factor (D3D12_DEFAULT_BLEND_FACTOR_* = 1.0), and the list's initial pipeline (0:
        // none). An indexed draw before the list's own IASetIndexBuffer used the previous list's
        // buffer, and a dispatch before its own tables would read the previous list's.
        self.rec.reset(pipeline);
        self.status.push(ListStatus { list, ..Default::default() });
        let seq = self.cur_seq;
        if self.tm.as_ref().is_some_and(|t| t.pending_until(seq)) {
            // CPU memory writes must not race batches still running on the GPU.
            self.wait_gpu();
            let t0 = crate::tick::Tick::now();
            if let Some(t) = self.tm.as_mut() {
                t.apply_until(seq);
            }
            self.pf("replay: apply CPU memory writes", t0);
        }
        // Copies of views not on 4 bytes are made afresh in each list (CPU writes between lists
        // pass no barrier the sync epochs count); covers present too, the next frame's reads come
        // in new lists.
        self.exact.stale_all();
        if self.snap.is_none()
            && let Some((a, n)) = crate::envc!("VKB_DIFFBUF").ok().and_then(|v| v.split_once(',').map(|(a, n)| (a.to_owned(), n.to_owned())))
            && let (Ok(a), Ok(n)) = (u64::from_str_radix(a.trim_start_matches("0x"), 16), n.parse::<usize>())
            && self.tm.as_ref().is_some_and(|t| t.is_committed(a, n as u64))
        {
            let mut v = vec![0u8; n];
            for i in 0..n / 4096 {
                unsafe { std::ptr::copy_nonoverlapping((a as usize + i * 4096) as *const u8, v.as_mut_ptr().add(i * 4096), 4096) };
            }
            self.snap = Some((a, v));
        }
        // Live never reads the issues per list (the replay report that did is gone; the non-live branch
        // goes with the other `live == false` paths, TASKS "Retire the file-capture toolchain").
        let issues = if self.live { BTreeMap::new() } else { self.issues.iter().map(|(k, v)| (k.to_owned(), v.n)).collect() };
        self.list_start = (self.dispatches, self.draws, self.indirects, issues);
        // Taped for the recording threads in live batches (tape.rs); per-op mode submits real ones itself.
        self.vk.list_taping.set(self.vk.taping(self.live && self.batch && !self.qstats && self.submitter.is_some()));
        let cb = self.vk.new_cb();
        self.bound.0 = vk::CommandBuffer::null();
        self.cb = Some(cb);
        self.ts(cb);
        self.cb_gen += 1;
        if self.marks_on && self.marks.len() < MK_CAP as usize {
            self.prof_tags.list_start(list);
        }
        self.mark(cb, "other (list start, non-op commands)");
        if self.direct {
            // A list start is a barrier point (its first epoch's prologue in staged mode). Its
            // barrier is a full one, not narrowed to what the previous list recorded since its last
            // barrier: a list's commands then depend on nothing another list's recording left
            // behind, which recording lists on several threads needs (perf-spikes.md hand-off 10,
            // cut 1). GPU cost: at most one wider barrier per list (~200 a present), measured there.
            self.since = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ);
            self.inline_epoch(cb);
        }
    }
    fn end_list(&mut self, _list: Id) {
        self.tlcap_list_end(); self.twins_to_depth();
        self.textures_back();
        let (d0, w0, i0, ref is0) = self.list_start;
        if let Some(st) = self.status.last_mut() {
            st.dispatches = self.dispatches - d0;
            st.draws = self.draws - w0;
            st.indirects = self.indirects - i0;
            for (k, v) in self.issues.iter().filter(|_| !self.live) {
                let d = v.n - is0.get(k).copied().unwrap_or(0);
                if d > 0 {
                    st.issues.insert(k.to_owned(), d);
                }
            }
        }
        self.close_clamps();
        if let Some(cb) = self.cb.take() {
            if self.precise && !(self.direct && self.epoch_copies.is_empty() && self.epoch_clamps.is_empty()) {
                self.close_epoch(cb);
            } else {
                self.end_pass(cb);
                self.mark(cb, "end");
                self.ts(cb);
                self.vk.end(cb);
                self.ended.push(cb);
            }
        }
    }
    fn submit(&mut self, _queue: Id, lists: &[Id]) {
        if self.ended.is_empty() || self.lost {
            return;
        }
        let mut cbs = std::mem::take(&mut self.ended);
        // The setup work (image init, uploads, fills) goes first, in the same submission.
        let setup = self.take_setup();
        if let Some((first, _)) = &setup {
            cbs.splice(0..0, first.iter().copied());
        }
        let seq = self.cur_seq;
        if crate::envc!("VKB_TRACE").is_ok() {
            eprintln!("[submit] lists {:x?}", lists);
        }
        self.bump_serial();
        // Taped lists go to the recording threads now; the submission waits for them (tape.rs).
        let tapes = self.vk.take(&cbs, self.serial, self.timeline);
        let r = if self.submitter.is_some() && self.batch {
            self.vk.pending.borrow_mut().extend(tapes);
            self.held.borrow_mut().0.extend_from_slice(&cbs);
            self.held.borrow_mut().1 = self.serial;
            self.flush_held();
            Ok(())
        } else {
            self.flush_held();
            let t0 = crate::tick::Tick::now();
            let mut real = cbs.clone();
            tape::resolve(&mut real, tapes.as_slice());
            let r = self.d.submit(&real, Some((self.timeline, self.serial)), vk::Fence::null());
            self.pf("rec: vkQueueSubmit", t0);
            r
        };
        if let Err(e) = r {
            eprintln!("[submit] FAILED for lists {:x?}: {e}", lists);
            self.note("submit failed (device lost?)", || format!("{lists:x?}: {e}"));
            self.lost = true;
            // The timeline never reaches a serial that was not submitted: queue signals take the
            // last one submitted, so the title's fences still move (with nothing drawn).
            self.serial -= 1;
            return;
        }
        self.vk.ledger.submitted(&cbs, self.serial);
        self.inflight.push((self.serial, cbs));
        if let Some((_, temps)) = setup {
            self.inflight_temps.push((self.serial, temps));
        }
        self.submits += 1;
        if !self.batch || crate::envc!("VKB_PEEK").is_ok() {
            self.wait_gpu();
        }
        if self.stage_head > STAGE_SIZE / 2 {
            // The staging ring restarts only when nothing can still read it.
            self.wait_gpu();
            self.stage_head = 0;
        }
        self.retire();
        if let Ok(p) = crate::envc!("VKB_PEEK") {
            for a in p.split(',') {
                if let Ok(a) = u64::from_str_radix(a.trim_start_matches("0x"), 16) {
                    if !self.tm.as_ref().is_some_and(|t| t.is_committed(a, 24)) {
                        eprintln!("[peek] {a:#x} not committed");
                        continue;
                    }
                    let w: Vec<u32> = (0..6).map(|i| unsafe { std::ptr::read_volatile((a as *const u32).add(i)) }).collect();
                    eprintln!("[peek] seq {seq} {a:#x}: {w:x?}");
                }
            }
        }
    }

    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.dispatch_call(Some((x, y, z)), None);
    }
}

impl VulkanBackend {
    /// `DispatchX(x, y, z, flags)`: flag 0x20 counts threads, not groups (victory-gpu draw.rs
    /// `THREAD_DIMENSIONS`); the other flags mean nothing to the host.
    pub fn dispatch_x(&mut self, x: u32, y: u32, z: u32, flags: u32) {
        const THREAD_DIMENSIONS: u32 = 0x20;
        if flags & THREAD_DIMENSIONS != 0 {
            self.rec.counted_threads = Some([x, y, z]);
        }
        self.dispatch_call(Some((x, y, z)), None);
        self.rec.counted_threads = None;
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        if let Some(w) = self.workers.as_ref() {
            w.close();
        }
        if let Some(path) = self.pcache_path.as_ref().filter(|_| self.pcache_off.is_none()) {
            let _ = pipejob::save_cache(&self.d.dev, self.pcache, path);
        }
        // The helper writes the descriptor buffers freed below.
        self.aside_join();
        unsafe {
            // Our queue, not the whole device: umem's bind thread owns the sparse queue and
            // vkDeviceWaitIdle would race it (issue #38). umem's own drop waits for its binds
            // before it frees the memory they name.
            // The queue is the submission thread's too: under its lock, as `dev.rs` waits (external sync).
            {
                let _q = crate::dev::queue_lock();
                let _ = self.d.dev.queue_wait_idle(self.d.queue);
            }
            self.vk.shutdown();
            for (_, p) in self.built.drain() {
                self.d.dev.destroy_pipeline(p.pipeline, None);
                self.d.dev.destroy_pipeline_layout(p.layout, None);
                self.d.dev.destroy_descriptor_set_layout(p.set2_layout, None);
                for s in p.samplers {
                    self.d.dev.destroy_sampler(s, None);
                }
            }
            for v in self.buffer_views.drain(..) {
                self.d.dev.destroy_buffer_view(v, None);
            }
            for v in self.attach_views.drain(..) {
                self.d.dev.destroy_image_view(v, None);
            }
            self.attach_of.clear();
            for (_, v) in self.attach_cache.drain() {
                self.d.dev.destroy_image_view(v, None);
            }
            for (_, views, img) in self.retired.drain(..) {
                for v in views {
                    self.d.dev.destroy_image_view(v, None);
                }
                if let Some(i) = img {
                    self.d.dev.destroy_image(i.image, None);
                    self.d.dev.free_memory(i.mem, None);
                }
            }
            self.views_of.clear();
            for (_, v) in self.views.drain() {
                self.d.dev.destroy_image_view(v, None);
            }
            for (_, i) in self.images.drain() {
                self.d.dev.destroy_image(i.image, None);
                self.d.dev.free_memory(i.mem, None);
            }
            for b in [self.strides.take(), self.zero_buf.take(), self.fill_zeros.take()].into_iter().flatten() {
                self.d.free_buf(b);
            }
            self.arena_of.clear();
            self.arena.destroy(&self.d.dev);
            for (b, _) in [self.fill_ring.take(), self.run_ring.take(), self.upload_ring.take()].into_iter().flatten() {
                self.d.free_buf(b);
            }
            self.tm = None;
            self.wait_gpu();
            for b in std::mem::take(&mut self.setup_temps) {
                self.d.free_buf(b);
            }
            self.d.free_buf(std::mem::replace(&mut self.dbuf0, Buf { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut(), size: 0, addr: 0 }));
            if let Some((old0, canary)) = self.sentinel.take() {
                self.d.free_buf(old0);
                self.d.free_buf(canary);
            }
            if let Some(m) = &self.d.keep {
                m.set_reader_timeline(vk::Semaphore::null());
            }
            self.d.dev.destroy_semaphore(self.timeline, None);
            self.d.dev.destroy_pipeline(self.clamp.0, None);
            self.d.dev.destroy_pipeline_layout(self.clamp.1, None);
            if let Some(b) = self.clamp_rep.take() {
                self.d.free_buf(b);
            }
            if let Some(b) = self.flat_past.take() {
                self.d.free_buf(b);
            }
            if let Some(b) = self.scratch.take() {
                self.d.free_buf(b);
            }
            self.d.dev.destroy_pipeline_layout(self.pipe_layout, None);
            for l in self.set_layouts {
                self.d.dev.destroy_descriptor_set_layout(l, None);
            }
            for s in self.heap_samplers.drain(..) {
                self.d.dev.destroy_sampler(s, None);
            }
            for s in &self.samplers {
                self.d.dev.destroy_sampler(*s, None);
            }
        }
    }
}


/// victory-gpu `sampler::console`: the console's 27-word sampler description as the D3D12 13-word one.
fn console_sampler(words: &[u32; 27]) -> [u32; 13] {
    let (mag, min, mip, mode) = (words[1], words[2], words[3], words[5]);
    let linear = |f: u32| u32::from(f == 1 || f == 3);
    let aniso = mag >= 2 || min >= 2;
    let compare = words[16];
    let compares = (2..=7).contains(&compare);
    let reduction = match mode {
        1 => 2,
        2 => 3,
        _ => u32::from(compares),
    };
    // victory-gpu `sampler::Fields::host`: anisotropic with point mips (Vulkan has it, so its
    // `aniso_point_mip` is true here), LODs made finite, max at least min, and no mip filter
    // clamping sampling to the minimum LOD.
    let filter = if aniso { 0x54 | u32::from(mip == 2) } else { linear(min) << 4 | linear(mag) << 2 | u32::from(mip == 2) };
    let lod = |w: u32, fallback: f32| {
        let v = f32::from_bits(w);
        if v.is_nan() { fallback } else { v.clamp(-f32::MAX, f32::MAX) }
    };
    let min_lod = lod(words[9], 0.0);
    let max_lod = if mip == 0 { min_lod } else { lod(words[10], min_lod).max(min_lod) };
    let bias = f32::from_bits(words[11]);
    let bias = if bias.is_nan() { 0.0 } else { bias.clamp(-16.0, 15.99) };
    // Address modes outside 1..=5 become clamp, as there (victory-gpu sampler.rs `address_mode`). The
    // console's encoding of these words is not proven (the reference's 1..=5 are D3D12's enum): a value
    // outside it is a rule-32 error, so a title that uses another encoding shows up at once.
    let address = |m: u32| {
        if (1..=5).contains(&m) {
            m
        } else {
            umem::loud::fail("console sampler address mode outside 1..5 (clamp taken)", || format!("vkback: mode {m}; sampler words {words:x?}"));
            3
        }
    };
    if aniso && !(1..=16).contains(&words[13]) {
        // victory-gpu `Fields::host` clamps to 1..=16 too; a log2 encoding would land here (rule 32).
        umem::loud::fail("console sampler anisotropy outside 1..16 (clamped)", || format!("vkback: anisotropy word {}; sampler words {words:x?}", words[13]));
    }
    [
        reduction << 7 | filter,
        address(words[6]),
        address(words[7]),
        address(words[8]),
        bias.to_bits(),
        if aniso { words[13].clamp(1, 16) } else { 1 },
        if reduction == 1 { compare } else { 1 },
        words[17],
        words[18],
        words[19],
        words[20],
        min_lod.to_bits(),
        max_lod.to_bits(),
    ]
}

/// victory-gpu's `resource::pc_format`: the console's depth formats 118-120 as the PC's 45-47.
fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// About the bytes an image takes (no padding or alignment).
/// Block-compressed formats: `bpp` is bytes per 4x4 block (as the copies use it), so the sides count
/// in blocks; texels counted as blocks made BC images 16 times too large (mem_report showed 104 GB in
/// a 6.4 GB arena, and the idle sweep freed a sixteenth of what it meant to).
fn img_bytes(i: &Img) -> u64 {
    let d = &i.desc;
    let side = |v: u64| if fmt::is_bc(i.fmt) { v.max(1).div_ceil(4) } else { v.max(1) };
    let b = side(d.width >> i.base) * side(u64::from(d.height >> i.base)) * u64::from(d.depth_or_array.max(1)) * u64::from(i.bpp.max(1)) * u64::from(d.samples.max(1));
    if i.mips > 1 { b * 4 / 3 } else { b }
}

fn half_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1f;
    let m = f32::from(h & 0x3ff);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => if m == 0.0 { s * f32::INFINITY } else { f32::NAN },
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(i32::from(e) - 15),
    }
}

/// The bytes of a `watch_view_address` view: a constant view's size, a placed buffer's size (resource word 4).
fn watch_view_len(d: &str) -> Option<u64> {
    if let Some(rest) = d.strip_prefix("Constant { address: ") {
        return rest.split("size: ").nth(1)?.trim_end_matches(['}', ' ']).parse().ok();
    }
    let res = d.split("resource: [").nth(1)?;
    res.split(", ").nth(4)?.parse().ok()
}

/// The title address a slot view's debug text names, for [`VulkanBackend::watch_dump`]: a
/// Constant's `address`, a Placed buffer view's desc words 10/11 (dimension 1 only).
fn watch_view_address(d: &str) -> Option<u64> {
    if let Some(rest) = d.strip_prefix("Constant { address: ") {
        return rest.split(',').next()?.trim().parse().ok();
    }
    let rest = d.strip_prefix("Placed { unordered: ")?;
    let desc = rest.split("desc: [").nth(1)?;
    let w: Vec<u64> = desc.trim_end_matches([']', '}', ' ']).split(", ").filter_map(|x| x.parse().ok()).collect();
    let res = rest.split("resource: [").nth(1)?;
    let dim: u64 = res.split(", ").next()?.parse().ok()?;
    (dim == 1 && w.len() > 11).then(|| w[10] | w[11] << 32 & 0xff_0000_0000)
}

#[cfg(test)]
mod t255_tests {
    /// The t255 layout is the translator's (single source: victory-shader `emit::shader`).
    #[test]
    fn slot_tables_match_the_translator() {
        use victory_shader::emit::{SLOT_STRIDES_BYTES, SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
        assert_eq!(super::SLOT_STRIDES_COUNT, u64::from(SLOT_STRIDES_COUNT));
        assert_eq!(super::VIEW_ADDRESSES, u64::from(VIEW_ADDRESSES));
        assert_eq!(super::SLOT_STRIDES_BYTES, u64::from(SLOT_STRIDES_BYTES));
        assert_eq!(super::RAW_TWIN, victory_shader::emit::VKBACK_RAW_VIEWS);
    }
}

/// The descriptor kind a buffer view range is bound as (`descjob::Ctx::view_range`): each has its own device limit.
#[derive(Clone, Copy, Debug)]
enum RangeKind {
    Storage,
    Uniform,
    /// A texel buffer view with elements of this many bytes.
    Texel(u32),
}
