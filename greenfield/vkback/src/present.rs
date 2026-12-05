//! Live present into the title's own window. winex11 keeps each HWND's X window in the window
//! property `__wine_x11_whole_window` (winex11 window.c `whole_window_prop`); the PE side reads it
//! (victory-gpu vklive) and hands it over (`OP_LIVE_WINDOW`, [`set_game_window`]). Here, as winex11
//! does for a Vulkan surface (window.c `create_client_window`), a child X window is made inside it,
//! on a connection of our own, and a swapchain on the shared device shows the title's present
//! source in it. Input stays Wine's: the child selects no input, so the X server delivers keys and
//! the mouse to the whole window, as for winex11's own client window.
//!
//! Only winex11: with winewayland the property is not set and nothing is shown (the PE side logs
//! it). See docs/learnings/present.md (VIctory-learnings).
use crate::dev::Dev;
use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};

mod blend;
mod line;
mod lookback;
mod overlay;
mod scale;
mod shot;
mod xcb;

/// What a present shows: the title's frame (with the compile line over it for a moment after a
/// wait, `line`), or the last one shown with the compile line over it (`pipewait`).
pub enum Source<'a> {
    Title {
        src: vk::Image,
        w: u32,
        h: u32,
        fmt: vk::Format,
        overlay: Option<(vk::Image, u32, u32, vk::Format)>,
        line: Option<(&'a str, usize, usize)>,
    },
    Overlay { text: &'a str, done: usize, total: usize },
}

/// The X window of the title's HWND (0: none known yet), from the PE side.
static GAME_WINDOW: AtomicU64 = AtomicU64::new(0);

/// The PE side's `OP_LIVE_WINDOW`: the title's window is now X window `window`.
pub fn set_game_window(window: u64) {
    GAME_WINDOW.store(window, Relaxed);
}

/// The presenter for the game window of the moment, made at the first present that has one.
#[derive(Default)]
pub struct Window {
    presenter: Option<Presenter>,
    /// The X window a presenter could not be made for (tried again once the PE side names another).
    failed_for: u64,
    /// Presents with no game window known (logged once).
    no_window: u64,
    errors: u64,
    last_error: Option<std::time::Instant>,
    /// A mark (hotkey.rs) whose screenshot the presenter has not taken yet: (mark number, title present).
    mark: Option<(u32, u64)>,
}

impl Window {
    /// Mark `n` (hotkey.rs) at title present `present`: the next title frame shown is copied out in its
    /// own submission and written by the `vkback-mark` thread (never waited for here).
    pub fn mark_next(&mut self, n: u32, present: u64) {
        self.mark = Some((n, present));
    }

    /// Shows `what` (a title frame in GENERAL layout) in the game window: whether it was shown. Never waits for
    /// the window: a frame that finds no free swapchain image, or a minimised window, is skipped.
    /// The blit's submission and vkQueuePresent go to `run` (the backend's `queue_call`: the
    /// submission thread, behind the frame's work).
    pub fn show(&mut self, d: &Dev, run: &dyn Fn(Box<dyn FnOnce() + Send>), what: Source, log: &mut dyn FnMut(&str)) -> bool {
        let want = GAME_WINDOW.load(Relaxed);
        if self.presenter.as_ref().is_some_and(|p| p.parent != want) {
            log(&format!("vkback live: the title's window is now X window {want:#x}; the presenter moves there"));
            self.presenter = None;
        }
        if want == 0 {
            self.no_window += 1;
            if self.no_window == 1 {
                log("vkback live: no game window known (the PE side sends it in standalone, over winex11 only); frames are not shown until it comes");
            }
            return false;
        }
        if self.presenter.is_none() {
            if self.failed_for == want {
                return false;
            }
            match Presenter::new(d, want, log) {
                Ok(p) => self.presenter = Some(p),
                Err(e) => {
                    self.failed_for = want;
                    log(&format!("vkback live: no presenter for the game window {want:#x}: {e}; frames are not shown until the PE side names another window"));
                    return false;
                }
            }
        }
        let p = self.presenter.as_mut().unwrap();
        if let Some(m) = self.mark.take() {
            p.mark_req = Some(m);
            if let Some(l) = p.lookback.as_mut() {
                l.dump(m.0, log);
            }
        }
        let skipped = p.skipped;
        match p.show(d, run, what, log) {
            Ok(()) => p.skipped == skipped,
            Err(Gone) => {
                log(&format!("vkback live: the game window {want:#x} is gone; frames are not shown until the PE side names another"));
                self.failed_for = want;
                self.presenter = None;
                false
            }
            Err(Failed(e)) => {
                // Every failure, at most one line a second.
                self.errors += 1;
                if self.last_error.is_none_or(|t| t.elapsed().as_secs() >= 1) {
                    self.last_error = Some(std::time::Instant::now());
                    log(&format!("vkback live: present failed ({} so far): {e}", self.errors));
                }
                false
            }
        }
    }
}

enum ShowError {
    /// The game window was destroyed.
    Gone,
    Failed(String),
}
use ShowError::{Failed, Gone};

impl From<String> for ShowError {
    fn from(e: String) -> Self {
        Failed(e)
    }
}

struct Presenter {
    x: &'static xcb::Xcb,
    conn: *mut xcb::Conn,
    /// The queue presents and blits are submitted on; waited on at teardown instead of the device.
    queue: vk::Queue,
    /// The game window (Wine's whole window) and our child in it.
    parent: u64,
    child: u32,
    /// False while the game window is unmapped (minimised): frames are not shown then.
    mapped: bool,
    /// X errors on our connection, by (major request, error code): each kind logged once.
    x_errors: std::collections::HashMap<(u8, u8), u64>,
    surface_fn: ash::khr::surface::Instance,
    swap_fn: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    extent: vk::Extent2D,
    acquire: vk::Semaphore,
    /// Per swapchain image: signalled by its blit, waited for by its present (vkd3d-proton swapchain.c
    /// `vk_release_semaphores[swapchain_index]`, :2635/:3028). One semaphore for all images was signalled
    /// again by the next blit while the present engine could still be waiting on it; an image's own one
    /// is free again once that image is acquired again (its present is done then).
    done: Vec<vk::Semaphore>,
    fence: vk::Fence,
    /// The last blit's fence is not waited for yet (it is polled at the next show, never waited for).
    in_flight: bool,
    /// The presents handed to the submission thread and their results (`Queued`).
    out: Arc<(Mutex<Out>, Condvar)>,
    /// Presents skipped: no swapchain image free right away, the previous blit not done, or the
    /// window minimised.
    skipped: u64,
    cb: vk::CommandBuffer,
    presented: u64,
    /// The present id of the last present handed over (VK_KHR_present_id; 0: none yet). Ids rise
    /// across swapchains, as the extension asks of one surface's presents.
    present_id: u64,
    /// With present waits on and the latency trace on: the `vkback-shown` thread that learns when
    /// each frame reached the display (`shown`).
    shown: Option<std::sync::mpsc::Sender<Shown>>,
    /// The swapchain's device: freed with the presenter.
    dev: ash::Device,
    /// The presenter's own command pool, for `cb` alone. Made, used (reset, record) and destroyed
    /// on the thread that calls `Window::show` (the renderer); the submission thread only submits
    /// `cb` (vkQueueSubmit needs no pool synchronisation). Before cmdpool-2 `cb` came from the
    /// renderer's `Dev::pool`, which is legal only while both stay on one thread; with its own pool
    /// the presenter is out of `Dev::pool`'s recycling, trims and ledger (cbpool.rs) altogether.
    pool: vk::CommandPool,
    /// The swapchain's format.
    format: vk::Format,
    /// With the compile hold on (`keep`): a copy of the last title frame shown, as composed into
    /// the swapchain image (GENERAL layout; made at the first frame, again after a resize), and
    /// whether it holds one yet. The overlay shows it under the line.
    keep: bool,
    held: Option<(vk::Image, vk::DeviceMemory)>,
    held_full: bool,
    /// The line's pixels, read by the blend draw (rewritten only once `fence` says the last
    /// present is done).
    panel: Option<crate::dev::Buf>,
    /// The overlay's blend draw for the swapchain of the moment (none: it could not be made; the
    /// held frame is shown without the line, said once on stderr).
    blend: Option<blend::Blend>,
    /// The area-filter downscale (scale.rs); none: not made, the bilinear blit is used.
    scale: Option<scale::Scale>,
    /// The swapchain's colour space (logged with the title frame's format).
    color_space: vk::ColorSpaceKHR,
    /// The title frame's (size, format) last logged.
    src_seen: Option<(u32, u32, vk::Format)>,
    /// Screenshots (shot.rs): the mark not taken yet (hotkey.rs; taken at the next title frame), the
    /// readback buffers (made with the swapchain while `VKB_LIVE_SHOT` is set, host-cached), and the copy
    /// recorded in the last blit, handed to the writer threads by the first present that finds its fence done.
    mark_req: Option<(u32, u64)>,
    ring: Vec<Arc<shot::ReadBuf>>,
    pending: Option<shot::Taken>,
    /// `VKB_TLCAP`: the last shown frames, dumped by a mark (lookback.rs).
    lookback: Option<lookback::Lookback>,
}

/// A request file (`<shot>.rdc`) asks for N frames in a row when it holds the number
/// N (empty: one). After one is done: how many are left, if any. (`<shot>.req` is read by shot.rs.)
pub fn count_left(req: &std::path::Path) -> Option<u32> {
    let n: u32 = std::fs::read_to_string(req).ok()?.trim().parse().unwrap_or(1);
    (n > 1).then(|| n - 1)
}

impl Presenter {
    fn new(d: &Dev, parent: u64, log: &mut dyn FnMut(&str)) -> Result<Presenter, String> {
        let x = xcb::Xcb::load()?;
        let parent32 = u32::try_from(parent).map_err(|_| format!("{parent:#x} is no X window id"))?;
        unsafe {
            // DISPLAY is Wine's own (the process's environment): the same server as the window.
            let conn = (x.connect)(std::ptr::null(), std::ptr::null_mut());
            if (x.has_error)(conn) != 0 {
                (x.disconnect)(conn);
                return Err("xcb_connect failed (DISPLAY?)".into());
            }
            let (w, h) = match x.size(conn, parent32) {
                Ok(s) => s,
                Err(code) => {
                    (x.disconnect)(conn);
                    return Err(format!("the game window cannot be read (X error {code})"));
                }
            };
            // Size changes and unmaps (minimise) of the game window come to us as events.
            x.watch(conn, parent32);
            let child = x.child(conn, parent32, w, h);
            (x.map_window)(conn, child);
            (x.flush)(conn);
            log(&format!("vkback live: presenting into the game window {parent:#x} ({w}x{h}) through our child window {child:#x}"));
            let mut p = Presenter {
                x,
                conn,
                queue: d.queue,
                parent,
                child,
                mapped: true,
                x_errors: Default::default(),
                surface_fn: ash::khr::surface::Instance::new(&d.entry, &d.instance),
                swap_fn: ash::khr::swapchain::Device::new(&d.instance, &d.dev),
                surface: vk::SurfaceKHR::null(),
                swapchain: vk::SwapchainKHR::null(),
                images: vec![],
                extent: vk::Extent2D { width: w, height: h },
                acquire: vk::Semaphore::null(),
                done: vec![],
                fence: vk::Fence::null(),
                in_flight: false,
                out: Default::default(),
                skipped: 0,
                cb: vk::CommandBuffer::null(),
                presented: 0,
                present_id: 0,
                shown: None,
                dev: d.dev.clone(),
                pool: vk::CommandPool::null(),
                format: vk::Format::UNDEFINED,
                keep: true,
                held: None,
                held_full: false,
                panel: None,
                blend: None,
                scale: match scale::Scale::new(d) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        log(&format!("vkback live: {e}; the title frame is shrunk with the bilinear blit"));
                        None
                    }
                },
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
                src_seen: None,
                mark_req: None,
                ring: vec![],
                pending: None,
                lookback: lookback::Lookback::new(d, log),
            };
            // From here on Drop frees what was made.
            let xs = ash::khr::xcb_surface::Instance::new(&d.entry, &d.instance);
            p.surface = xs
                .create_xcb_surface(&vk::XcbSurfaceCreateInfoKHR::default().connection(conn.cast()).window(child), None)
                .map_err(|e| format!("xcb surface: {e}"))?;
            if !p.surface_fn.get_physical_device_surface_support(d.phys, d.family, p.surface).unwrap_or(false) {
                return Err("queue family cannot present to the surface".into());
            }
            let sem = || d.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| e.to_string());
            p.acquire = sem()?;
            p.fence = d.dev.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
            p.pool = d
                .dev
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(d.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                .map_err(|e| e.to_string())?;
            p.cb = d.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(p.pool).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
            p.recreate(d)?;
            if d.present_wait && crate::lat::on() {
                p.shown = shown(ash::khr::present_wait::Device::new(&d.instance, &d.dev), p.out.clone());
            }
            Ok(p)
        }
    }

    fn recreate(&mut self, d: &Dev) -> Result<(), String> {
        // No present of the old swapchain may still be on its way to the queue.
        self.settle();
        unsafe {
            // Only at a size change (or a stale swapchain): the old swapchain's images may still be
            // presented, and without VK_EXT_swapchain_maintenance1 only an idle queue says they
            // are done. Wait on our own queue, not the device: umem's bind thread uses the sparse
            // queue at the same time, and vkDeviceWaitIdle would race it (issue #38).
            // Under the queue lock: the submission thread submits to this queue too (external sync).
            {
                let _q = crate::dev::queue_lock();
                let _ = d.dev.queue_wait_idle(d.queue);
            }
            self.free_held();
            // The device is idle: the last blit's copy is done.
            if let Some(t) = self.pending.take() {
                shot::done(t);
            }
            let caps = self.surface_fn.get_physical_device_surface_capabilities(d.phys, self.surface).map_err(|e| e.to_string())?;
            let extent = if caps.current_extent.width != u32::MAX { caps.current_extent } else { self.extent };
            if extent.width == 0 || extent.height == 0 {
                return Err("window has no size".into());
            }
            let formats = self.surface_fn.get_physical_device_surface_formats(d.phys, self.surface).map_err(|e| e.to_string())?;
            let f = formats
                .iter()
                .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
                .or(formats.first())
                .copied()
                .ok_or("no surface format")?;
            let (mode, count) = present_mode(&caps);
            let old = self.swapchain;
            let ci = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(count)
                .image_format(f.format)
                .image_color_space(f.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::COLOR_ATTACHMENT)
                .pre_transform(caps.current_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(mode)
                .clipped(true)
                .old_swapchain(old);
            self.swapchain = self.swap_fn.create_swapchain(&ci, None).map_err(|e| format!("swapchain: {e}"))?;
            if old != vk::SwapchainKHR::null() {
                self.swap_fn.destroy_swapchain(old, None);
            }
            self.images = self.swap_fn.get_swapchain_images(self.swapchain).map_err(|e| e.to_string())?;
            eprintln!("vkback live: swapchain {}x{} {mode:?}, {} images (asked {count}, surface minimum {})", extent.width, extent.height, self.images.len(), caps.min_image_count);
            // The device is idle (above): no present waits on the old ones.
            for s in self.done.drain(..) {
                d.dev.destroy_semaphore(s, None);
            }
            for _ in 0..self.images.len() {
                self.done.push(d.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| e.to_string())?);
            }
            self.extent = extent;
            self.format = f.format;
            self.color_space = f.color_space;
            self.size_ring(d);
            // The device is idle (above): no present uses the old draw's views.
            self.blend = None;
            if self.keep {
                match blend::Blend::new(&d.dev, &self.images, f.format) {
                    Ok(b) => self.blend = Some(b),
                    Err(e) => eprintln!("vkback live: overlay blend draw not made ({e}); the held frame is shown without the line"),
                }
            }
        }
        Ok(())
    }

    /// With `VKB_LIVE_SHOT`: readback buffers that hold the swapchain image (made here, on a swapchain
    /// change, so a shot costs no allocation; one 2560x1440 frame is 14.7 MB). One the writer threads still
    /// read is replaced in the ring and freed when they let go (`shot::ReadBuf` drop).
    fn size_ring(&mut self, d: &Dev) {
        if shot::base().is_none() {
            return;
        }
        let need = u64::from(self.extent.width) * u64::from(self.extent.height) * 4;
        self.ring.retain(|b| b.buf.size >= need);
        while self.ring.len() < shot::RING {
            match shot::ReadBuf::new(d, need) {
                Ok(b) => self.ring.push(b),
                Err(e) => {
                    eprintln!("vkback live: screenshot buffer not made ({e}); {} of {} in the ring", self.ring.len(), shot::RING);
                    break;
                }
            }
        }
    }

    /// The held copy goes (the device is idle: no present reads it).
    fn free_held(&mut self) {
        if let Some((img, mem)) = self.held.take() {
            unsafe {
                self.dev.destroy_image(img, None);
                self.dev.free_memory(mem, None);
            }
        }
        self.held_full = false;
    }

    /// The held copy, made at its first use (moved to GENERAL in `cb`).
    unsafe fn held_image(&mut self, d: &Dev, cb: vk::CommandBuffer) -> Result<vk::Image, String> {
        if let Some((img, _)) = self.held {
            return Ok(img);
        }
        unsafe {
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(self.format)
                .extent(vk::Extent3D { width: self.extent.width, height: self.extent.height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
            let img = d.dev.create_image(&ci, None).map_err(|e| format!("held frame image: {e}"))?;
            let mem = match d.alloc(d.dev.get_image_memory_requirements(img), vk::MemoryPropertyFlags::DEVICE_LOCAL, false) {
                Ok(m) => m,
                Err(e) => {
                    d.dev.destroy_image(img, None);
                    return Err(format!("held frame memory: {e}"));
                }
            };
            if let Err(e) = d.dev.bind_image_memory(img, mem, 0) {
                d.dev.destroy_image(img, None);
                d.dev.free_memory(mem, None);
                return Err(format!("held frame bind: {e}"));
            }
            self.held = Some((img, mem));
            let b = vk::ImageMemoryBarrier::default()
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(img)
                .subresource_range(color_range());
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[b]);
            Ok(img)
        }
    }

    /// Records the picture into swapchain image `dst` (left in TRANSFER_DST_OPTIMAL): the title's
    /// frame letterboxed (and into the held copy), or the held copy with the compile line over it.
    unsafe fn compose(&mut self, d: &Dev, cb: vk::CommandBuffer, idx: usize, dst: vk::Image, what: &Source) -> Result<(), String> {
        let range = color_range();
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(dst)
            .subresource_range(range);
        // The held copy was read or written by earlier presents' transfers on this queue.
        let held_b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::TRANSFER_READ).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        let tt = |cb| unsafe {
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::TRANSFER_READ);
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
        };
        let black = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] };
        let (ew, eh) = (self.extent.width, self.extent.height);
        unsafe {
            match *what {
                Source::Title { src, w, h, fmt, overlay, line } => {
                    // Keep the aspect ratio: letterbox into the window.
                    let (ww, wh) = (ew as f32, eh as f32);
                    let s = (ww / w as f32).min(wh / h as f32);
                    let (bw, bh) = (((w as f32 * s) as i32).max(1), ((h as f32 * s) as i32).max(1));
                    let (ox, oy) = ((ww as i32 - bw) / 2, (wh as i32 - bh) / 2);
                    // A shrink or two-plane composite goes through the compute area filter (scale.rs);
                    // single-plane same-size/enlargement or unsampleable sources stay on the blit.
                    let shrink = (bw as u32) < w || (bh as u32) < h;
                    let ov_flags = overlay.and_then(|(_, _, _, ofmt)| scale::flags_for(d, ofmt));
                    let base_flags = if shrink || overlay.is_some() { scale::flags_for(d, fmt) } else { None };
                    let flags = match (base_flags, overlay, ov_flags) {
                        (Some(bf), Some(_), Some(of)) => Some(bf | 4 | ((of & 1) << 3)),
                        (Some(bf), None, _) => Some(bf),
                        _ => None,
                    };
                    let filter = match (self.scale.as_mut(), flags) {
                        (Some(sc), Some(_)) => match sc.prepare(d, cb, src, fmt, overlay.map(|(oi, _, _, ofmt)| (oi, ofmt)), bw as u32, bh as u32) {
                            Ok(()) => true,
                            Err(e) => {
                                eprintln!("vkback live: {e}; this frame is shrunk with the bilinear blit");
                                false
                            }
                        },
                        _ => false,
                    };
                    let src_b = vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(if filter { vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ } else { vk::AccessFlags::TRANSFER_READ })
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(src)
                        .subresource_range(range);
                    // The title's last write to the frame (and optional overlay plane) -> the filter's read (or the blit's).
                    let to = if filter { vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER } else { vk::PipelineStageFlags::TRANSFER };
                    if let (true, Some((ov_img, _, _, _))) = (filter, overlay) {
                        let ov_b = vk::ImageMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .image(ov_img)
                            .subresource_range(range);
                        d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, to, vk::DependencyFlags::empty(), &[held_b], &[], &[to_dst, src_b, ov_b]);
                    } else {
                        d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, to, vk::DependencyFlags::empty(), &[held_b], &[], &[to_dst, src_b]);
                    }
                    if let Some(sc) = self.scale.as_mut() {
                        sc.stamp_begin(cb);
                    }
                    let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
                    let (from, from_layout, from_size, filter_kind) = if filter {
                        (self.scale.as_ref().unwrap().image(), vk::ImageLayout::GENERAL, (bw, bh), vk::Filter::NEAREST)
                    } else {
                        (src, vk::ImageLayout::GENERAL, (w as i32, h as i32), if shrink || (bw as u32, bh as u32) != (w, h) { vk::Filter::LINEAR } else { vk::Filter::NEAREST })
                    };
                    let blit = vk::ImageBlit::default()
                        .src_subresource(layers)
                        .src_offsets([vk::Offset3D::default(), vk::Offset3D { x: from_size.0, y: from_size.1, z: 1 }])
                        .dst_subresource(layers)
                        .dst_offsets([vk::Offset3D { x: ox, y: oy, z: 0 }, vk::Offset3D { x: ox + bw, y: oy + bh, z: 1 }]);
                    d.dev.cmd_clear_color_image(cb, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &black, &[range]);
                    let mut held = None;
                    if self.keep {
                        // The same picture into the held copy: one more clear and copy a frame
                        // (window-sized, a fraction of a millisecond of GPU time).
                        match self.held_image(d, cb) {
                            Ok(h) => {
                                d.dev.cmd_clear_color_image(cb, h, vk::ImageLayout::GENERAL, &black, &[range]);
                                held = Some(h);
                            }
                            // Deliberate: the overlay then shows a dark screen under the line.
                            Err(e) => {
                                self.keep = false;
                                eprintln!("vkback live: {e}; the compile line is shown over a dark screen");
                            }
                        }
                    }
                    if filter {
                        let ov_dim = overlay.map_or((0, 0), |(_, ow, oh, _)| (ow, oh));
                        self.scale.as_ref().unwrap().record(cb, (w, h), (bw as u32, bh as u32), flags.unwrap(), ov_dim);
                        // The filter's write -> the copies' read, and the clears -> the copies.
                        let b = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
                        d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
                    } else {
                        tt(cb);
                    }
                    d.dev.cmd_blit_image(cb, from, from_layout, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[blit], filter_kind);
                    if let Some(h) = held {
                        d.dev.cmd_blit_image(cb, from, from_layout, h, vk::ImageLayout::GENERAL, &[blit], filter_kind);
                        self.held_full = true;
                    }
                    if let Some(sc) = self.scale.as_mut() {
                        sc.stamp_end(cb);
                    }
                    // The line stays on for a moment after a wait (pipewait `LINGER`); the held copy
                    // above is the clean picture.
                    if let Some((text, done, total)) = line {
                        self.draw_line(d, cb, idx, dst, text, done, total)?;
                    }
                }
                Source::Overlay { text, done, total } => {
                    d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[held_b], &[], &[to_dst]);
                    match self.held.filter(|_| self.held_full) {
                        Some((held, _)) => {
                            let region = vk::ImageCopy::default()
                                .src_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                                .dst_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                                .extent(vk::Extent3D { width: ew, height: eh, depth: 1 });
                            d.dev.cmd_copy_image(cb, held, vk::ImageLayout::GENERAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
                        }
                        None => d.dev.cmd_clear_color_image(cb, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &black, &[range]),
                    }
                    self.draw_line(d, cb, idx, dst, text, done, total)?;
                }
            }
        }
        Ok(())
    }

    /// The game window's events since the last frame: our child follows its size, a minimise
    /// stops showing, a destroy ends the presenter.
    fn follow(&mut self, d: &Dev, log: &mut dyn FnMut(&str)) -> Result<(), ShowError> {
        let seen = xcb::drain(self.x, self.conn, self.parent as u32);
        for e in seen.errors {
            let n = self.x_errors.entry(e).or_default();
            *n += 1;
            if *n == 1 {
                log(&format!("vkback live: X error {} on request {} of our window connection (each kind logged once)", e.1, e.0));
            }
        }
        if seen.destroyed {
            return Err(Gone);
        }
        if let Some(m) = seen.mapped {
            self.mapped = m;
        }
        if let Some((w, h)) = seen.size
            && (w, h) != (self.extent.width, self.extent.height)
        {
            self.x.resize(self.conn, self.child, w, h);
            // The size must be the server's before the surface's extent is asked for (Mesa asks on
            // the same connection, so a round trip after the request is enough).
            let _ = self.x.size(self.conn, self.child);
            self.recreate(d)?;
            log(&format!("vkback live: the game window is now {w}x{h}; swapchain made again"));
        }
        Ok(())
    }

    /// Waits until the presents handed over have run (or were dropped with the thread).
    fn settle(&self) {
        let mut g = lock_out(&self.out.0);
        while g.queued > 0 || g.waiting > 0 {
            g = self.out.1.wait(g).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// What this frame is shot for (shot.rs): an open `.req`, a mark, a `.src` dump; the buffers lent.
    /// Atomics and a ring lookup; only a `.src` dump allocates (its buffer, timed in its line).
    fn take_shot(&mut self, d: &Dev, (src, w, h, fmt): (vk::Image, u32, u32, vk::Format), log: &mut dyn FnMut(&str)) -> Option<shot::Taken> {
        let base = shot::base()?;
        let title = src != vk::Image::null();
        let mark = if title { self.mark_req.take() } else { None };
        let req = shot::want_req();
        let src_dump = title && shot::take_src();
        if mark.is_none() && !req && !src_dump {
            return None;
        }
        let (ew, eh) = (self.extent.width, self.extent.height);
        let need = u64::from(ew) * u64::from(eh) * 4;
        let buf = (mark.is_some() || req).then(|| self.ring.iter().find(|b| b.free_for(need)).cloned()).flatten();
        if let Some(b) = &buf {
            b.lend();
        }
        let mut outs = vec![];
        let mut k = None;
        if req {
            if buf.is_some() {
                let (n, last) = shot::take_req();
                k = Some(n);
                outs.push(shot::Out::Ppm { k: n, path: format!("{}-{n}.ppm", base.display()).into(), last });
            } else {
                shot::late(log);
            }
        }
        if let Some((n, present)) = mark {
            let path: std::path::PathBuf = format!("{}-mark{n}.png", base.display()).into();
            if buf.is_some() {
                log(&format!("vkback mark {n}: screenshot of shown frame {} (title present {present}) {ew}x{eh} copied in its present submission -> {}", self.presented + 1, path.display()));
                outs.push(shot::Out::Png { n, path });
            } else {
                log(&format!("vkback mark {n}: no screenshot (no free readback buffer of {ew}x{eh}: {} in the ring)", self.ring.len()));
            }
        }
        let src = if src_dump {
            let texel = shot::texel(fmt);
            let t0 = std::time::Instant::now();
            match shot::ReadBuf::new(d, u64::from(w) * u64::from(h) * texel) {
                Ok(b) => {
                    b.lend();
                    let k = k.unwrap_or_else(shot::next_number);
                    log(&format!("vkback shot: source dump of shown frame {} ({w}x{h} {fmt:?}) recorded; its buffer took {:.1} ms to make", self.presented + 1, t0.elapsed().as_secs_f64() * 1e3));
                    Some(shot::Src { buf: b, w, h, texel, fmt, path: format!("{}-{k}.src.bin", base.display()).into(), req: base.with_extension("src") })
                }
                Err(e) => {
                    log(&format!("vkback shot: ERROR no buffer for the source dump ({e}); the .src request is dropped"));
                    shot::src_failed();
                    None
                }
            }
        } else {
            None
        };
        let buf = if outs.is_empty() {
            if let Some(b) = buf {
                b.unlend();
            }
            None
        } else {
            buf
        };
        if buf.is_none() && src.is_none() {
            return None;
        }
        let bgra = matches!(self.format, vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB);
        Some(shot::Taken { buf, w: ew, h: eh, bgra, outs, src, req: req.then(|| base.with_extension("req")), shown: self.presented + 1, cost_us: 0.0 })
    }

    fn show(&mut self, d: &Dev, run: &dyn Fn(Box<dyn FnOnce() + Send>), what: Source, log: &mut dyn FnMut(&str)) -> Result<(), ShowError> {
        // The title frame's source (for a source dump); none for the overlay.
        let (src, w, h, fmt) = match what {
            Source::Title { src, w, h, fmt, .. } => (src, w, h, fmt),
            Source::Overlay { .. } => (vk::Image::null(), 0, 0, vk::Format::UNDEFINED),
        };
        // The last present's outcome (it ran on the submission thread since).
        let (submitted, presented) = {
            let mut g = lock_out(&self.out.0);
            (g.submitted.take(), g.presented.take())
        };
        if let Some(e) = submitted {
            return Err(Failed(format!("present submit: {e}")));
        }
        match presented {
            Some(vk::Result::ERROR_OUT_OF_DATE_KHR) | Some(vk::Result::SUBOPTIMAL_KHR) => self.recreate(d)?,
            Some(e) => return Err(Failed(format!("present: {e}"))),
            None => {}
        }
        self.follow(d, log)?;
        if !self.mapped {
            self.skipped += 1;
            return Ok(());
        }
        unsafe {
            let props = d.instance.get_physical_device_format_properties(d.phys, fmt);
            if src != vk::Image::null() && !props.optimal_tiling_features.contains(vk::FormatFeatureFlags::BLIT_SRC) {
                return Err(Failed(format!("present source format {fmt:?} cannot be blitted")));
            }
            // The submission thread still has the last present (`Queued::run`): its vkQueueSubmit
            // takes `fence` and its vkQueuePresentKHR takes `swapchain`, and both parameters must be
            // externally synchronized (Vulkan spec, "Threading Behavior"), so neither the fence check
            // nor the acquire below may run beside it. Not waited for either, for the reason the
            // fence check gives: this frame is not shown. While it is queued its fence cannot be
            // signaled yet, so only the time between its submit and its present's return skips a
            // frame that the fence check alone would have shown.
            if lock_out(&self.out.0).queued > 0 {
                self.skipped += 1;
                return Ok(());
            }
            // The previous blit (and the frame before it on this queue) is done long since, as a
            // rule; its semaphores and command buffer are free again after this.
            if self.in_flight {
                // Not done yet (it runs behind the frames before it on the queue): this frame is
                // not shown rather than waited for. Waiting here held the renderer for up to 1.8 s
                // behind a slow GPU frame (greenfield/main-cpu g26, latency trace).
                if !d.dev.get_fence_status(self.fence).unwrap_or(true) {
                    self.skipped += 1;
                    return Ok(());
                }
                d.dev.reset_fences(&[self.fence]).map_err(|e| e.to_string())?;
                self.in_flight = false;
                if let Some(t) = self.pending.take() {
                    shot::done(t);
                }
                if let Some(sc) = self.scale.as_mut() {
                    sc.collect(log, "filter");
                }
            }
            let ov_desc = match what {
                Source::Title { overlay: Some((_, ow, oh, ofmt)), .. } => format!(" + overlay {ow}x{oh} {ofmt:?}"),
                _ => String::new(),
            };
            if src != vk::Image::null() && self.src_seen != Some((w, h, fmt)) {
                self.src_seen = Some((w, h, fmt));
                log(&format!(
                    "vkback live: presented title frame {w}x{h} {fmt:?}{ov_desc} (display-encoded values, averaged in linear light: {}), window {}x{} {:?} {:?}; shrink: {}",
                    match scale::flags_for(d, fmt) {
                        Some(0) => "float taken as linear",
                        Some(2) => "sRGB format, decoded by the sampler",
                        Some(_) => "UNORM decoded with the sRGB curve",
                        None => "not sampleable",
                    },
                    self.extent.width,
                    self.extent.height,
                    self.format,
                    self.color_space,
                    if self.scale.is_none() { "bilinear blit (no area filter)" } else { "area filter" },
                ));
            }
            // Never wait for the window: the title's fences are answered on this thread. No free
            // image now means this frame is not shown (live4-w2: up to 0.5 s per present waiting).
            let idx = match self.swap_fn.acquire_next_image(self.swapchain, 0, self.acquire, vk::Fence::null()) {
                Ok((i, _)) => i,
                Err(vk::Result::TIMEOUT) | Err(vk::Result::NOT_READY) => {
                    self.skipped += 1;
                    return Ok(());
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::SUBOPTIMAL_KHR) => {
                    self.recreate(d)?;
                    return Ok(());
                }
                Err(e) => return Err(Failed(format!("acquire: {e}"))),
            };
            let dst = self.images[idx as usize];
            let cb = self.cb;
            d.dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).map_err(|e| e.to_string())?;
            d.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
            let range = color_range();
            self.compose(d, cb, idx as usize, dst, &what)?;
            if let Some(l) = self.lookback.as_mut() {
                l.record(d, cb, src, w, h, fmt);
            }
            // Screenshots (shot.rs): this frame's copies ride in its own submission; timed for the shot's line.
            let t_shot = std::time::Instant::now();
            let mut taken = self.take_shot(d, (src, w, h, fmt), log);
            if let Some(sd) = taken.as_ref().and_then(|t| t.src.as_ref()) {
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
                d.dev.cmd_copy_image_to_buffer(cb, src, vk::ImageLayout::GENERAL, sd.buf.buf.buf, &[region]);
            }
            let mut last = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            if let Some(b) = taken.as_ref().and_then(|t| t.buf.as_ref()) {
                let to_src = vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .image(dst)
                    .subresource_range(range);
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                    .image_extent(vk::Extent3D { width: self.extent.width, height: self.extent.height, depth: 1 });
                d.dev.cmd_copy_image_to_buffer(cb, dst, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, b.buf.buf, &[region]);
                last = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            }
            if taken.is_some() {
                // The fence alone does not make the copies visible to the host (spec, "Host Access to Device
                // Memory Objects" / the fence note: its access scope holds device accesses only).
                let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
            }
            let to_present = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::empty())
                .old_layout(last)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(dst)
                .subresource_range(range);
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::DependencyFlags::empty(), &[], &[], &[to_present]);
            d.dev.end_command_buffer(cb).map_err(|e| e.to_string())?;
            // On the submission thread, after the frame's work (`Queued::run`).
            lock_out(&self.out.0).queued += 1;
            self.present_id += 1;
            let job = Queued {
                id: d.present_wait.then_some(self.present_id),
                shown: self.shown.clone(),
                dev: d.dev.clone(),
                swap_fn: self.swap_fn.clone(),
                queue: d.queue,
                cb,
                acquire: self.acquire,
                done: self.done[idx as usize],
                fence: self.fence,
                swapchain: self.swapchain,
                idx,
                out: self.out.clone(),
            };
            run(Box::new(move || job.run()));
            self.in_flight = true;
            if let Some(t) = taken.as_mut() {
                t.cost_us = t_shot.elapsed().as_secs_f64() * 1e6;
            }
            self.pending = taken;
            self.presented += 1;
        }
        Ok(())
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        self.settle();
        unsafe {
            // The swapchain's images may still be presented (see `recreate`). Our own queue, not
            // the device: the bind thread owns the sparse queue (issue #38).
            // Under the queue lock, as in `recreate`.
            {
                let _q = crate::dev::queue_lock();
                let _ = self.dev.queue_wait_idle(self.queue);
            }
            self.free_held();
            // The device is idle: a recorded copy is done; the ring goes with the presenter (a buffer the
            // writer threads still read is freed when they let go).
            if let Some(t) = self.pending.take() {
                shot::done(t);
            }
            self.ring.clear();
            self.blend = None;
            self.scale = None;
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swap_fn.destroy_swapchain(self.swapchain, None);
            }
            if self.surface != vk::SurfaceKHR::null() {
                self.surface_fn.destroy_surface(self.surface, None);
            }
            for s in std::iter::once(self.acquire).chain(self.done.drain(..)) {
                if s != vk::Semaphore::null() {
                    self.dev.destroy_semaphore(s, None);
                }
            }
            if self.fence != vk::Fence::null() {
                self.dev.destroy_fence(self.fence, None);
            }
            if self.pool != vk::CommandPool::null() {
                // Its command buffer with it.
                self.dev.destroy_command_pool(self.pool, None);
            }
            if let Some(b) = self.panel.take() {
                self.dev.destroy_buffer(b.buf, None);
                self.dev.free_memory(b.mem, None);
            }
            // Gone already if the game window was destroyed (an error event nobody reads then).
            (self.x.destroy_window)(self.conn, self.child);
            (self.x.flush)(self.conn);
            (self.x.disconnect)(self.conn);
        }
    }
}

/// The presents handed to the submission thread: how many have not run yet, and the outcome of
/// the last one (taken at the next show).
#[derive(Default)]
struct Out {
    queued: u32,
    /// Presents the `vkback-shown` thread still waits for (a swapchain is destroyed only once none are).
    waiting: u32,
    submitted: Option<vk::Result>,
    presented: Option<vk::Result>,
}

/// One present for the submission thread: the blit's submission, then vkQueuePresent on the
/// semaphore it signals, both under the queue lock, as `show` did on the renderer before. The
/// renderer keeps acquire and recording: acquire never waits (timeout 0) and runs only once no
/// `Queued` is left (`Out::queued`, as the swapchain needs external synchronization), and the
/// command buffer, semaphores and fence are reused only once `fence` says the blit is done.
struct Queued {
    /// The present id (VK_KHR_present_id), when present waits are on.
    id: Option<u64>,
    /// The `vkback-shown` thread, told of each present that went out.
    shown: Option<std::sync::mpsc::Sender<Shown>>,
    dev: ash::Device,
    swap_fn: ash::khr::swapchain::Device,
    queue: vk::Queue,
    cb: vk::CommandBuffer,
    acquire: vk::Semaphore,
    done: vk::Semaphore,
    fence: vk::Fence,
    swapchain: vk::SwapchainKHR,
    idx: u32,
    out: Arc<(Mutex<Out>, Condvar)>,
}

fn lock_out(m: &Mutex<Out>) -> std::sync::MutexGuard<'_, Out> {
    umem::lockwait::lock(m).unwrap_or_else(|p| p.into_inner())
}

impl Queued {
    fn run(self) {
        let waits = [self.acquire];
        let stages = [vk::PipelineStageFlags::TRANSFER];
        let cbs = [self.cb];
        let signals = [self.done];
        let si = vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cbs).signal_semaphores(&signals);
        // Not `dev::submit_on`: the blit reads vkback's own image, no title memory, so it
        // needs no sparse-bind wait (and umem's unbinds need not wait for it).
        let q = crate::dev::queue_lock();
        let r = unsafe { self.dev.queue_submit(self.queue, &[si], self.fence) };
        let t0 = crate::lat::now_ns();
        let p = r.is_ok().then(|| {
            let sc = [self.swapchain];
            let ix = [self.idx];
            let ids = [self.id.unwrap_or(0)];
            let mut pid = vk::PresentIdKHR::default().present_ids(&ids);
            let mut info = vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&sc).image_indices(&ix);
            if self.id.is_some() {
                info = info.push_next(&mut pid);
            }
            unsafe { self.swap_fn.queue_present(self.queue, &info) }
        });
        drop(q);
        let t1 = crate::lat::now_ns();
        // The present call's own time (FIFO must not make it wait for the display: Mesa's X11 WSI hands
        // FIFO presents to its own queue thread; a long call here would hold the submission thread).
        if crate::lat::on() {
            crate::lat::ev_at(t1, "qpcall", self.id.unwrap_or(0), (t1 - t0) / 1000);
            crate::lat::ev_at(t1, "qpresent", self.idx as u64, self.id.unwrap_or(0));
        }
        // Latency trace (`qpresent` above): when the frame really went to the display (the renderer's "present" is when it
        // handled the title's Present; this one follows the frame's submissions on the submission thread,
        // so a stall there, e.g. a long sparse bind flush, shows as a display gap). In-memory buffer, the
        // trace's writer thread writes it (rule 31); the submission thread only appends a line.
        let mut g = lock_out(&self.out.0);
        if let (Some(id), Some(tx), Some(Ok(_))) = (self.id, self.shown.as_ref(), p) {
            g.waiting += 1;
            if tx.send(Shown { swapchain: self.swapchain, id, at: t1 }).is_err() {
                g.waiting -= 1;
            }
        }
        g.submitted = r.err();
        // Suboptimal (Ok(true)) is shown on as before; out of date makes the swapchain again at the next show.
        g.presented = p.and_then(|p| p.err());
    }
}

impl Drop for Queued {
    /// Run or dropped with the thread: no longer queued either way.
    fn drop(&mut self) {
        let mut g = lock_out(&self.out.0);
        g.queued -= 1;
        self.out.1.notify_all();
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
}

/// The present mode and image count (user decision 2026-11-29: vsync for console parity, never the
/// double-buffered snap). FIFO (always offered, spec): no tearing, every frame waits for a refresh,
/// and a frame that misses one is shown at the next refresh of the display (165 Hz here: ~6 ms
/// steps), not at the next multiple of the title's interval, because nothing holds the title to the
/// display: the renderer acquires with timeout 0 and the present runs on the submission thread.
/// FIFO_RELAXED would show a late frame at once and tear; MAILBOX/IMMEDIATE (before 2026-11-29)
/// showed each frame the moment it was done, so uneven frame times reached the screen 1:1 (windowed,
/// KWin composited them at its refresh anyway: boat old1/fifo1 2026-11-29 measured the same display
/// intervals). The title window is full screen (victory-hle lifecycle.rs `full_screen`), so KWin runs
/// the display with VRR (CRTC VRR_ENABLED 1, fs1): FIFO then shows each frame when it is ready inside
/// the screen's range (48-165 Hz here; below it amdgpu repeats frames). See learnings present.md.
/// Images: the surface's minimum but at least 3 (one shown, one queued for the next refresh, one being
/// composed), plus one so a burst of two frames inside one refresh never finds none free (a skipped
/// frame is a frame lost). The console flips at vblank too (PresentX), its title paces itself with
/// the frame interval (frame.rs), as here.
fn present_mode(caps: &vk::SurfaceCapabilitiesKHR) -> (vk::PresentModeKHR, u32) {
    let max = if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count };
    (vk::PresentModeKHR::FIFO, (caps.min_image_count.max(3) + 1).min(max))
}

/// One present the `vkback-shown` thread waits for.
struct Shown {
    swapchain: vk::SwapchainKHR,
    id: u64,
    /// When vkQueuePresent returned (ns, CLOCK_MONOTONIC).
    at: u64,
}

/// The `vkback-shown` thread (latency trace on, present waits enabled): waits for each present
/// (vkWaitForPresentKHR, made to be called from another thread than the present) and writes `onscreen id
/// us` into the latency trace, us = from vkQueuePresent's return to the display. The display-interval
/// distribution (tools/frec/frames.py) is read from these. Off the title, renderer, submission and
/// present paths (rule 31): it only waits and appends a trace line. A swapchain is destroyed only once
/// it waits for none (`settle`).
fn shown(pw: ash::khr::present_wait::Device, out: Arc<(Mutex<Out>, Condvar)>) -> Option<std::sync::mpsc::Sender<Shown>> {
    let (tx, rx) = std::sync::mpsc::channel::<Shown>();
    std::thread::Builder::new()
        .name("vkback-shown".into())
        .spawn(move || {
            while let Ok(s) = rx.recv() {
                // A second is far past any refresh: a present not shown by then is reported, not waited for.
                let r = unsafe { pw.wait_for_present(s.swapchain, s.id, 1_000_000_000) };
                let t = crate::lat::now_ns();
                match r {
                    Ok(()) => crate::lat::ev_at(t, "onscreen", s.id, t.saturating_sub(s.at) / 1000),
                    Err(e) => crate::lat::ev_at(t, "shownerr", s.id, e.as_raw().unsigned_abs() as u64),
                }
                let mut g = lock_out(&out.0);
                g.waiting -= 1;
                out.1.notify_all();
            }
        })
        .ok()?;
    Some(tx)
}
