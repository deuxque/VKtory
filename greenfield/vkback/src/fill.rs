//! Texture fills: the GPU detile of title memory into an image (runs, staging, buffer-to-image
//! copies) and the upload of contents the CPU detiled.

use crate::{aspect_of, arena, dev, hash_bytes, FillWork, Img, VulkanBackend, GPU_FILLED, GPU_UNFILLED};
use ash::vk;

/// A texture's shape for its detile runs: dimensions, width, height, depth, layers, mips, format, swizzle, first
/// mip, samples: everything `TextureInfo::console_texture` builds the layout from, plus the first level held.
pub(crate) type RunShape = (u32, u32, u32, u32, u32, u32, u32, Option<u32>, u32, u32);

/// How [`VulkanBackend::gpu_fill_prepare`] ended. The two refusals are told apart so that the caller
/// tries again only where that can help (audit A1: one `false` for both, and no caller tried again).
pub(crate) enum Prepared {
    /// The fill's work is in `rec`.
    Yes,
    /// Not on the GPU, whatever its memory holds: no title memory behind it, no contents, a shape
    /// whose runs the pass cannot take (counted where found). Trying again changes nothing.
    Never,
    /// Not now: part of its memory is not umem's at this moment (counted where found). The
    /// backing ranges of the parts that are, for the write matching (`TexWatch::set_dev`). Tried
    /// again later (`TexWatch::refused`).
    NotNow(Vec<(u64, u64)>),
    /// Not now: the fill ring is full and the caller (a refill, `defer`) keeps the texture's last
    /// contents rather than wait for the GPU. Nothing was recorded or allocated for it.
    Busy,
}

/// `VKB_FILL_PARTIAL` (ab, default on; `0` = off). Owner: vram-3 (row 5). Reason: a texture fill was refused whole
/// when any byte of the texture's memory was not mapped (470-590k "refill refused for now" per boat run, 8-10k
/// first fills without contents): the texture showed an older fill, or for a first fill the arena memory's last
/// tenant, until every page was there, while the title streams a texture's small levels first and clamps its views
/// to them (ResourceMinLODClamp). On: the pages that are mapped are read and the others read as zeros, as
/// victory-gpu fills a partly mapped texture (texture.rs `Staging::fill`: "the pages that are there, zeros for the
/// others", zeros from one shared buffer in card memory, a36df7d2a), and read again when its memory is reported
/// written or after `texwatch::PARTIAL_EVERY` presents. A refill none of whose memory is mapped (streamed out)
/// keeps its last contents. Off: refused whole, as before. Kept as a switch at the merge into greenfield/main
/// (merge-1129, rule 28) although on is measured better (vram-3: texture-seconds with no contents 6,032 -> 0): the
/// user's parity question (do the zeros match what the console reads from unmapped pages? vram-3.md "Parity
/// question") is open until a counter says whether partly filled textures are sampled where zeros stand.
/// Removal: when that counter answers it (on becomes plain code, or zeros give way to what the console reads).
pub(crate) fn partial_fill_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envc!("VKB_FILL_PARTIAL").map_or(true, |v| v.trim() != "0"))
}

/// A texture's title address and console size (0, 0 when it is not filled from title memory).
pub(crate) fn address_of(info: &frame::texture::TextureInfo) -> u64 {
    match info.source {
        frame::texture::Source::TitleMemory { address, .. } => address,
        _ => 0,
    }
}

pub(crate) fn tiled_of(info: &frame::texture::TextureInfo) -> u64 {
    match info.source {
        frame::texture::Source::TitleMemory { tiled_bytes, .. } => tiled_bytes,
        _ => 0,
    }
}

/// How a partly mapped texture's held levels lie against its unmapped bytes (`pieces`, `ZERO_PIECE` where not
/// mapped): 0 = only levels larger than every level that is there are missing; 1 = a level smaller than one that is
/// there is missing (a hole), 2 = the smallest level (the tail) missing too, 3 = only padding missing, 4 = no layout.
fn partial_shape(info: &frame::texture::TextureInfo, pieces: &[(u64, u64, u64)]) -> usize {
    let Some(levels) = info.level_ranges() else { return 4 };
    let gap = |a: u64, b: u64| pieces.iter().any(|&(s, n, d)| d == ZERO_PIECE && s < b && a < s + n);
    let held: Vec<u32> = info.subresources.iter().map(|s| s.mip).collect();
    let missing: Vec<u32> = held.iter().copied().filter(|&m| levels.get(m as usize).is_some_and(|&(a, b)| gap(a, b))).collect();
    let Some(&smallest_missing) = missing.iter().max() else { return 3 };
    if held.iter().max() == Some(&smallest_missing) {
        return 2;
    }
    // Only the largest: every held level up to the smallest missing one is missing.
    if held.iter().filter(|&&m| m <= smallest_missing).all(|m| missing.contains(m)) { 0 } else { 1 }
}

/// The device address marking a piece of a texture that is not mapped (read from the zero buffer).
const ZERO_PIECE: u64 = u64::MAX;

/// Bytes of the zero buffer (card memory, mapped through the BAR, written once): a part of a texture not mapped is
/// read from it in pieces of at most this length.
const ZERO_BYTES: u64 = 16 << 20;

/// Detile runs by texture shape: the flat list ([`RunSet`]: word runs in a GPU buffer, byte runs),
/// the row-factored table (GPU buffer, runs; VKB_DETILE_ROWS) and the pass that reads it
/// (`detile_rows.comp`).
#[derive(Default)]
pub(crate) struct RunCaches {
    pub(crate) flat: std::collections::HashMap<RunShape, Option<RunSet>>,
    /// Row tables: (device address, runs).
    pub(crate) rows: std::collections::HashMap<RunShape, Option<(u64, u32)>>,
    pub(crate) rows_pipe: vk::Pipeline,
    /// The host-visible memory the tables live in, kept for the session as the tables are
    /// (`table_bytes`): blocks the tables are cut from, and tables with a buffer of their own.
    tables: Vec<dev::Buf>,
    /// Bytes used of the last block (`TABLE_BLOCK`).
    used: u64,
}

/// Bytes of one block of detile tables. Every texture shape's detile table (row table or flat runs, a few KB,
/// kept for the session) was a buffer with a memory allocation of its own, made on the renderer at the shape's
/// first fill: a kernel allocation that waits for the VM's lock, which the bind sender holds through its sparse
/// binds in the stream-in ("tex: detile runs" up to 40 ms in one Execute, image-create r2). Tables are cut from
/// blocks of this size made once (as `arena.rs` cuts images from blocks); a table larger than a block keeps a
/// buffer of its own. It was the A/B switch `VKB_RUNTABLE_ARENA`, removed in the merge (rule 28; image-create
/// ABBA: detile runs 8-9 against 71-74 ms per 45 s of stream-in).
const TABLE_BLOCK: u64 = 4 << 20;

impl VulkanBackend {
    /// The fill zero buffer (`ZERO_BYTES` of zeros, host-visible), made at its first use: its buffer and address.
    fn zeros(&mut self) -> Result<(vk::Buffer, u64), String> {
        if self.fill_zeros.is_none() {
            let b = self.d.buffer_bar(ZERO_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC)?;
            // SAFETY: the buffer's own mapping, ZERO_BYTES long; no GPU work reads it yet.
            unsafe { std::ptr::write_bytes(b.ptr, 0, ZERO_BYTES as usize) };
            self.fill_zeros = Some(b);
        }
        Ok(self.fill_zeros.as_ref().map(|b| (b.buf, b.addr)).unwrap())
    }

    /// Zeroes a compressed image by copying from the zero buffer: `vkCmdClearColorImage` rejects
    /// compressed formats (VUID-vkCmdClearColorImage-image-00007). Each mip goes in bands of whole
    /// block rows that fit the zero buffer, every band reading it from its start.
    pub(crate) fn clear_compressed(&mut self, image: vk::Image, desc: &frame::d3d::ResourceDesc, mips: u32, layers: u32) -> Result<(), String> {
        let (zero, _) = self.zeros()?;
        let (w, h) = (desc.width as u32, desc.height.max(1));
        let deep = desc.dimension == 4;
        let depth = if deep { u32::from(desc.depth_or_array.max(1)) } else { 1 };
        let block_bytes = u64::from(frame::tiling::format(desc.format).map_or(16, |f| f.bytes));
        let mut regions = Vec::new();
        for m in 0..mips {
            let (mw, mh, md) = ((w >> m).max(1), (h >> m).max(1), (depth >> m).max(1));
            // Texel rows per band: whole 4-row blocks whose bytes fit the zero buffer.
            let band = (ZERO_BYTES / (u64::from(mw.div_ceil(4)) * block_bytes)).max(1) as u32 * 4;
            let (layer_n, slices) = if deep { (1, md) } else { (layers, 1) };
            for l in 0..layer_n {
                let sub = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(m).base_array_layer(l).layer_count(1);
                for z in 0..slices {
                    let mut y = 0;
                    while y < mh {
                        let bh = band.min(mh - y);
                        regions.push(vk::BufferImageCopy::default().image_subresource(sub).image_offset(vk::Offset3D { x: 0, y: y as i32, z: z as i32 }).image_extent(vk::Extent3D { width: mw, height: bh, depth: 1 }));
                        y += bh;
                    }
                }
            }
        }
        self.record_setup(|d, cb| unsafe { d.dev.cmd_copy_buffer_to_image(cb, zero, image, vk::ImageLayout::GENERAL, &regions) })
    }

    /// `pieces` with the parts not mapped (`ZERO_PIECE`) as pieces of the zero buffer, at most `ZERO_BYTES` each
    /// (every one reads the buffer from its start), made at the first partial fill.
    fn zero_pieces(&mut self, pieces: Vec<(u64, u64, u64)>) -> Result<Vec<(u64, u64, u64)>, String> {
        let (_, z) = self.zeros()?;
        let mut out = Vec::with_capacity(pieces.len());
        for (s, n, d) in pieces {
            if d != ZERO_PIECE {
                out.push((s, n, d));
                continue;
            }
            let mut at = 0;
            while at < n {
                let len = (n - at).min(ZERO_BYTES);
                out.push((s + at, len, z));
                at += len;
            }
        }
        Ok(out)
    }

    /// Fills the image from the replayer's texture contents (host.bin or detiled title memory),
    /// falling back to the host.bin record for objects the replayer did not note.
    pub(crate) fn upload(&mut self, id: u64, img: &Img, key: Option<frame::texture::TexKey>) -> Result<(), String> {
        if self.cfg.skip_upload.contains(&id) {
            return Ok(());
        }
        if let (Some(k), Some(p)) = (key, self.tex.as_mut()) {
            let t0 = crate::tick::Tick::now();
            let got = p(&k);
            self.pf("replay: texture provider (detile/host.bin)", t0);
            match got {
                Some((info, Some(data))) => {
                    if self.live {
                        self.count_tiling(&info);
                    }
                    if self.live && matches!(info.source, frame::texture::Source::TitleMemory { .. }) {
                        self.tex_keys.insert(id, (k, hash_bytes(&data)));
                        self.watch_texture(id, img, &info, vec![]);
                    }
                    return self.upload_info(img, &info, &data);
                }
                Some((mut info, None)) if self.live && matches!(info.source, frame::texture::Source::TitleMemory { .. }) => {
                    // A retry of a first fill refused before (`refresh_dirty`, the texture is watched
                    // already) is the same texture: not counted again by tiling or as one without
                    // contents.
                    let again = self.texw.watched(id);
                    if !again {
                        self.count_tiling(&info);
                    }
                    // Only the levels the title holds (`held_from`); the ones below stay clear, no view
                    // reads them until one that starts lower fills them (`hold_lower`).
                    let from = info.hold_from(self.held_from.get(&id).copied().unwrap_or(0));
                    if from > img.base {
                        let (image, fmt) = (img.image, img.fmt);
                        let range = vk::ImageSubresourceRange::default().aspect_mask(aspect_of(fmt, true)).level_count((from - img.base).min(img.mips)).layer_count(vk::REMAINING_ARRAY_LAYERS);
                        self.record_setup(|d, cb| unsafe { d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &vk::ClearColorValue::default(), &[range]) })?;
                    }
                    let mut temps = vec![];
                    let mut rec = vec![];
                    let ts = crate::tick::Tick::now();
                    let prepared = self.gpu_fill_prepare(img, &info, &mut temps, &mut rec, false, false)?;
                    self.pf("fill:  of which gpu_fill_prepare (first fills)", ts);
                    if !matches!(prepared, Prepared::Yes) {
                        for t in temps {
                            self.d.free_buf(t);
                        }
                        let d = img.desc;
                        let what = if again { "texture still without contents at a retry of its first fill" } else { "texture without contents (title memory unreadable or unchanged)" };
                        self.note(what, || format!("{id:#x}: {}x{} fmt {} {:?}", d.width, d.height, d.format, info.source));
                        // Not now (part of its memory is not there yet): watched all the same and tried
                        // again (`refresh_dirty`), over the parts umem holds; without contents until then.
                        if let Prepared::NotNow(held) = prepared {
                            if self.texw.watched(id) {
                                self.texw.set_dev(id, held);
                            } else {
                                self.watch_texture(id, img, &info, held);
                            }
                            if self.texw.refused(id) != 0 {
                                self.tex_keys.insert(id, (k, GPU_UNFILLED));
                                self.texw.stale_mark(id, crate::texwatch::Stale::Empty);
                            }
                        }
                        return Ok(());
                    }
                    let pieces = rec[0].pieces.clone();
                    let partial = rec[0].partial;
                    let ts = crate::tick::Tick::now();
                    let r = self.gpu_fill_submit(rec);
                    for t in temps {
                        self.release_temp(t);
                    }
                    self.pf("fill:  of which submit into the setup work (incl. its flushes)", ts);
                    r?;
                    let ts = crate::tick::Tick::now();
                    self.tex_keys.insert(id, (k, GPU_FILLED));
                    self.fill_info.insert(id, std::sync::Arc::new(info.clone()));
                    self.watch_texture(id, img, &info, pieces);
                    if partial {
                        // Zeros where its memory is not mapped yet: read again as pages come (`TexWatch::partial`).
                        let fp = self.tm.as_ref().map_or(0, |t| t.backing_fingerprint(address_of(&info), tiled_of(&info)));
                        let named = self.naming.contains_key(&id);
                        self.texw.partial(id, fp, named);
                    }
                    self.pf("fill:  of which keys, fill info, watch_texture", ts);
                    return Ok(());
                }
                Some((info, None)) => {
                    if self.live {
                        self.count_tiling(&info);
                    }
                    let why = match info.source {
                        frame::texture::Source::None(w) => w.split(':').next().unwrap_or(w).to_string(),
                        frame::texture::Source::TitleMemory { .. } => "title memory unreadable or unchanged".into(),
                        frame::texture::Source::HostBin { .. } => "host.bin".into(),
                    };
                    let d = img.desc;
                    self.note(&format!("texture without contents ({why})"), || format!("{id:#x}: {}x{} fmt {} {:?}", d.width, d.height, d.format, info.source));
                    return Ok(());
                }
                None => {}
            }
        }
        self.upload_host(id, img)
    }

    /// Whether `id` has contents filled from title memory (a key, and not one whose first fill is
    /// still owed, `GPU_UNFILLED`).
    pub(crate) fn tex_filled(&self, id: u64) -> bool {
        self.tex_keys.get(&id).is_some_and(|&(_, h)| h != GPU_UNFILLED)
    }

    /// Live: counts a texture by its console tiling (`tex_tiling`).
    pub(crate) fn count_tiling(&mut self, info: &frame::texture::TextureInfo) {
        use frame::texture::Tiling;
        let i = match info.tiling {
            Tiling::Linear => 0, Tiling::Swizzled(_) => 1,
            Tiling::Xor(_) if matches!(info.source, frame::texture::Source::TitleMemory { .. }) => 4,
            Tiling::Xor(_) => 2,
            Tiling::Unknown(_) => 3,
        };
        self.tex_tiling[i] += 1;
    }

    /// The row-factored detile pipeline, with the flat pass's layout (32 bytes of push constants).
    pub(crate) fn make_detile_rows(&self, layout: vk::PipelineLayout) -> Result<vk::Pipeline, String> {
        let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/detile_rows.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        unsafe {
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(layout);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string());
            self.d.dev.destroy_shader_module(m, None);
            Ok(p?[0])
        }
    }

    /// Live: prepares filling `img` from title memory on the GPU (the texture's bytes are umem
    /// memory already, VRAM or write-combined, which the CPU must not read): a compute pass copies
    /// the detile runs into a linear buffer, then a buffer-to-image copy. Refused ([`Prepared`]) when
    /// part of the texture is not umem memory (for now) or its runs are not 4-byte multiples (for
    /// good). Uploads the runs and returns the work for `gpu_fill_submit` (several textures share
    /// one recording). `Err`: a buffer could not be made (callers count it and try again).
    /// `defer`: a refill, which may be put off (`Prepared::Busy`) rather than wait for room in the fill ring.
    /// A refill that found the 256 MiB fill ring full waited on the renderer for the GPU to finish the oldest
    /// fills (up to 50 ms a batch, 80-190 ms per 5 s in the boat cutscenes' stream-in; learnings
    /// stream-spikes.md). A refill has contents already (its last fill), so it is put off to the next
    /// `refresh_dirty`, as victory-gpu leaves textures past its per-pass budget for the next pass (dexnom/main
    /// descriptor/host.rs:689 `due`, `max` per pass, the rest stays due). First fills still wait (no contents
    /// to keep). It was the A/B switch `VKB_FILL_DEFER`, removed in the merge (rule 28; kept under rule 26:
    /// ring waits 0-171 against 276-291 ms per 45 s of stream-in, no frame change in that scene).
    /// `refill`: the texture has contents from an earlier fill (kept when none of its memory is mapped).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gpu_fill_prepare(&mut self, img: &Img, info: &frame::texture::TextureInfo, temps: &mut Vec<dev::Buf>, rec: &mut Vec<FillWork>, defer: bool, refill: bool) -> Result<Prepared, String> {
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { return Ok(Prepared::Never) };
        if self.detile.0 == vk::Pipeline::null() || info.contents_bytes == 0 {
            return Ok(Prepared::Never);
        }
        // The umem pieces covering the texture (pool views are separate GPU ranges): (title offset, length, device address).
        // With `partial_fill_on`, the parts umem does not hold are pieces of the zero buffer (`zero_pieces`).
        let mut pieces = vec![];
        let partial = partial_fill_on();
        let mut gaps = 0u64;
        let tl = crate::tick::Tick::now();
        {
            let Some(tm) = self.tm.as_ref() else { return Ok(Prepared::Never) };
            // The fill reads these bytes for the work being recorded (map-order counter).
            crate::maporder::check(address, tiled_bytes, crate::maporder::FILL);
            let mut at = 0u64;
            let mut gap = None;
            while at < tiled_bytes {
                let Some(l) = tm.locate(address + at).filter(|l| l.remaining != 0 && l.device_address % 4 == 0) else {
                    if !partial {
                        gap = Some(at);
                        break;
                    }
                    // Not mapped: up to the next page (the console's and the guards' 64 KiB), read as zeros.
                    let next = (((address + at) / crate::texwatch::PAGE + 1) * crate::texwatch::PAGE - address).min(tiled_bytes);
                    gap.get_or_insert(at);
                    gaps += next - at;
                    match pieces.last_mut() {
                        Some((s, n, ZERO_PIECE)) if *s + *n == at => *n += next - at,
                        _ => pieces.push((at, next - at, ZERO_PIECE)),
                    }
                    at = next;
                    continue;
                };
                let len = l.remaining.min(tiled_bytes - at);
                // Pool views are 64 KiB mappings each, but usually continue on the device: one
                // piece then (the runs cached by shape, no runs split and uploaded per piece).
                match pieces.last_mut() {
                    Some((s, n, d)) if *d != ZERO_PIECE && *s + *n == at && *d + *n == l.device_address => *n += len,
                    _ => pieces.push((at, len, l.device_address)),
                }
                at += len;
            }
            // Counted (rule 5): the caller leaves the texture without contents ("title memory unreadable or
            // unchanged"); this names which part of the texture umem does not hold.
            if let Some(at) = gap {
                // A hole: `locate` found no mapping (a page inside the title range with nothing mapped), not an
                // address outside umem's range (flatva 2026-11-29: the old name said "outside umem").
                let what = if partial { "texture title memory partly unmapped (hole: zeros there, or the last fill kept)" } else { "texture title memory partly unmapped (hole: no GPU fill)" };
                let tl = umem::timeline::hole(if refill { "texture hole (refill)" } else { "texture hole (first fill)" }, address + at);
                self.note(what, || format!("{address:#x}+{at:#x} of {tiled_bytes:#x} fmt {} {}x{} {tl}", info.format, info.width, info.height));
                if self.live {
                    if self.life.gap_seen.len() >= crate::srclife::GAP_PAGES_MAX {
                        self.life.gap_seen.clear();
                    }
                    self.life.gap_seen.insert((address + at) / crate::texwatch::PAGE);
                }
                // The title may commit the rest later (it streams a chain in from its small levels). A refill of a
                // texture none of whose memory is mapped keeps its last contents: the title streams a texture out by
                // unmapping it and may map it back at the same place soon (trustno1 5b6d24c76; streamed-out copies go
                // by their source's lifetime, srclife.rs). One with any page mapped is read (b1: 399k refills whose
                // first page was not mapped kept the older fill, many while the rest was being written).
                let nothing = gaps >= tiled_bytes;
                if !partial || (refill && nothing) {
                    return Ok(Prepared::NotNow(self.tm.as_ref().map_or(vec![], |t| t.backing_held(address, tiled_bytes))));
                }
            }
        }
        if gaps > 0 {
            // Row 5 question (user): which levels a partly mapped texture lacks (only its largest levels, as a title
            // streaming a chain in from its small levels; or a smaller level too) (`Life::partial_shape`).
            let shape = partial_shape(info, &pieces);
            self.life.partial_shape[shape] += 1;
            pieces = self.zero_pieces(pieces)?;
        }
        self.pf("fill:   of which umem pieces (locate per piece)", tl);
        // The runs depend only on the texture's shape: one GPU buffer of them per shape, kept, for
        // textures in one umem piece (most); textures over several pieces split them each time.
        // (With the first level filled: `hold_from` drops the levels below it and packs the rest anew.)
        let shape = (info.dimensions, info.width, info.height, info.depth, info.layers, info.mips, info.format, info.swizzle, info.subresources.first().map_or(0, |s| s.mip), info.samples);
        let t0 = crate::tick::Tick::now();
        // Runs factored by row (VKB_DETILE_ROWS, default on) for textures in one umem piece: a
        // table of O(width + height) per shape instead of one entry per run (`detile_rows.comp`).
        // A shape it does not take (runs off 4 bytes: the small levels of 1- and 2-byte formats;
        // XOR modes; offsets past 32 bits) falls through to the flat runs and their byte runs.
        let rows = if self.runs.rows_pipe != vk::Pipeline::null() && matches!(pieces[..], [(0, _, _)]) { self.row_table(shape, info, address)? } else { None };
        if rows.is_none() && !self.runs.flat.contains_key(&shape) {
            let runs = match info.detile_runs() {
                Ok(r) if !r.is_empty() && !r.iter().any(|r| r[1] >= 1 << 32 || r[0] >= 1 << 32) => r,
                Ok(_) => {
                    self.note("texture runs past 4 GiB (no GPU fill)", || format!("{address:#x} fmt {} {}x{}", info.format, info.width, info.height));
                    self.runs.flat.insert(shape, None);
                    return Ok(Prepared::Never);
                }
                Err(e) => {
                    self.note("texture detile runs refused by the layout (no GPU fill)", || format!("{address:#x} fmt {} {}x{} {e:?}", info.format, info.width, info.height));
                    self.runs.flat.insert(shape, None);
                    return Ok(Prepared::Never);
                }
            };
            // Runs the shader copies word by word, and byte runs (not on 4 bytes: the small levels of 1- and
            // 2-byte formats, so every such texture with a full chain) that buffer copies take (`byte_runs`).
            let (words_runs, bytes_runs) = split_runs(runs);
            let rb = if words_runs.is_empty() {
                None
            } else {
                let words: Vec<u32> = words_runs.iter().flat_map(|r| [r[0] as u32, r[1] as u32, r[2] as u32]).collect();
                Some(self.table_bytes(&words)?)
            };
            self.runs.flat.insert(shape, Some(RunSet { buf: rb, runs: words_runs, bytes: bytes_runs }));
        }
        self.pf("tex: detile runs (cached by shape)", t0);
        // A shape refused before (noted then): no staging for it. (The check sat after the staging, so
        // every fill of such a texture took a piece of the fill ring, or waited for the GPU when it was
        // full, and then gave up.)
        if rows.is_none() && !matches!(self.runs.flat.get(&shape), Some(Some(_))) {
            return Ok(Prepared::Never);
        }
        // The linear staging: a piece of the persistent fill ring (live), freed with the batch that
        // reads it; a buffer of its own when the ring is full or the texture larger than it.
        let lin_len = info.contents_bytes.next_multiple_of(4);
        if self.live && self.fill_ring.is_none() {
            let mb: u64 = 256;
            if let Ok(b) = self.d.buffer(mb << 20, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, false) {
                self.fill_ring = Some((b, arena::Ring::new(mb << 20)));
            }
        }
        let mut tag = self.serial + 1;
        let mut got = self.fill_ring.as_mut().and_then(|(b, r)| r.alloc(lin_len, tag).map(|off| (b.buf, b.addr + off, off)));
        // The ring is full: send the setup work recorded so far and wait for the GPU to finish the
        // oldest fills (GPU time, no allocation), until there is room. (Every fill prepared so far
        // is recorded already: callers record each fill right after preparing it.)
        // A refill (`defer`) does not wait: it keeps its last contents and comes again (`Busy`).
        if got.is_none() && defer && self.fill_ring.as_ref().is_some_and(|(_, r)| lin_len <= r.size && r.oldest().is_some()) {
            return Ok(Prepared::Busy);
        }
        while got.is_none() && self.fill_ring.as_ref().is_some_and(|(_, r)| lin_len <= r.size && r.oldest().is_some()) {
            let t1 = crate::tick::Tick::now();
            self.flush_setup();
            let oldest = self.fill_ring.as_ref().and_then(|(_, r)| r.oldest()).unwrap_or(0);
            let sems = [self.timeline];
            let vals = [oldest.min(self.serial)];
            if unsafe { self.d.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 5_000_000_000) }.is_err() {
                break;
            }
            self.retire();
            self.pf("wait: fill ring full (GPU catching up)", t1);
            tag = self.serial + 1;
            got = self.fill_ring.as_mut().and_then(|(b, r)| r.alloc(lin_len, tag).map(|off| (b.buf, b.addr + off, off)));
        }
        let (lin_buf, lin_addr, lin_off) = match got {
            Some(x) => x,
            None => {
                let lin = self.d.buffer(lin_len, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, false)?;
                let x = (lin.buf, lin.addr, 0);
                temps.push(lin);
                x
            }
        };
        let mut dispatches = vec![];
        if let (Some((tb_addr, count)), [(0, _, dev_addr)]) = (rows, &pieces[..]) {
            let mut pc = [0u8; 32];
            pc[..8].copy_from_slice(&dev_addr.to_le_bytes());
            pc[8..16].copy_from_slice(&lin_addr.to_le_bytes());
            pc[16..24].copy_from_slice(&tb_addr.to_le_bytes());
            pc[24..28].copy_from_slice(&count.to_le_bytes());
            dispatches.push((self.runs.rows_pipe, pc, count));
            // No byte runs: the row table only takes shapes with every run on 4 bytes.
            return Ok(self.finish_fill(img, info, address, tiled_bytes, dispatches, vec![], lin_buf, lin_off, lin_len, rec, gaps > 0));
        }
        // (A shape refused above, at this call or an earlier one: counted there.)
        let Some(Some(set)) = self.runs.flat.get(&shape) else { return Ok(Prepared::Never) };
        let (rb_addr, n_all, runs, bytes_runs) = (set.buf.unwrap_or(0), set.runs.len() as u32, &set.runs, set.bytes.clone());
        if n_all == 0 {
            // Byte runs only (a texture of the small levels alone).
        } else if let [(0, _, dev_addr)] = pieces[..] {
            let mut pc = [0u8; 32];
            pc[..8].copy_from_slice(&dev_addr.to_le_bytes());
            pc[8..16].copy_from_slice(&lin_addr.to_le_bytes());
            pc[16..24].copy_from_slice(&rb_addr.to_le_bytes());
            pc[24..28].copy_from_slice(&n_all.to_le_bytes());
            dispatches.push((self.detile.0, pc, n_all));
        }
        let runs = if dispatches.is_empty() { runs.clone() } else { vec![] };
        // The byte runs as buffer copies from the umem buffer behind each (few: the small levels).
        let mut byte_copies = Vec::with_capacity(bytes_runs.len());
        if !bytes_runs.is_empty() {
            let Some(tm) = self.tm.as_ref() else { return Ok(Prepared::Never) };
            for [t, l, n] in bytes_runs {
                // A byte run in a part not mapped (a partial fill): zeros from the zero buffer.
                if gaps > 0 && tm.locate(address + t).is_none() && tm.locate(address + t + n - 1).is_none() {
                    let Some(z) = self.fill_zeros.as_ref() else { return Ok(Prepared::Never) };
                    byte_copies.push((z.buf, vk::BufferCopy { src_offset: 0, dst_offset: lin_off + l, size: n }));
                    continue;
                }
                // Not `locate_span`: the whole range was counted as FILL above.
                let Some(g) = tm.m.locate_span((address + t) as usize, n).filter(|g| g.remaining >= n) else {
                    self.note("texture byte run not in one umem buffer (no GPU fill)", || format!("{address:#x}+{t:#x} len {n} fmt {} {}x{}", info.format, info.width, info.height));
                    // Where its mappings lie can change with the title's next commit.
                    return Ok(Prepared::NotNow(self.tm.as_ref().map_or(vec![], |t| t.backing_held(address, tiled_bytes))));
                };
                byte_copies.push((g.buffer, vk::BufferCopy { src_offset: g.offset, dst_offset: lin_off + l, size: n }));
            }
        }
        for &(start, len, dev_addr) in pieces.iter().filter(|_| !runs.is_empty()) {
            // Runs inside this piece, split at its edges; offsets made relative to the piece.
            let end = start + len;
            let mut words: Vec<u32> = vec![];
            for r in &runs {
                let (t0, t1) = (r[0].max(start), (r[0] + r[2]).min(end));
                if t0 >= t1 {
                    continue;
                }
                words.extend([(t0 - start) as u32, (r[1] + (t0 - r[0])) as u32, (t1 - t0) as u32]);
            }
            if words.is_empty() {
                continue;
            }
            // The piece's runs: in the host-visible run ring (live), else a buffer of their own.
            let bytes = words.len() as u64 * 4;
            if self.live && self.run_ring.is_none()
                && let Ok(b) = self.d.buffer(64 << 20, vk::BufferUsageFlags::STORAGE_BUFFER, true)
            {
                self.run_ring = Some((b, arena::Ring::new(64 << 20)));
            }
            let tag = self.serial + 1;
            let rb_addr = match self.run_ring.as_mut().and_then(|(b, r)| r.alloc(bytes, tag).map(|off| (b.ptr, b.addr, off))) {
                Some((ptr, addr, off)) => {
                    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), ptr.add(off as usize), words.len() * 4) };
                    addr + off
                }
                None => {
                    let rb = self.d.buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
                    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), rb.ptr, words.len() * 4) };
                    let a = rb.addr;
                    temps.push(rb);
                    a
                }
            };
            let mut pc = [0u8; 32];
            pc[..8].copy_from_slice(&dev_addr.to_le_bytes());
            pc[8..16].copy_from_slice(&lin_addr.to_le_bytes());
            pc[16..24].copy_from_slice(&rb_addr.to_le_bytes());
            pc[24..28].copy_from_slice(&((words.len() / 3) as u32).to_le_bytes());
            dispatches.push((self.detile.0, pc, (words.len() / 3) as u32));
        }
        Ok(self.finish_fill(img, info, address, tiled_bytes, dispatches, byte_copies, lin_buf, lin_off, lin_len, rec, gaps > 0))
    }

    /// The fill's image copies and write-matching ranges, after its dispatches and byte copies.
    #[allow(clippy::too_many_arguments)]
    fn finish_fill(&mut self, img: &Img, info: &frame::texture::TextureInfo, address: u64, tiled_bytes: u64, dispatches: Vec<(vk::Pipeline, [u8; 32], u32)>, byte_copies: Vec<(vk::Buffer, vk::BufferCopy)>, lin_buf: vk::Buffer, lin_off: u64, lin_len: u64, rec: &mut Vec<FillWork>, partial: bool) -> Prepared {
        let aspect = aspect_of(img.fmt, false);
        let regions: Vec<_> = info
            .subresources
            .iter()
            .filter(|s| img.level(s.mip).is_some() && s.layer < img.layers)
            .map(|s| {
                vk::BufferImageCopy::default()
                    .buffer_offset(lin_off + s.offset)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(s.mip - img.base).base_array_layer(s.layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: s.depth.max(1) })
            })
            .collect();
        // The write matching's ranges: backing addresses (`TitleMemory::backing_ranges`), which every view of the
        // same pages shares; the dispatches' device addresses are one per view in sparse-window mode.
        let tb = crate::tick::Tick::now();
        // (A partial fill: the parts that are mapped.)
        let pieces = if partial { self.tm.as_ref().map(|t| t.backing_held(address, tiled_bytes)) } else { self.tm.as_ref().and_then(|t| t.backing_ranges(address, tiled_bytes)) }.unwrap_or_default();
        self.pf("fill:   of which backing ranges (umem)", tb);
        if !byte_copies.is_empty() {
            self.byte_run_fills.0 += 1;
            self.byte_run_fills.1 += byte_copies.len() as u64;
        }
        rec.push(FillWork { dispatches, byte_copies, lin: lin_buf, image: img.image, regions, pieces, lin_off, bytes: lin_len, partial });
        self.gpu_filled += 1;
        Prepared::Yes
    }

    /// The row-factored run table of `shape` (device address, runs), made once per shape and kept;
    /// None when this shape has none (not 4-byte aligned, offsets past 32 bits, no layout, an XOR
    /// mode), so the caller falls back to the flat runs.
    fn row_table(&mut self, shape: RunShape, info: &frame::texture::TextureInfo, address: u64) -> Result<Option<(u64, u32)>, String> {
        if let Some(&t) = self.runs.rows.get(&shape) {
            return Ok(t);
        }
        let Some((words, count)) = row_words(info) else {
            self.note("texture row runs not usable (flat runs)", || format!("{address:#x} fmt {} {}x{}", info.format, info.width, info.height));
            self.runs.rows.insert(shape, None);
            return Ok(None);
        };
        let out = (self.table_bytes(&words)?, count);
        self.runs.rows.insert(shape, Some(out));
        Ok(Some(out))
    }

    /// `words` in host-visible memory the detile passes read by device address, kept for the session: cut
    /// from a table block (`TABLE_BLOCK`), else a buffer of its own. The device address.
    fn table_bytes(&mut self, words: &[u32]) -> Result<u64, String> {
        let len = (words.len() as u64 * 4).max(4);
        let at = if len <= TABLE_BLOCK {
            // 16-byte aligned pieces of the last block; a new block when it is full (the rest stays unused).
            let off = self.runs.used.next_multiple_of(16);
            if self.runs.tables.last().is_none_or(|b| b.size != TABLE_BLOCK) || off + len > TABLE_BLOCK {
                let b = self.d.buffer(TABLE_BLOCK, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
                self.pf_count("tex:  of which detile table blocks made (count only)");
                self.runs.tables.push(b);
                self.runs.used = 0;
            }
            let off = self.runs.used.next_multiple_of(16);
            self.runs.used = off + len;
            let b = self.runs.tables.last().expect("a table block");
            (b.ptr, b.addr, off)
        } else {
            let b = self.d.buffer(len, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
            self.pf_count("tex:  of which detile tables with a buffer of their own (count only)");
            let out = (b.ptr, b.addr, 0);
            self.runs.tables.push(b);
            out
        };
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), at.0.add(at.2 as usize), words.len() * 4) };
        Ok(at.1 + at.2)
    }

    pub(crate) fn gpu_fill_submit(&mut self, work: Vec<FillWork>) -> Result<(), String> {
        if work.is_empty() {
            return Ok(());
        }
        if self.live {
            // Into the setup job, recorded with its other fills at the end (`take_setup`); the job
            // is sent once it holds `VKB_SETUP_MB` (64) of fills or 256 of them, so no GPU job
            // runs for seconds (the ring timeouts of live4 w4/w5 followed 256 MB setup jobs).
            self.record_setup(|_, _| {})?;
            self.setup_bytes += work.iter().map(|w| w.bytes).sum::<u64>();
            self.setup_fills.extend(work);
            let most: u64 = 64 << 20;
            if self.setup_bytes >= most || self.setup_fills.len() >= 256 {
                self.flush_setup();
            }
            return Ok(());
        }
        self.record_fill_phases_now(&work)
    }

    /// The fills' two phases into `cb`: the detile into each fill's linear bytes ([`record_detile`]),
    /// then every buffer-to-image copy.
    /// (Through the tape: `cb` may be a taped one, `take_setup`.)
    pub(crate) fn record_fill_phases(&self, cb: vk::CommandBuffer, work: &[FillWork]) {
        record_detile(&self.vk, self.detile.1, cb, work);
        for w in work {
            unsafe { self.vk.cmd_copy_buffer_to_image(cb, w.lin, w.image, vk::ImageLayout::GENERAL, &w.regions) };
        }
    }

    /// [`record_fill_phases`] inside a gpuprof span of its own: a mark's time runs to the next mark of the
    /// same `cb_gen`, and the setup or taped buffer is not the open list's, so the fills take a generation
    /// of their own and the list's marks after them a new one (no span pairs across the two buffers).
    pub(crate) fn record_fill_phases_marked(&mut self, cb: vk::CommandBuffer, work: &[FillWork]) {
        self.cb_gen += 1;
        self.mark(cb, "op: texture refresh");
        self.record_fill_phases(cb, work);
        self.mark(cb, "end");
        self.cb_gen += 1;
    }

    /// Replay: the fills as one submission, waited for.
    pub(crate) fn record_fill_phases_now(&mut self, work: &[FillWork]) -> Result<(), String> {
        self.record_setup(|_, _| {})?;
        let Some(cb) = self.setup else { return Err("no setup command buffer".into()) };
        self.record_fill_phases_marked(cb, work);
        Ok(())
    }

    pub(crate) fn upload_info(&mut self, img: &Img, info: &frame::texture::TextureInfo, data: &[u8]) -> Result<(), String> {
        self.cpu_uploads.0 += 1;
        self.cpu_uploads.1 += data.len() as u64;
        // Live: staged in the host-visible upload ring (a buffer per upload was GTT that grew by
        // gigabytes while textures streamed in), else a buffer of its own.
        let len = data.len() as u64;
        let mut staged = None;
        if self.live {
            self.make_upload_ring();
            loop {
                let tag = self.serial + 1;
                if let Some(x) = self.upload_ring.as_mut().and_then(|(b, r)| r.alloc(len, tag).map(|off| (b.buf, b.ptr, off))) {
                    staged = Some(x);
                    break;
                }
                // Full: send what is recorded and wait for the GPU's oldest uploads.
                let Some(oldest) = self.upload_ring.as_ref().filter(|(_, r)| len <= r.size).and_then(|(_, r)| r.oldest()) else { break };
                let t1 = crate::tick::Tick::now();
                self.flush_setup();
                let sems = [self.timeline];
                let vals = [oldest.min(self.serial)];
                if unsafe { self.d.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 5_000_000_000) }.is_err() {
                    break;
                }
                self.retire();
                self.pf("wait: upload ring full (GPU catching up)", t1);
            }
        }
        let (sbuf, base, own) = match staged {
            Some((buf, ptr, off)) => {
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(off as usize), data.len()) };
                (buf, off, None)
            }
            None => {
                let st = self.d.buffer(len, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), st.ptr, data.len()) };
                (st.buf, 0, Some(st))
            }
        };
        let aspect = aspect_of(img.fmt, false);
        let regions: Vec<_> = info
            .subresources
            .iter()
            .filter(|s| img.level(s.mip).is_some() && s.layer < img.layers)
            .map(|s| {
                vk::BufferImageCopy::default()
                    .buffer_offset(base + s.offset)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(s.mip - img.base).base_array_layer(s.layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: s.depth.max(1) })
            })
            .collect();
        let (sb, image) = (sbuf, img.image);
        let r = self.record_setup(|d, cb| unsafe {
            d.dev.cmd_copy_buffer_to_image(cb, sb, image, vk::ImageLayout::GENERAL, &regions);
        });
        if let Some(st) = own {
            self.release_temp(st);
        }
        r
    }

    /// The host-visible upload ring, made on first use (`VKB_UPLOAD_RING_MB`, default 128).
    fn make_upload_ring(&mut self) {
        if self.upload_ring.is_none() {
            let mb: u64 = 128;
            if let Ok(b) = self.d.buffer(mb << 20, vk::BufferUsageFlags::TRANSFER_SRC, true) {
                self.upload_ring = Some((b, arena::Ring::new(mb << 20)));
            }
        }
    }

    /// Where a texture upload reads its placed footprint (`len` bytes at `addr`): one GPU range
    /// (`footprint_span`: a copy past its run would read another object's bytes, so a cut one is
    /// not copied, counted; spans review #11). Memory umem does not back at all is a rule-32 error:
    /// the CPU staging that served the title allocator's CPU-attribute blocks (the hair's width
    /// table, 64x320 R32_FLOAT, textures-5; victory-gpu's footprint uploads) had no user once
    /// XMemAllocDefault's GPU memory types were umem's (memtimeline t4-prison/t4-boat) and was
    /// removed (landing.rs module doc). `None`: not copied, counted.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_source(&mut self, addr: u64, format: u32, width: u32, height: u32, depth: u32, row_pitch: u32, dst: u64) -> Option<(vk::Buffer, u64)> {
        let len = crate::copysub::footprint_len(format, width, height, depth, row_pitch);
        if self.tm.as_ref().is_some_and(|t| t.locate_span(addr, len).is_none()) {
            let tl = umem::timeline::hole("texture upload from no title memory", addr);
            self.fail("texture upload from memory umem does not back (not copied)", || format!("{addr:#x}+{len:#x} into {dst:#x} {tl}"));
            return None;
        }
        let loc = self.footprint_span(addr, format, width, height, depth, row_pitch, "texture upload footprint past its buffer object run", "texture upload from memory that is not committed")?;
        Some((loc.buffer, loc.offset))
    }
}

/// The detile of `work` into each fill's linear bytes: every detile dispatch (word runs, each with
/// its pass: flat or row-factored, one layout), then the byte runs' buffer copies; ends with a
/// barrier that makes the linear bytes readable by transfers.
///
/// `d`: the tape (live: `cb` is the setup job's buffer or a taped fill buffer, `take_setup`), or the device for a
/// one-shot's real buffer (texture checks, tests; never a list's).
pub(crate) fn record_detile(d: &impl DetileCmds, layout: vk::PipelineLayout, cb: vk::CommandBuffer, work: &[FillWork]) {
    unsafe {
        let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
        let mut bound = vk::Pipeline::null();
        for w in work {
            for (pipe, pc, n) in &w.dispatches {
                if *pipe != bound {
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, *pipe);
                    bound = *pipe;
                }
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, pc);
                d.cmd_dispatch(cb, n.div_ceil(64), 1, 1);
            }
        }
        let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
        // Byte runs write bytes no word run covers (word runs cover whole words of their own bytes).
        let mut any = false;
        for w in work {
            for (src, c) in &w.byte_copies {
                d.cmd_copy_buffer(cb, *src, w.lin, std::slice::from_ref(c));
                any = true;
            }
        }
        if any {
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
        }
    }
}

/// The commands `record_detile` records: through the tape (`tape::Tape`, which a taped buffer needs) or straight
/// to the device (`dev::Dev`, one-shots).
pub(crate) trait DetileCmds {
    #[allow(clippy::too_many_arguments)]
    unsafe fn cmd_pipeline_barrier(&self, cb: vk::CommandBuffer, s: vk::PipelineStageFlags, t: vk::PipelineStageFlags, dep: vk::DependencyFlags, m: &[vk::MemoryBarrier<'_>], b: &[vk::BufferMemoryBarrier<'_>], i: &[vk::ImageMemoryBarrier<'_>]);
    unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline);
    unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, c: &[u8]);
    unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32);
    unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, t: vk::Buffer, r: &[vk::BufferCopy]);
}

impl DetileCmds for crate::tape::Tape {
    unsafe fn cmd_pipeline_barrier(&self, cb: vk::CommandBuffer, s: vk::PipelineStageFlags, t: vk::PipelineStageFlags, dep: vk::DependencyFlags, m: &[vk::MemoryBarrier<'_>], b: &[vk::BufferMemoryBarrier<'_>], i: &[vk::ImageMemoryBarrier<'_>]) {
        unsafe { crate::tape::Tape::cmd_pipeline_barrier(self, cb, s, t, dep, m, b, i) }
    }
    unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
        unsafe { crate::tape::Tape::cmd_bind_pipeline(self, cb, bp, p) }
    }
    unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, c: &[u8]) {
        unsafe { crate::tape::Tape::cmd_push_constants(self, cb, layout, stages, offset, c) }
    }
    unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        unsafe { crate::tape::Tape::cmd_dispatch(self, cb, x, y, z) }
    }
    unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, t: vk::Buffer, r: &[vk::BufferCopy]) {
        unsafe { crate::tape::Tape::cmd_copy_buffer(self, cb, s, t, r) }
    }
}

/// Straight to the device: a one-shot's real command buffer, never a list's (rule 25: the tape is for those).
impl DetileCmds for dev::Dev {
    unsafe fn cmd_pipeline_barrier(&self, cb: vk::CommandBuffer, s: vk::PipelineStageFlags, t: vk::PipelineStageFlags, dep: vk::DependencyFlags, m: &[vk::MemoryBarrier<'_>], b: &[vk::BufferMemoryBarrier<'_>], i: &[vk::ImageMemoryBarrier<'_>]) {
        debug_assert!(!crate::tape::is_virtual(cb), "a taped command buffer straight to the device");
        unsafe { self.dev.cmd_pipeline_barrier(cb, s, t, dep, m, b, i) }
    }
    unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
        unsafe { self.dev.cmd_bind_pipeline(cb, bp, p) }
    }
    unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, c: &[u8]) {
        unsafe { self.dev.cmd_push_constants(cb, layout, stages, offset, c) }
    }
    unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        unsafe { self.dev.cmd_dispatch(cb, x, y, z) }
    }
    unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, t: vk::Buffer, r: &[vk::BufferCopy]) {
        unsafe { self.dev.cmd_copy_buffer(cb, s, t, r) }
    }
}

/// The detile runs of a texture shape: the GPU buffer of the word runs (`None` without any), the word
/// runs (tiled offset, linear offset, length; all on 4 bytes) and the byte runs.
pub(crate) struct RunSet {
    /// The word runs' device address (`table_bytes`).
    buf: Option<u64>,
    runs: Vec<[u64; 3]>,
    bytes: Vec<[u64; 3]>,
}

/// Splits detile runs into word runs (offsets and length on 4 bytes, for detile.comp) and byte runs.
fn split_runs(runs: Vec<[u64; 3]>) -> (Vec<[u64; 3]>, Vec<[u64; 3]>) {
    runs.into_iter().partition(|r| r[0] % 4 == 0 && r[1] % 4 == 0 && r[2] % 4 == 0)
}


/// The table `detile_rows.comp` reads for a texture and its run count, when the pass can take the
/// texture: every run's offsets and length on 4 bytes (the pass copies words; a shape with any run
/// off 4 bytes goes to the flat runs, whose byte runs buffer copies take), sums within 32 bits.
fn row_words(info: &frame::texture::TextureInfo) -> Option<(Vec<u32>, u32)> {
    let r = info.detile_row_runs().ok().filter(|r| r.count > 0 && r.count < 1 << 32)?;
    let aligned = r.pattern.iter().all(|p| p.iter().all(|v| v % 4 == 0)) && r.rows.iter().all(|w| w.iter().all(|v| v % 4 == 0));
    let max_t = r.rows.iter().map(|w| w[0]).max().unwrap_or(0) + r.pattern.iter().map(|p| p[0] + p[2]).max().unwrap_or(0);
    let max_l = r.rows.iter().map(|w| w[1]).max().unwrap_or(0) + r.pattern.iter().map(|p| p[1] + p[2]).max().unwrap_or(0);
    if !aligned || max_t >= 1 << 32 || max_l >= 1 << 32 {
        return None;
    }
    Some((r.words()?, r.count as u32))
}


#[cfg(test)]
mod tests {
    use super::*;
    use frame::d3d::ResourceDesc;
    use frame::texture::{TexKey, TextureInfo};

    /// A 256x256 R8 texture with its full chain (rec5 placed 0xb45fbc000)
    /// has runs off 4 bytes in its small levels. Word runs and byte runs together copy exactly what the
    /// CPU detile gives, and the word runs alone are what detile.comp may take.
    #[test]
    fn byte_runs_complete_the_word_runs() {
        for (format, layout) in [(61, 0x105), (49, 0x102), (56, 1), (61, 0x10a)] {
            let desc = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 0, format, samples: 1, quality: 0, layout, flags: 0 };
            let info = TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0).unwrap();
            let frame::texture::Source::TitleMemory { tiled_bytes, .. } = info.source else { panic!() };
            let tiled: Vec<u8> = (0..tiled_bytes).map(|i| ((i * 31) >> 3) as u8).collect();
            let want = info.detile(&tiled).unwrap();
            let (words, bytes) = split_runs(info.detile_runs().unwrap());
            assert!(!bytes.is_empty(), "fmt {format} layout {layout:#x}: no byte runs");
            assert!(words.iter().all(|r| r[0] % 4 == 0 && r[1] % 4 == 0 && r[2] % 4 == 0));
            // Few byte runs (buffer copy regions), all in the small levels.
            assert!(bytes.len() < 256, "fmt {format} layout {layout:#x}: {} byte runs", bytes.len());
            let mut out = vec![0u8; want.len()];
            let mut seen = vec![false; want.len()];
            for [t, l, n] in words.iter().chain(&bytes) {
                for k in 0..*n as usize {
                    assert!(!seen[*l as usize + k], "runs overlap");
                    seen[*l as usize + k] = true;
                }
                out[*l as usize..][..*n as usize].copy_from_slice(&tiled[*t as usize..][..*n as usize]);
            }
            assert_eq!(out, want, "fmt {format} layout {layout:#x}");
            // No word a word run writes holds a byte of a byte run.
            let word_cover: std::collections::HashSet<u64> = words.iter().flat_map(|r| (r[1] / 4)..(r[1] + r[2]) / 4).collect();
            assert!(bytes.iter().all(|r| (r[1]..r[1] + r[2]).all(|b| !word_cover.contains(&(b / 4)))));
        }
    }

    /// GPU probe (seconds, not run by `cargo test`: `cargo test --release -p vkback gpu_detile -- --ignored`
    /// through the GPU lock): detile.comp's word runs plus the byte runs' buffer copies, recorded by
    /// `record_detile` as the live fill does, give the CPU detile's bytes on the device, for full chains of
    /// 1-, 2-, 4- and 16-byte formats in the swizzle modes the title uses. Where the row table takes the
    /// shape (`row_words`: no byte runs), detile_rows.comp gives the same bytes.
    #[test]
    #[ignore = "GPU"]
    fn gpu_detile_matches_the_cpu_detile() {
        let d = dev::Dev::new().expect("device");
        let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/detile.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let detile = unsafe {
            let m = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
            let pl = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).unwrap();
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/detile_rows.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let mr = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let cr = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(mr).name(c"main")).layout(pl);
            (d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).unwrap()[0], pl, d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[cr], None).unwrap()[0])
        };
        let (mut checked, mut rows_checked) = (0, 0);
        for (format, layout, w, h) in [(61, 0x105, 256, 256), (61, 0x102, 300, 77), (49, 0x105, 512, 512), (56, 1, 64, 64), (54, 0x10a, 1024, 512), (28, 0x105, 256, 128), (98, 0x109, 512, 512), (2, 0x102, 64, 32)] {
            let desc = ResourceDesc { dimension: 3, alignment: 0, width: w, height: h, depth_or_array: 1, mips: 0, format, samples: 1, quality: 0, layout, flags: 0 };
            let info = TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0).unwrap();
            let frame::texture::Source::TitleMemory { tiled_bytes, .. } = info.source else { panic!() };
            let tiled: Vec<u8> = (0..tiled_bytes).map(|i| ((i * 2654435761) >> 13) as u8).collect();
            let want = info.detile(&tiled).unwrap();
            let (words, bytes) = split_runs(info.detile_runs().unwrap());
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let src = d.buffer(tiled_bytes, usage, true).unwrap();
            let lin = d.buffer(want.len() as u64 + 4, usage, true).unwrap();
            let rb = d.buffer(words.len() as u64 * 12 + 4, usage, true).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(tiled.as_ptr(), src.ptr, tiled.len());
                std::ptr::write_bytes(lin.ptr, 0xee, want.len());
                let wv: Vec<u32> = words.iter().flat_map(|r| [r[0] as u32, r[1] as u32, r[2] as u32]).collect();
                std::ptr::copy_nonoverlapping(wv.as_ptr().cast::<u8>(), rb.ptr, wv.len() * 4);
            }
            let mut pc = [0u8; 32];
            pc[..8].copy_from_slice(&src.addr.to_le_bytes());
            pc[8..16].copy_from_slice(&lin.addr.to_le_bytes());
            pc[16..24].copy_from_slice(&rb.addr.to_le_bytes());
            pc[24..28].copy_from_slice(&(words.len() as u32).to_le_bytes());
            let work = [FillWork {
                dispatches: if words.is_empty() { vec![] } else { vec![(detile.0, pc, words.len() as u32)] },
                byte_copies: bytes.iter().map(|&[t, l, n]| (src.buf, vk::BufferCopy { src_offset: t, dst_offset: l, size: n })).collect(),
                lin: lin.buf,
                image: vk::Image::null(),
                regions: vec![],
                pieces: vec![],
                lin_off: 0,
                bytes: want.len() as u64,
                partial: false,
            }];
            d.one_shot(|cb| unsafe {
                record_detile(&d, detile.1, cb, &work);
                let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[b], &[], &[]);
            })
            .unwrap();
            let got = unsafe { std::slice::from_raw_parts(lin.ptr, want.len()) };
            assert_eq!(got, &want[..], "fmt {format} layout {layout:#x} {w}x{h}: {} word runs {} byte runs", words.len(), bytes.len());
            checked += 1;
            // The row-factored pass over the same bytes, where it takes the shape (exactly the shapes without byte runs).
            let table = row_words(&info);
            assert_eq!(table.is_some(), bytes.is_empty(), "fmt {format} layout {layout:#x} {w}x{h}: row table against byte runs");
            if let Some((tw, count)) = table {
                assert_eq!(count as usize, words.len());
                let tb = d.buffer(tw.len() as u64 * 4, usage, true).unwrap();
                unsafe {
                    std::ptr::write_bytes(lin.ptr, 0xee, want.len());
                    std::ptr::copy_nonoverlapping(tw.as_ptr().cast::<u8>(), tb.ptr, tw.len() * 4);
                }
                pc[16..24].copy_from_slice(&tb.addr.to_le_bytes());
                pc[24..28].copy_from_slice(&count.to_le_bytes());
                let work = [FillWork { dispatches: vec![(detile.2, pc, count)], byte_copies: vec![], lin: lin.buf, image: vk::Image::null(), regions: vec![], pieces: vec![], lin_off: 0, bytes: want.len() as u64, partial: false }];
                d.one_shot(|cb| unsafe {
                    record_detile(&d, detile.1, cb, &work);
                    let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                    d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[b], &[], &[]);
                })
                .unwrap();
                let got = unsafe { std::slice::from_raw_parts(lin.ptr, want.len()) };
                assert_eq!(got, &want[..], "rows: fmt {format} layout {layout:#x} {w}x{h}: {count} runs");
                rows_checked += 1;
                d.free_buf(tb);
            }
            for b in [src, lin, rb] {
                d.free_buf(b);
            }
        }
        assert_eq!(checked, 8);
        assert!(rows_checked >= 2, "only {rows_checked} shapes took the row table");
    }
}
