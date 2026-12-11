//! Live: keeping the textures filled from title memory up to date. The write watch's upkeep
//! (`watch_texture`, `gpu_wrote`, `title_written`) and the refills: `refresh_dirty` for the
//! textures the watch marked (and those whose last refill was refused, `TexWatch::refused`), and
//! the dirty-texture refresh. Moved out of lib.rs (AGENTS.md rule 4) with
//! the fix of audit A1.

use crate::*;

impl VulkanBackend {
    /// Live: from now on, `id` is filled again when the PE side reports its memory written. Not
    /// render targets, depth or UAV textures: the GPU writes those, so their host image is what
    /// counts and a fill from title memory would undo it (trigger (c): GPU writes need no fill).
    pub(crate) fn watch_texture(&mut self, id: u64, img: &Img, info: &frame::texture::TextureInfo, pieces: Vec<(u64, u64)>) {
        const GPU_WRITTEN: u32 = 1 | 2 | 4;
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { return };
        if img.desc.flags & GPU_WRITTEN != 0 {
            return;
        }
        self.texw.add(id, (address, tiled_bytes), pieces);
        self.texw.publish();
    }

    /// Live: the GPU wrote `id` (a copy into it): its host image is the contents from now on.
    pub(crate) fn gpu_wrote(&mut self, id: u64) {
        if self.texw.watched(id) {
            self.texw.remove(id);
            self.texw.publish();
            self.tex_keys.remove(&id);
        }
    }

    /// Live: the PE side reports title memory written (`vicrec::event::WRITTEN`): the watched
    /// textures there are dirty and are filled again at the next [`Self::refresh_dirty`].
    pub fn title_written(&mut self, ranges: &[(u64, u64)]) {
        self.gap_reports(ranges);
        let tm = self.tm.as_ref();
        // By backing address, not `locate`'s device address: in sparse-window mode that is one per view, so a
        // DirectStorage write through the pool window never matched the texture's own view (vk50: blocks of
        // streamed textures stayed as the recycled pages' old contents).
        let spent = std::cell::Cell::new(std::time::Duration::ZERO);
        self.texw.written(ranges, |a| {
            let t0 = crate::tick::Tick::now();
            let r = tm.and_then(|t| t.backing(a));
            spent.set(spent.get() + crate::tick::Stamp::since(&t0));
            r
        });
        self.pf_add("tex:  of which backing lookups (umem state lock)", spent.get());
    }

    /// Live: fills the dirty textures again, all of them into the setup command buffer (which goes
    /// ahead of the next batch: no submission or wait of their own). Called before each Execute's
    /// lists and at presents.
    pub fn refresh_dirty(&mut self) {
        // The refused refills whose next try is due (`backoff`) are dirty again.
        self.texw.tick(self.frame_no);
        if self.texw.dirty.is_empty() || self.tex.is_none() {
            return;
        }
        // Bounded per call (`VKB_REFRESH_MS`, default 4 ms of recording): the renderer thread also
        // answers the title's fences; what is left stays dirty for the next call.
        static LIMIT: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| std::time::Duration::from_micros(crate::envc!("VKB_REFRESH_MS").ok().and_then(|v| v.parse::<f64>().ok()).map_or(4000, |ms| (ms * 1000.0) as u64)));
        let t0 = crate::tick::Tick::now();
        let (mut temps, mut work) = (vec![], vec![]);
        let mut ids = self.texw.take_dirty().into_iter();
        while let Some(id) = ids.next() {
            if t0.elapsed() >= limit {
                self.texw.dirty.insert(id);
                self.texw.dirty.extend(ids);
                break;
            }
            let (Some(img), Some(&(k, old))) = (self.images.get(&id).copied(), self.tex_keys.get(&id)) else {
                self.texw.remove(id);
                continue;
            };
            if old == GPU_UNFILLED {
                // Its first fill was refused for now: the whole first fill again (`upload`: the
                // provider's description, the levels held, the watch). Refused again, it keeps
                // its place in the retries; anything else that leaves it without a key ends them.
                self.tex_keys.remove(&id);
                let r = self.upload(id, &img, Some(k));
                if let Err(e) = r {
                    self.note("texture first fill failed at a retry (tried again later)", || format!("{id:#x}: {e}"));
                    self.tex_keys.insert(id, (k, GPU_UNFILLED));
                    self.texw.refused(id);
                } else if self.tex_filled(id) {
                    self.refreshed.0 += 1;
                    self.note("texture filled at a retry of its first fill (its memory was not all there before)", || format!("{id:#x}"));
                } else if !self.tex_keys.contains_key(&id) {
                    self.texw.remove(id);
                }
                continue;
            }
            // GPU-filled: the description is kept from the first fill (no provider call), shared, not
            // copied (a deep clone of its subresources per refresh before).
            let kept = if old == GPU_FILLED { self.fill_info.get(&id).cloned() } else { None };
            // A partly filled texture due by time alone: read again only if its mapped backing changed.
            let timer = self.texw.by_timer(id);
            if let (true, Some(info)) = (timer, kept.as_ref()) {
                let fp = self.tm.as_ref().map_or(0, |t| t.backing_fingerprint(fill::address_of(info), fill::tiled_of(info)));
                if self.texw.partial_unchanged(id, fp) {
                    continue;
                }
            }
            let got = match kept {
                Some(info) => Some((info, None)),
                None => {
                    let t1 = crate::tick::Tick::now();
                    let r = (self.tex.as_mut().unwrap())(&k);
                    self.pf("tex:  of which provider (description, CPU detile)", t1);
                    r.map(|(i, d)| (std::sync::Arc::new(i), d))
                }
            };
            match got {
                Some((info, None)) if old == GPU_FILLED => {
                    let t1 = crate::tick::Tick::now();
                    let prepared = self.gpu_fill_prepare(&img, &info, &mut temps, &mut work, true, true);
                    self.pf("tex:  of which fill prepare (runs, buffers)", t1);
                    match prepared {
                        Ok(fill::Prepared::Yes) => {
                            self.refreshed.0 += 1;
                            self.refreshed.1 += info.contents_bytes;
                            let t1 = crate::tick::Tick::now();
                            let (pieces, partial) = work.last().map(|w| (w.pieces.clone(), w.partial)).unwrap_or_default();
                            self.texw.set_dev(id, pieces);
                            self.pf("tex:  of which watch upkeep (set_dev)", t1);
                            if partial {
                                let fp = self.tm.as_ref().map_or(0, |t| t.backing_fingerprint(fill::address_of(&info), fill::tiled_of(&info)));
                                let named = self.naming.contains_key(&id);
                                self.texw.partial(id, fp, named);
                            } else {
                                self.texw.partial_complete(id, timer);
                                self.refill_recovered(id);
                            }
                        }
                        // Not now: it keeps the contents of its last fill and stays on the list
                        // (`TexWatch::refused`, tried again by `backoff`'s rule). The watch follows
                        // the mapping as it is now, so a write through the pool window finds the
                        // texture after a remapping (matched by backing address).
                        // The fill ring is full: this one and the rest of the list stay dirty for the next
                        // call (the GPU frees the ring meanwhile); they keep their last contents.
                        Ok(fill::Prepared::Busy) => {
                            self.note("texture refills put off: the fill ring is full (the rest of the list at the next refresh)", || format!("{id:#x}, {} more", ids.len()));
                            self.texw.dirty.insert(id);
                            self.texw.dirty.extend(ids.by_ref());
                        }
                        Ok(fill::Prepared::NotNow(held)) => {
                            self.texw.set_dev(id, held);
                            self.texw.stale_mark(id, crate::texwatch::Stale::Old);
                            let what = if fill::partial_fill_on() { "texture refill put off: none of its memory is mapped (streamed out; the last fill kept, tried again later)" } else { "texture refill refused for now: stale until its memory is all there (tried again later)" };
                            self.refill_refused(id, what);
                        }
                        // For good: a texture filled once whose shape the pass no longer takes cannot
                        // happen by reading (the shape is the kept description's); counted if it does.
                        Ok(fill::Prepared::Never) => self.note("texture refill refused for good (stale, no retry)", || format!("{id:#x}")),
                        Err(e) => {
                            self.note("texture refill failed: a buffer could not be made (tried again later)", || format!("{id:#x}: {e}"));
                            self.texw.refused(id);
                        }
                    }
                    let t1 = crate::tick::Tick::now();
                    self.record_fills(&mut work, &mut temps);
                    self.pf("tex:  of which record (setup work, its flushes)", t1);
                }
                Some((info, Some(data))) => {
                    // The key (the contents' hash) only once the upload is recorded: a failed
                    // upload leaves the texture as it was, to be tried again.
                    match self.upload_info(&img, &info, &data) {
                        Ok(()) => {
                            self.tex_keys.insert(id, (k, hash_bytes(&data)));
                            self.refreshed.0 += 1;
                            self.refreshed.1 += data.len() as u64;
                            self.refill_recovered(id);
                        }
                        Err(e) => {
                            self.note("texture refresh upload failed (tried again later)", || format!("{id:#x}: {e}"));
                            self.texw.refused(id);
                        }
                    }
                }
                // The provider has no contents for it now (its memory is not readable, or it gives
                // a description without bytes for a texture the CPU detiled before): stale, tried again.
                _ => self.refill_refused(id, "texture refresh without contents from the provider: stale (tried again later)"),
            }
        }
        if let Err(e) = self.gpu_fill_submit(std::mem::take(&mut work)) {
            self.note("texture refresh on the GPU failed", || e);
        }
        for t in temps {
            self.release_temp(t);
        }
        self.texw.publish();
        self.pf("tex: refresh dirty (recorded, no wait)", t0);
    }

    /// A refill of `id` was refused for a cause that can pass: counted under `what` with how often
    /// it has failed in a row, and tried again later (`TexWatch::refused`).
    fn refill_refused(&mut self, id: u64, what: &str) {
        let tries = self.texw.refused(id);
        self.note(what, || format!("{id:#x} (try {tries})"));
    }

    /// A refill of `id` worked: if earlier ones were refused, that is over (counted: the audit's
    /// question whether a refused refill ever succeeds later).
    fn refill_recovered(&mut self, id: u64) {
        if let Some(tries) = self.texw.filled(id) {
            self.note("texture refilled after refusals (its memory is all there again)", || format!("{id:#x} after {tries} refused"));
        }
    }
}
