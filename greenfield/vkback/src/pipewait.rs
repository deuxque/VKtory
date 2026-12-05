//! Waiting for pipelines (live): a draw or dispatch waits until its pipeline exists, with the
//! on-screen line while it waits.
//!
//! **No drops (hard rule, user 2026-11-27).** A draw or dispatch whose pipeline is being made
//! (translation, rectangle geometry stage or the driver's compile) waits for it, however long that
//! takes; it is never left out. Work the title runs once (a skinning or setup dispatch) and loses
//! is not redone: on a cold cache the drop-then-hold design of greenfield/overlay (frames lost
//! draws, the next frame waited for the batch) left bronze and metallic skin, black lips and
//! missing heads for the whole session (verify r1, flick/k1 and k2: 6,072 drops despite the hold).
//! The one exception is a wait in which nothing finishes for [`STUCK`] (a hung translator or
//! driver): it is given up, counted in `draws dropped being made` (`pipe_stats.1`) and noted, and
//! the frame that lost it is not shown (`pipelines_at_present`).
//!
//! **A pipeline given up is stuck, a counted failure state, not a wait that starts again** (audit
//! A26). Until 2026-11-28 a wait given up left the pipeline "being made" and cleared the wait's
//! stamp, so the next draw with it waited `STUCK` again, and every draw after it: a hung
//! translator or driver compile was a hang by instalments, one counted drop a minute. Now the
//! pipeline is marked (`Hold::stuck`, `gave_up`) and `stuck_draw` handles its later draws without
//! a wait: what finished meanwhile is taken, every [`PROBE_EVERY`] its making is pushed on without
//! waiting (its translation may have ended), and while it is not made its draws are left out like
//! a failed pipeline's ("graphics pipeline unavailable"), counted (`stuck_stats`) and noted. Their
//! frames are shown: holding every frame back for a pipeline that may never come would freeze the
//! window for the rest of the run, which is the hang again. A stuck pipeline that is made after
//! all draws from then on (counted). The same state is entered at once, without the 60 s, when a
//! translation job is found running past `STUCK` (xlate.rs).
//!
//! **The state is typed** ([`NotMade`], [`Being`]). It was the error string's prefix
//! ("being made", tested with `starts_with` at five sites): a reworded message changed what the renderer did
//! with no compile error. `no_control_flow_on_message_text` keeps it that way.
//!
//! **The line.** While the renderer waits for pipelines (any wait: a draw's, an inline make), the
//! window shows the last complete frame with "Compiling shaders N/M" in its bottom-left corner
//! (`present::Source::Overlay`) once the wait is longer than [`OVERLAY_AFTER`], again at about the
//! display rate ([`OVERLAY_EVERY`]), so a long wait never freezes the window or shows black. N/M
//! counts the pipelines draws asked for since the last frame shown: made or failed, of all. While
//! the renderer waits, every pipeline worker works (`pipejob::busy_threads`); in play, 3.
//!
//! **The line lingers** (user 2026-11-29): once shown, it stays over the title's frames for
//! [`LINGER`] after the wait. A wait in that time adds its pipelines to the numbers (shown at once,
//! without [`OVERLAY_AFTER`]) and starts the [`LINGER`] again; once it runs out the numbers start
//! from zero.
//!
//! Deviation from the reference (rule 9): the D3D12 path draws frames with those draws left out
//! (victory-gpu pipeline/make.rs `ready`, half a second per frame) and shows its count in a GDI
//! popup beside the swap chain (06a07fa8 on linux/avatarmanz, crates/victory-gpu/src/overlay.rs,
//! "building shaders done/total"). That is the drop class above; vkback owns the present, so it
//! waits instead and keeps the window alive itself. The popup's lesson is kept: a few pipelines may
//! never finish, hence [`STUCK`].
use crate::fx::{FxMap, FxSet};
use crate::{pipejob, VulkanBackend};
use std::time::{Duration, Instant};

/// Why a pipeline cannot be used now (`build_pipeline`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum NotMade {
    /// Not made yet: the caller may try again.
    Being(Being),
    /// Not made and not going to be in this run: the reason (`pipe_failed` in live).
    Failed(String),
}

/// What a pipeline that is not made yet is waiting for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Being {
    /// Its shaders are translating in the background.
    Translating,
    /// Its rectangle geometry stage is being made.
    RectStage,
    /// Refused with the rectangle geometry stage: `build_pipeline` makes it again without.
    AgainWithoutRect,
    /// On a worker; a draw's wait for it was given up after [`STUCK`].
    OnWorker,
    /// Not waited for: given up before, or its translation job runs past [`STUCK`] (`stuck_draw`).
    Stuck,
}

impl std::fmt::Display for NotMade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            NotMade::Failed(e) => e,
            NotMade::Being(Being::Translating) => "being made (shaders translating in the background)",
            NotMade::Being(Being::RectStage) => "being made (rectangle geometry stage)",
            NotMade::Being(Being::AgainWithoutRect) => "being made (again without the rectangle geometry stage)",
            NotMade::Being(Being::OnWorker) => "being made (pipeline on a worker, given up after 60 s)",
            NotMade::Being(Being::Stuck) => "given up as stuck (not waited for; drawn again once it is made)",
        })
    }
}

impl From<String> for NotMade {
    fn from(e: String) -> NotMade {
        NotMade::Failed(e)
    }
}

impl From<&str> for NotMade {
    fn from(e: &str) -> NotMade {
        NotMade::Failed(e.to_owned())
    }
}

/// How long the renderer waits for pipelines before the on-screen line is shown.
const OVERLAY_AFTER: Duration = Duration::from_millis(200);
/// How long the line stays over the title's frames after a wait that showed it.
const LINGER: Duration = Duration::from_millis(1500);
/// The line is shown again at most this often: about the display rate, so a long wait keeps the
/// window presenting (a present whose last blit is not done yet is skipped, `Presenter::show`).
const OVERLAY_EVERY: Duration = Duration::from_millis(16);
/// A draw's wait gives up (the draw is dropped, counted and noted) after this long: a hung
/// translator or driver, not a slow compile (a single pipeline takes seconds at most; verify r1).
pub(crate) const STUCK: Duration = Duration::from_secs(60);
/// A stuck pipeline's making is pushed on (without a wait) at most this often.
const PROBE_EVERY: Duration = Duration::from_millis(250);

#[derive(Default)]
pub struct Hold {
    /// The game window's presenter (moved here from `live::Live`: the line is shown from the
    /// backend's waits too).
    pub window: crate::present::Window,
    /// Pipelines a draw or dispatch asked for since the last frame shown.
    batch: FxSet<u64>,
    /// Draws and dispatches of this frame given up on (`STUCK`).
    dropped: u64,
    /// The first pipeline wait since the last frame shown.
    stall_began: Option<Instant>,
    /// The current draw's wait began (for `STUCK`).
    wait_began: Option<Instant>,
    last_line: Option<Instant>,
    /// (made or failed, all) of the earlier waits the line still counts ([`LINGER`]).
    tally: (usize, usize),
    /// The line stays over the title's frames until then ([`LINGER`]).
    line_until: Option<Instant>,
    /// Every worker at work (a wait since the last present, or the store's warm-up).
    busy: bool,
    /// Pipelines given up as stuck, and when each was last pushed on (`stuck_draw`).
    stuck: FxMap<u64, Instant>,
    /// Translation jobs found running past [`STUCK`], each said once (xlate.rs `job_stuck`).
    pub(crate) stuck_jobs: FxSet<String>,
    /// Draws and dispatches left out at once for a stuck pipeline, stuck pipelines made after all
    /// (since the start).
    stuck_stats: (u64, u64),
    /// Stalls (waits between two presents), draws given up, presents showing the line, time
    /// waited, the longest stall (since the start).
    pub stats: (u64, u64, u64, Duration, Duration),
}

impl Hold {
    pub fn new() -> Hold {
        Hold::default()
    }

    /// Whether pipeline `id` was given up as stuck and is not made yet.
    pub(crate) fn is_stuck(&self, id: u64) -> bool {
        self.stuck.contains_key(&id)
    }

    /// The title released object `id`.
    pub(crate) fn gone(&mut self, id: u64) {
        self.stuck.remove(&id);
    }
}

impl VulkanBackend {
    /// A draw or dispatch asked for pipeline `id` and it is not built: it joins the batch.
    pub(crate) fn hold_want(&mut self, id: u64) {
        if self.live {
            self.hold.batch.insert(id);
        }
    }

    /// A draw or dispatch was given up while its pipeline was being made (`STUCK`).
    pub(crate) fn hold_dropped(&mut self) {
        self.hold.dropped += 1;
    }

    /// A draw's or dispatch's pipeline was not made within what it may wait (`build_pipeline`): the
    /// draw is dropped (its frame not shown) and the pipeline is stuck from now on.
    pub(crate) fn gave_up(&mut self, id: u64) {
        self.hold.stuck.insert(id, Instant::now());
        self.hold_dropped();
    }

    /// Live: a draw or dispatch whose pipeline was given up as stuck: no wait (see the module text).
    pub(crate) fn stuck_draw(&mut self, id: u64) -> Result<(), NotMade> {
        self.collect_made(Duration::ZERO);
        let mut failed = self.pipe_failed.get(&id).cloned();
        if failed.is_none() && !self.built.contains_key(&id) && self.hold.stuck.get(&id).is_some_and(|t| t.elapsed() >= PROBE_EVERY) {
            self.hold.stuck.insert(id, Instant::now());
            // Without a wait: starts what can start now (made, or on a worker, is read below).
            if let Err(NotMade::Failed(e)) = self.build_pipeline_inner(id, false) {
                failed = Some(e);
            }
        }
        if self.built.contains_key(&id) {
            self.hold.stuck.remove(&id);
            self.hold.stuck_stats.1 += 1;
            return Ok(());
        }
        if let Some(e) = failed {
            // Its job ended with an error: a failed pipeline from here on, not a stuck one.
            self.hold.stuck.remove(&id);
            return Err(NotMade::Failed(e));
        }
        self.hold.stuck_stats.0 += 1;
        self.note("draw or dispatch left out at once: its pipeline was given up as stuck", || format!("{id:#x}"));
        Err(NotMade::Being(Being::Stuck))
    }

    /// (made or failed, all) of the batch.
    fn hold_counts(&self) -> (usize, usize) {
        let done = self.hold.batch.iter().filter(|id| self.built.contains_key(id) || self.pipe_failed.contains_key(id)).count();
        (done, self.hold.batch.len())
    }

    /// The line's text and numbers: the batch's plus those of the earlier waits it still counts.
    fn line_counts(&self) -> (String, usize, usize) {
        let (done, total) = self.hold_counts();
        let (done, total) = (done + self.hold.tally.0, total + self.hold.tally.1);
        (format!("Compiling shaders {done}/{total}"), done, total)
    }

    /// The line is still over the title's frames ([`LINGER`]).
    fn lingering(&self, now: Instant) -> bool {
        self.hold.line_until.is_some_and(|t| now < t)
    }

    /// Every worker at work (`busy`), or the play count.
    pub(crate) fn workers_busy(&mut self, busy: bool) {
        if self.hold.busy == busy {
            return;
        }
        self.hold.busy = busy;
        if let Some(w) = self.workers.as_ref() {
            w.set_active(if busy { w.all } else { pipejob::play_threads() });
        }
    }

    /// The renderer is waiting for pipelines (any wait: a draw's, an inline make): every worker
    /// works; the line goes on screen once the stall is long enough, again every [`OVERLAY_EVERY`].
    pub(crate) fn overlay_tick(&mut self) {
        if !self.live {
            return;
        }
        let now = Instant::now();
        let began = *self.hold.stall_began.get_or_insert(now);
        self.workers_busy(true);
        if (now - began < OVERLAY_AFTER && !self.lingering(now)) || self.hold.last_line.is_some_and(|t| now - t < OVERLAY_EVERY) {
            return;
        }
        self.hold.last_line = Some(now);
        let (text, done, total) = self.line_counts();
        let mut win = std::mem::take(&mut self.hold.window);
        // Presenter messages from here are rare (window changes); they go to stderr with the rest
        // of the backend's.
        if win.show(&self.d, &|f| self.queue_call(f), crate::present::Source::Overlay { text: &text, done, total }, &mut |s| eprintln!("{s}")) {
            self.hold.stats.2 += 1;
        }
        self.hold.window = win;
    }

    /// Shows the title's frame `src` (with optional premultiplied-alpha `overlay` plane) in the game window: whether it was shown.
    pub fn show_title(
        &mut self,
        src: ash::vk::Image,
        w: u32,
        h: u32,
        fmt: ash::vk::Format,
        overlay: Option<(ash::vk::Image, u32, u32, ash::vk::Format)>,
        log: &mut dyn FnMut(&str),
    ) -> bool {
        let text = self.lingering(Instant::now()).then(|| self.line_counts());
        let line = text.as_ref().map(|(t, done, total)| (t.as_str(), *done, *total));
        let mut win = std::mem::take(&mut self.hold.window);
        let shown = win.show(&self.d, &|f| self.queue_call(f), crate::present::Source::Title { src, w, h, fmt, overlay, line }, log);
        self.hold.window = win;
        shown
    }

    /// The 5-second line's part on the waits.
    pub fn hold_report(&self) -> String {
        let (h, g, l, t, m) = self.hold.stats;
        let (left_out, healed) = self.hold.stuck_stats;
        format!("pipeline waits: stalls {h} ({:.1} s, longest {:.1} s), given up {g}, presents showing the line {l}; pipelines stuck now {}, draws left out at once for them {left_out}, stuck pipelines made after all {healed}", t.as_secs_f64(), m.as_secs_f64(), self.hold.stuck.len())
    }

    /// Whether the current draw's wait is past [`STUCK`] (then it is given up: counted, noted).
    fn wait_stuck(&mut self) -> bool {
        let began = *self.hold.wait_began.get_or_insert_with(Instant::now);
        if began.elapsed() < STUCK {
            return false;
        }
        self.pipe_stats.1 += 1;
        self.hold.stats.1 += 1;
        self.note("pipeline wait given up (60 s: the draw or dispatch is dropped, its frame not shown)", || format!("{:.0} s", began.elapsed().as_secs_f64()));
        true
    }

    /// The draw's wait is over (made, failed or given up).
    pub(crate) fn wait_over(&mut self) {
        self.hold.wait_began = None;
    }

    /// Live: waits for the next translation job to end (5 ms at most, then the caller looks
    /// again); false once the draw's wait is [`STUCK`].
    pub(crate) fn wait_translation(&mut self, what: &'static str) -> bool {
        if self.wait_stuck() {
            return false;
        }
        self.overlay_tick();
        let t0 = crate::tick::Tick::now();
        crate::xlate::wait(Duration::from_millis(5));
        self.pf(what, t0);
        true
    }

    /// Live: takes what the workers finished (all of it).
    pub(crate) fn collect_made(&mut self, timeout: Duration) {
        let Some(w) = self.workers.as_ref() else { return };
        for (id, n, r) in w.take(timeout) {
            match self.making.get(&id) {
                Some((m, _)) if *m == n => {
                    let (_, part) = self.making.remove(&id).unwrap();
                    if crate::shaderstore::is_warm_id(id) {
                        // The store's warm-up made it for the driver's caches only.
                        self.store_warm_made(id, r, part);
                        continue;
                    }
                    let _ = self.pipe_made(id, r, part);
                }
                // The object went (or was made again) meanwhile.
                _ => {
                    if let Ok(p) = r {
                        unsafe { self.d.dev.destroy_pipeline(p, None) };
                    }
                }
            }
        }
    }

    /// Live: waits for `id` until it is made (or failed, or [`STUCK`]); nothing is dropped.
    pub(crate) fn wait_made(&mut self, id: u64) -> Result<(), NotMade> {
        loop {
            self.collect_made(Duration::ZERO);
            if self.built.contains_key(&id) {
                return Ok(());
            }
            if let Some(e) = self.pipe_failed.get(&id) {
                return Err(NotMade::Failed(e.clone()));
            }
            if !self.making.contains_key(&id) {
                // Refused with the rectangle geometry stage (`pipe_made`): `build_pipeline` makes
                // it again without.
                return Err(NotMade::Being(Being::AgainWithoutRect));
            }
            if self.wait_stuck() {
                return Err(NotMade::Being(Being::OnWorker));
            }
            self.overlay_tick();
            let t0 = crate::tick::Tick::now();
            self.collect_made(Duration::from_millis(5));
            self.pf("wait: pipeline being made", t0);
        }
    }

    /// Live, at each present: whether the frame is shown (not when a draw was given up); the
    /// stall's numbers; finished pipelines taken; the store's and the title's warm-ups started;
    /// the workers back to the play count once neither waits nor warms; the pipeline cache saved
    /// now and then (on a thread) when new pipelines were made.
    pub fn pipelines_at_present(&mut self, log: &mut dyn FnMut(&str)) -> bool {
        let dropped = std::mem::take(&mut self.hold.dropped);
        if let Some(began) = self.hold.stall_began.take() {
            let stalled = began.elapsed();
            self.hold.stats.0 += 1;
            self.hold.stats.3 += stalled;
            self.hold.stats.4 = self.hold.stats.4.max(stalled);
            if self.hold.last_line.is_some() {
                let (done, total) = self.hold_counts();
                log(&format!("vkback live: waited {:.2} s for pipelines before this present ({done}/{total} of the frame's made; {dropped} draws given up)", stalled.as_secs_f64()));
            }
        }
        // The line lingers after a wait that showed it; a wait while it lingers adds to it.
        let now = Instant::now();
        if self.hold.last_line.is_some() || (self.lingering(now) && !self.hold.batch.is_empty()) {
            let (done, total) = self.hold_counts();
            self.hold.tally = (self.hold.tally.0 + done, self.hold.tally.1 + total);
            self.hold.line_until = Some(now + LINGER);
        } else if !self.lingering(now) {
            self.hold.tally = (0, 0);
            self.hold.line_until = None;
        }
        self.hold.batch.clear();
        self.hold.last_line = None;
        self.frame_no += 1;
        if self.live {
            self.let_go_idle();
            self.source_sweep();
            self.trim_empty_arena_blocks();
        }
        self.collect_made(Duration::ZERO);
        if self.live {
            let t0 = crate::tick::Tick::now();
            let store_busy = self.store_warm_step();
            self.pf("warm: store step (starting recorded pipelines)", t0);
            let t0 = crate::tick::Tick::now();
            self.warm_step();
            self.workers_busy(store_busy);
            self.pf("warm: step (starting listed pipelines)", t0);
        }
        let n = self.built.len() + self.sstore.made as usize;
        if n > self.pcache_saved.1 && self.pcache_saved.0.elapsed().as_secs() >= 30 {
            self.pcache_saved = (Instant::now(), n);
            if let Some(path) = self.pcache_path.clone().filter(|_| self.pcache_off.is_none()) {
                let (dev, cache) = (self.d.dev.clone(), self.pcache);
                let _ = std::thread::Builder::new().name("vkback-pcache".into()).spawn(move || {
                    let _ = pipejob::save_cache(&dev, cache, &path);
                });
            }
        }
        dropped == 0
    }
}

impl VulkanBackend {
    /// The workers were just made: all at work if the renderer is waiting or warming.
    pub(crate) fn hold_workers_made(&mut self) {
        if self.hold.busy
            && let Some(w) = self.workers.as_ref()
        {
            w.set_active(w.all);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Audit A26 (rule 3): what the renderer does with a pipeline that is not made hangs on
    /// [`NotMade`], not on the wording of a message.
    #[test]
    fn no_control_flow_on_message_text() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let needle = ["starts_with(\"being", " made"].concat();
        let mut files = vec![];
        let mut dirs = vec![src];
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    dirs.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    files.push(p);
                }
            }
        }
        assert!(files.len() > 40, "sources not found");
        for f in files {
            let text = std::fs::read_to_string(&f).unwrap();
            assert!(!text.contains(&needle), "{}: matches a pipeline's state by its message text", f.display());
        }
    }

    #[test]
    fn a_plain_error_is_a_failure_and_reads_as_before() {
        let e: NotMade = format!("vertex {}: translate-dir: no", "00aa").into();
        assert_eq!(e, NotMade::Failed("vertex 00aa: translate-dir: no".into()));
        assert_eq!(e.to_string(), "vertex 00aa: translate-dir: no");
        assert_eq!(NotMade::from("pipeline object unknown").to_string(), "pipeline object unknown");
        assert_eq!(NotMade::Being(Being::Translating).to_string(), "being made (shaders translating in the background)");
    }
}
