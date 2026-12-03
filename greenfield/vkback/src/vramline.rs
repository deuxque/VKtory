//! The reserve lines kept free on VRAM and GTT, as pure integer arithmetic: the bytes
//! `residency::over_line` keeps back, the line that leaves for use, and whether a heap is past it.
//! No Vulkan types here; the live path and the `UMEM_MEMREPORT` line both call this.

/// A heap's reserve: bytes kept free, the line left for use, and that line as an integer percent
/// of the budget (`0` when `budget == 0`, otherwise clamped to `50..=90`, or `50..=80` on a
/// small VRAM budget).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Line {
    pub(crate) keep: u64,
    pub(crate) line: u64,
    pub(crate) pct: u8,
}

/// The reserve `residency::over_line` keeps: a quarter of the budget or 4 GiB on VRAM of 12 GiB
/// and up (the compositor could not pin its framebuffer at 14.0 of 16.3 GB); below 12 GiB a fifth
/// or 1.25 GiB, since a full 4 GiB floor leaves an 8 GB card under half its budget. GTT keeps a
/// tenth or 2 GiB. The line is the budget less that reserve, clamped to 50..=90 % (50..=80 % on a
/// small VRAM budget) so a tiny or huge heap still leaves a usable band.
pub(crate) fn line(budget: u64, vram: bool) -> Line {
    let (keep, max_pct) = if vram {
        if budget >= 12 << 30 {
            ((budget / 4).max(4 << 30), 90)
        } else {
            ((budget / 5).max(1280 << 20), 80)
        }
    } else {
        ((budget / 10).max(2 << 30), 90)
    };
    if budget == 0 {
        return Line {
            keep,
            line: 0,
            pct: 0,
        };
    }
    let pct = 100u64
        .saturating_sub((keep * 100).div_ceil(budget))
        .clamp(50, max_pct);
    let line = budget / 100 * pct;
    Line {
        keep,
        line,
        pct: pct as u8,
    }
}

/// The bytes `residency::over_line` keeps back for render targets: 3 GiB, capped to a quarter of a
/// small VRAM budget so an 8 GB card does not reserve more than it can ever fill.
pub(crate) fn target_reserve(vram_budget: u64) -> u64 {
    (3 << 30).min(vram_budget / 4)
}

/// Bytes past `line` (negative: under), with the arena's free bytes taken off use first.
pub(crate) fn past_by(usage: u64, kept: u64, free: u64, line: u64) -> i64 {
    usage.saturating_add(kept).saturating_sub(free) as i64 - line as i64
}

/// Whether a heap is past `line`; `free` is the free space inside its arena blocks.
#[cfg(test)]
pub(crate) fn past(usage: u64, kept: u64, free: u64, line: u64) -> bool {
    past_by(usage, kept, free, line) > 0
}

#[cfg(test)]
mod tests {
    use super::{line, past, target_reserve};

    const MIB: u64 = 1 << 20;
    fn mib(n: u64) -> u64 {
        n * MIB
    }

    #[test]
    fn four_gib_card_keeps_the_small_floor() {
        let l = line(mib(4096), true);
        assert_eq!(l.keep, 1280 << 20);
        assert_eq!(l.line, mib(4096) / 100 * 68);
        assert_eq!(l.pct, 68);
    }

    #[test]
    fn six_and_a_half_gib_card_leaves_eighty_percent() {
        // 6,701 MiB is what RADV reports on an RX 6600 8 GB; a fifth is 1,340.2 MiB.
        let l = line(mib(6701), true);
        assert_eq!(l.keep, mib(6701) / 5);
        assert_eq!(l.line, mib(6701) / 100 * 80);
        assert_eq!(l.pct, 80);
    }

    #[test]
    fn eight_gib_card_keeps_a_fifth() {
        let l = line(mib(8176), true);
        assert_eq!(l.keep, mib(8176) / 5);
        assert_eq!(l.line, mib(8176) / 100 * 80);
        assert_eq!(l.pct, 80);
    }

    #[test]
    fn twelve_gib_card_still_keeps_the_four_gib_floor() {
        // On 12 GiB the 4 GiB floor is 33.3 % (rounded up to 34 %), leaving a 66 % line.
        let l = line(mib(12288), true);
        assert_eq!(l.keep, 4 << 30);
        assert_eq!(l.line, mib(12288) / 100 * 66);
        assert_eq!(l.pct, 66);
    }

    #[test]
    fn sixteen_gib_card_keeps_a_quarter() {
        let l = line(mib(16384), true);
        assert_eq!(l.keep, 4 << 30);
        assert_eq!(l.line, mib(16384) / 100 * 75);
        assert_eq!(l.pct, 75);
    }

    #[test]
    fn gtt_keeps_two_gib_back() {
        let small = line(mib(8176), false);
        assert_eq!(small.keep, 2 << 30);
        assert_eq!(small.line, mib(8176) / 100 * 74);
        assert_eq!(small.pct, 74);

        let mid = line(mib(12288), false);
        assert_eq!(mid.keep, 2 << 30);
        assert_eq!(mid.line, mib(12288) / 100 * 83);
        assert_eq!(mid.pct, 83);

        let large = line(mib(16384), false);
        assert_eq!(large.keep, 2 << 30);
        assert_eq!(large.line, mib(16384) / 100 * 87);
        assert_eq!(large.pct, 87);
    }

    #[test]
    fn small_budget_uses_the_clamp_floor() {
        // 3,500 MiB with a 1,280 MiB floor leaves 63 %; the small-budget clamp allows it.
        let l = line(mib(3500), true);
        assert_eq!(l.keep, 1280 << 20);
        assert_eq!(l.line, mib(3500) / 100 * 63);
        assert_eq!(l.pct, 63);
    }

    #[test]
    fn zero_budget_does_not_divide_by_zero() {
        let l = line(0, true);
        assert_eq!(l.keep, 1280 << 20);
        assert_eq!(l.line, 0);
        assert_eq!(l.pct, 0);
    }

    #[test]
    fn target_reserve_caps_at_a_quarter_below_twelve_gib() {
        assert_eq!(target_reserve(mib(6701)), mib(6701) / 4);
        assert_eq!(target_reserve(mib(4096)), mib(4096) / 4);
        assert_eq!(target_reserve(0), 0);
        assert_eq!(target_reserve(mib(12288)), 3 << 30);
        assert_eq!(target_reserve(mib(16384)), 3 << 30);
    }

    #[test]
    fn past_is_strict_and_saturates_free_space() {
        assert!(!past(100, 0, 0, 100));
        assert!(past(101, 0, 0, 100));
        assert!(
            !past(10, 5, 20, 0),
            "free space larger than use must not underflow"
        );
        assert!(!past(10, 3, 1, 12));
        assert!(past(10, 3, 1, 11));
    }
}
