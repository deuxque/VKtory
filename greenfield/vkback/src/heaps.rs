//! Shader-visible descriptor heap tracking and disjoint secondary-heap slot allocation.
//!
//! `vkback` backs set 0 with a single descriptor buffer (`dbuf0`, `layout::HEAP_SLOTS` typed slots
//! plus raw-buffer twins at `index | RAW_TWIN`). When a title binds a second shader-visible
//! CBV/SRV/UAV heap (such as Series S's FSR4 upscaler heap), giving its slots local indices `0..`
//! aliases and clobbers the primary heap's slots `0..` (including bindless slot 17, the 182 MB
//! instance/cluster buffer).
//!
//! This table assigns the primary view heap `slot_base = 0` (`[0, primary_slots)`) and every
//! secondary view heap a stable, non-overlapping `slot_base` inside `[primary_slots, total_slots)`
//! (allocated once at creation, never shifted by later creations/removals, reclaimed on destroy).
//! `set_heaps` sets `cbv_heap_start = heap.start.wrapping_sub(slot_base * 32)` so `SetTable`
//! byte offsets (`table.wrapping_sub(cbv_heap_start)`) land directly on `slot_base + local_idx`
//! and raw twins land on `(slot_base + local_idx) | RAW_TWIN`.

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Heap {
    pub kind: u32,
    pub start: u64,
    pub count: u32,
    pub slot_base: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeapOverflow {
    pub count: u32,
    pub primary_slots: u32,
    pub total_slots: u32,
}

pub(crate) struct HeapTable {
    heaps: HashMap<u64, Heap>,
    primary_id: Option<u64>,
    primary_range: (u64, u64),
    /// Non-primary view heaps: `(start, end, slot_base)`.
    secondary_views: Vec<(u64, u64, u32)>,
    /// Allocated `[start_slot, end_slot)` intervals in `[primary_slots, total_slots)`, sorted.
    secondary_used: Vec<(u32, u32)>,
    primary_slots: u32,
    total_slots: u32,
}

impl HeapTable {
    pub(crate) fn new(primary_slots: u32, total_slots: u32) -> Self {
        let primary_slots = primary_slots.min(total_slots);
        Self {
            heaps: HashMap::new(),
            primary_id: None,
            primary_range: (0, 0),
            secondary_views: Vec::new(),
            secondary_used: Vec::new(),
            primary_slots,
            total_slots,
        }
    }

    pub(crate) fn get(&self, id: &u64) -> Option<&Heap> {
        self.heaps.get(id)
    }

    /// Returns any live heap whose title VA range overlaps `[start, start + bytes(kind, count))`.
    pub(crate) fn overlapping(&self, kind: u32, start: u64, count: u32) -> Option<Heap> {
        let bytes = |k: u32, n: u32| u64::from(n) * if k == 0 { 32 } else { 16 };
        let end = start.saturating_add(bytes(kind, count));
        self.heaps
            .values()
            .copied()
            .find(|h| h.start < end && start < h.start.saturating_add(bytes(h.kind, h.count)))
    }

    /// Inserts a shader-visible heap. For `kind == 0` (CBV/SRV/UAV), assigns `slot_base = 0` to
    /// the primary heap and a stable, non-overlapping `slot_base >= primary_slots` to every
    /// secondary heap. Returns `Err(HeapOverflow)` without inserting if a secondary heap cannot
    /// fit below `total_slots`.
    pub(crate) fn insert(&mut self, id: u64, kind: u32, start: u64, count: u32) -> Result<Heap, HeapOverflow> {
        // Re-creating the same id: release its old range first.
        let _ = self.remove(id);
        let slot_base = if kind == 0 {
            if self.primary_id.is_none() && count <= self.primary_slots {
                self.primary_id = Some(id);
                0
            } else {
                self.alloc_secondary(count)?
            }
        } else {
            0
        };
        let heap = Heap { kind, start, count, slot_base };
        self.heaps.insert(id, heap);
        self.rebuild_views();
        Ok(heap)
    }

    pub(crate) fn remove(&mut self, id: u64) -> Option<Heap> {
        let h = self.heaps.remove(&id)?;
        if h.kind == 0 {
            if self.primary_id == Some(id) {
                self.primary_id = None;
            } else if h.slot_base >= self.primary_slots {
                let end = h.slot_base.saturating_add(h.count);
                self.secondary_used.retain(|&(s, e)| !(s == h.slot_base && e == end));
            }
            self.rebuild_views();
        }
        Some(h)
    }

    fn alloc_secondary(&mut self, count: u32) -> Result<u32, HeapOverflow> {
        let mut cur = self.primary_slots;
        for &(s, e) in &self.secondary_used {
            if let Some(end) = cur.checked_add(count)
                && end <= s
            {
                self.secondary_used.push((cur, end));
                self.secondary_used.sort_unstable_by_key(|&(a, _)| a);
                return Ok(cur);
            }
            cur = cur.max(e);
        }
        if let Some(end) = cur.checked_add(count)
            && end <= self.total_slots
        {
            self.secondary_used.push((cur, end));
            self.secondary_used.sort_unstable_by_key(|&(a, _)| a);
            return Ok(cur);
        }
        Err(HeapOverflow { count, primary_slots: self.primary_slots, total_slots: self.total_slots })
    }

    fn rebuild_views(&mut self) {
        self.primary_range = self
            .primary_id
            .and_then(|id| self.heaps.get(&id))
            .map(|h| (h.start, h.start + u64::from(h.count) * 32))
            .unwrap_or((0, 0));
        self.secondary_views.clear();
        for (&id, h) in &self.heaps {
            if h.kind == 0 && Some(id) != self.primary_id {
                self.secondary_views.push((h.start, h.start + u64::from(h.count) * 32, h.slot_base));
            }
        }
    }

    /// `[start, end)` VA range of the primary CBV/SRV/UAV heap (`slot_base == 0`).
    #[inline]
    pub(crate) fn primary_view_range(&self) -> (u64, u64) {
        self.primary_range
    }

    /// Maps a CBV/SRV/UAV slot title VA to its global `dbuf0` slot index.
    #[inline]
    pub(crate) fn slot_index(&self, addr: u64) -> Option<u32> {
        let (s, e) = self.primary_range;
        if addr >= s && addr < e {
            return Some(((addr - s) >> 5) as u32);
        }
        self.secondary_views
            .iter()
            .find(|&&(s, e, _)| addr >= s && addr < e)
            .map(|&(s, _, base)| base + ((addr - s) >> 5) as u32)
    }

    /// Effective `cbv_heap_start` for `SetDescriptorHeaps(heaps)` so `table.wrapping_sub(start)`
    /// produces `(slot_base + local_idx) * 32` for both primary and secondary view heaps.
    pub(crate) fn cbv_heap_start(&self, bound: &[u64]) -> u64 {
        bound
            .iter()
            .filter_map(|i| self.heaps.get(i))
            .find(|x| x.kind == 0)
            .map_or(0, |x| x.start.wrapping_sub(u64::from(x.slot_base) * 32))
    }

    /// Maps a sampler slot title VA to its local sampler heap index (`0..2048`).
    pub(crate) fn sampler_slot(&self, addr: u64) -> Option<u32> {
        self.heaps
            .values()
            .find(|h| h.kind == 1 && addr >= h.start && addr < h.start + u64::from(h.count) * 16)
            .map(|h| ((addr - h.start) / 16) as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{HEAP_SLOTS, PRIMARY_HEAP_SLOTS, SECONDARY_HEAP_SLOTS};

    #[test]
    fn primary_and_secondary_slot_17_are_disjoint_and_tables_match() {
        let mut t = HeapTable::new(PRIMARY_HEAP_SLOTS, HEAP_SLOTS);
        let h_main = t.insert(1, 0, 0x059b_0000, PRIMARY_HEAP_SLOTS).unwrap();
        let h_fsr = t.insert(2, 0, 0x432e_6900, 1024).unwrap();
        assert_eq!(h_main.slot_base, 0);
        assert_eq!(h_fsr.slot_base, PRIMARY_HEAP_SLOTS);

        // Slot 17 in each heap maps to a distinct global index in dbuf0.
        let main_17 = t.slot_index(h_main.start + 17 * 32).unwrap();
        let fsr_17 = t.slot_index(h_fsr.start + 17 * 32).unwrap();
        assert_eq!(main_17, 17);
        assert_eq!(fsr_17, PRIMARY_HEAP_SLOTS + 17);
        assert_ne!(main_17, fsr_17);

        // SetTable byte offsets (`table.wrapping_sub(cbv_heap_start)`) land on global slot * 32.
        let start_main = t.cbv_heap_start(&[1]);
        let start_fsr = t.cbv_heap_start(&[2]);
        assert_eq!((h_main.start + 17 * 32).wrapping_sub(start_main) as u32, main_17 * 32);
        assert_eq!((h_fsr.start + 17 * 32).wrapping_sub(start_fsr) as u32, fsr_17 * 32);

        // Even a secondary heap at a low VA (`start < slot_base * 32`) wraps cleanly.
        let h_low = t.insert(3, 0, 0x0010_0000, 256).unwrap();
        assert_eq!(h_low.slot_base, PRIMARY_HEAP_SLOTS + 1024);
        let low_5 = t.slot_index(h_low.start + 5 * 32).unwrap();
        let start_low = t.cbv_heap_start(&[3]);
        assert_eq!((h_low.start + 5 * 32).wrapping_sub(start_low) as u32, low_5 * 32);
    }

    #[test]
    fn third_heap_never_shifts_second_and_reclaim_works() {
        let mut t = HeapTable::new(PRIMARY_HEAP_SLOTS, HEAP_SLOTS);
        t.insert(1, 0, 0x059b_0000, PRIMARY_HEAP_SLOTS).unwrap();
        let h2 = t.insert(2, 0, 0x432e_6900, 1024).unwrap();
        let h3 = t.insert(3, 0, 0x4400_0000, 512).unwrap();
        assert_eq!(h2.slot_base, PRIMARY_HEAP_SLOTS);
        assert_eq!(h3.slot_base, PRIMARY_HEAP_SLOTS + 1024);
        assert_eq!(t.slot_index(h2.start + 17 * 32), Some(PRIMARY_HEAP_SLOTS + 17));

        // Destroying heap 2 reclaims its range without shifting heap 3.
        t.remove(2);
        assert_eq!(t.slot_index(h2.start + 17 * 32), None);
        assert_eq!(t.slot_index(h3.start + 10 * 32), Some(PRIMARY_HEAP_SLOTS + 1024 + 10));

        // A new secondary heap reuses the reclaimed slot range at PRIMARY_HEAP_SLOTS.
        let h4 = t.insert(4, 0, 0x4500_0000, 512).unwrap();
        assert_eq!(h4.slot_base, PRIMARY_HEAP_SLOTS);
    }

    #[test]
    fn secondary_overflow_fails_instead_of_aliasing_primary() {
        let mut t = HeapTable::new(PRIMARY_HEAP_SLOTS, HEAP_SLOTS);
        t.insert(1, 0, 0x059b_0000, PRIMARY_HEAP_SLOTS).unwrap();
        let err = t.insert(2, 0, 0x5000_0000, SECONDARY_HEAP_SLOTS + 1).unwrap_err();
        assert_eq!(err.count, SECONDARY_HEAP_SLOTS + 1);
        assert_eq!(t.slot_index(0x5000_0000), None);
        // Primary heap slot 0 is untouched.
        assert_eq!(t.slot_index(0x059b_0000), Some(0));
    }
}
