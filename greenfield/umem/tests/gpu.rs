mod common;
use common::*;
use umem::*;

const KINDS: [Kind; 3] = Kind::ALL;

#[test]
fn commit_each_kind_cpu_gpu_roundtrip() {
    let h = harness(small_cfg());
    for kind in KINDS {
        println!("  kind {kind:?}");
        let w = window(64 * MIB);
        let a = h.mem.commit(kind, w, 4 * MIB).expect("commit a");
        let b = h.mem.commit(kind, w + 8 * MIB as usize, 4 * MIB).expect("commit b");
        assert_eq!(a.kind, kind);
        // another view of block a, at 32 MiB, offset 1 MiB
        h.mem.view(&a, MIB, MIB, w + 32 * MIB as usize).unwrap();
        unsafe {
            // CPU write -> GPU copy -> CPU read through same and other view
            for i in 0..16384 { wr(w + i * 4, 0xC0DE_0000 + i as u32); }
            h.copy(w, b.addr, 64 * KIB);
            for i in [0usize, 1, 100, 16383] { assert_eq!(rd(b.addr + i * 4), 0xC0DE_0000 + i as u32); }
            let off = 2 * MIB as usize;
            for i in 0..16384 { wr(w + off + i * 4, 0xBEEF_0000 + i as u32); }
            h.copy(w + off, b.addr + MIB as usize, 64 * KIB);
            h.mem.view(&b, MIB, 64 * KIB, w + 40 * MIB as usize).unwrap();
            assert_eq!(rd(w + 40 * MIB as usize + 4), 0xBEEF_0001);
            // the view of a: window offset 0 == a[1 MiB]
            wr(w + MIB as usize, 0x1234_5678);
            assert_eq!(rd(w + 32 * MIB as usize), 0x1234_5678);
            // GPU fill -> CPU read, also GPU fill through the view address
            h.fill(w + 16, 64 * KIB, 0xAA55_AA55);
            assert_eq!(rd(w + 16), 0xAA55_AA55);
            assert_eq!(rd(w + 16 + 64 * KIB as usize - 4), 0xAA55_AA55);
            h.fill(w + 32 * MIB as usize + 4096, 4096, 0x0F0F_0F0F);
            assert_eq!(rd(w + MIB as usize + 4096), 0x0F0F_0F0F);
        }
        h.mem.decommit(&a).unwrap();
        h.mem.decommit(&b).unwrap();
    }
}

#[test]
fn views_repoint_unview_decommit_recommit() {
    let h = harness(small_cfg());
    for kind in KINDS {
        println!("  kind {kind:?}");
        let w = window(32 * MIB);
        let blk = h.mem.commit(kind, w, MIB).unwrap();
        let pool = |i: usize| w + (8 + i) * 64 * KIB as usize;
        unsafe {
            for p in 0..16usize { wr(w + p * 64 * KIB as usize, 0x1000 + p as u32); }
            // page pool: window 0 shows pages 3, window 1 shows pages 3 and 5 (two pieces), 4 KiB view too
            h.mem.view(&blk, 3 * 64 * KIB, 64 * KIB, pool(0)).unwrap();
            h.mem.view(&blk, 3 * 64 * KIB, 64 * KIB, pool(1)).unwrap();
            assert_eq!(rd(pool(0)), 0x1003);
            assert_eq!(rd(pool(1)), 0x1003);
            // re-point
            h.mem.view(&blk, 5 * 64 * KIB, 64 * KIB, pool(1)).unwrap();
            assert_eq!(rd(pool(1)), 0x1005);
            assert_eq!(rd(pool(0)), 0x1003);
            // 4 KiB piece in the middle of a window
            h.mem.view(&blk, 7 * 64 * KIB + 4096, 4096, pool(0) + 8192).unwrap();
            wr(w + 7 * 64 * KIB as usize + 4096, 0x7777);
            assert_eq!(rd(pool(0) + 8192), 0x7777);
            assert_eq!(rd(pool(0)), 0x1003); // still mapped around the hole
            // lookup agrees on both sides of the carved window
            let base = h.mem.locate(pool(0)).unwrap();
            let mid = h.mem.locate(pool(0) + 8192).unwrap();
            let after = h.mem.locate(pool(0) + 12288).unwrap();
            // (The device address is bias + title address; where the bytes live is the chunk offset.)
            assert_eq!(base.device_address, h.mem.device_bias() + pool(0) as u64);
            assert_eq!(mid.device_address, h.mem.device_bias() + pool(0) as u64 + 8192);
            let at = |a: usize| h.mem.memory_of(a).unwrap().1 - blk.extents[0].memory_offset;
            assert_eq!(at(pool(0)), 3 * 64 * KIB);
            assert_eq!(at(pool(0) + 8192), 7 * 64 * KIB + 4096);
            assert_eq!(at(pool(0) + 12288), 3 * 64 * KIB + 12288);
            let _ = after;
            assert_eq!(base.remaining, 8192);
            // unview the middle
            h.mem.unview(pool(0) + 8192, 4096).unwrap();
            assert!(!readable(pool(0) + 8192));
            assert!(readable(pool(0) + 4096));
            assert!(h.mem.gpu_address_of(pool(0) + 8192).is_none());
            // decommit unmaps the primary range and every view; ranges stay reserved
            h.mem.decommit(&blk).unwrap();
            for a in [w, pool(0), pool(1), pool(0) + 12288] {
                assert!(!readable(a), "{a:#x} still readable");
                assert!(h.mem.gpu_address_of(a).is_none());
            }
            // the range is still reserved: a NOREPLACE reservation must fail
            assert!(reserve(Some(w), MIB).is_err());
            // recommit at the same address
            let blk2 = h.mem.commit(kind, w, MIB).unwrap();
            wr(w + 8, 0x4242);
            assert_eq!(rd(w + 8), 0x4242);
            h.fill(w + 4096, 4096, 0x99);
            assert_eq!(rd(w + 4096), 0x99);
            // overlapping commit is refused
            assert!(matches!(h.mem.commit(kind, w + 4096, 4096), Err(Error::Overlap)));
            // a stale block cannot be decommitted twice
            assert!(matches!(h.mem.decommit(&blk), Err(Error::UnknownBlock)));
            h.mem.decommit(&blk2).unwrap();
        }
    }
}

#[test]
fn gpu_address_of_boundaries() {
    let h = harness(small_cfg());
    let w = window(64 * MIB);
    let a = h.mem.commit(Kind::GttCached, w, 64 * KIB).unwrap();
    let b = h.mem.commit(Kind::GttCached, w + 64 * KIB as usize, 4096).unwrap(); // adjacent
    let c = h.mem.commit(Kind::GttCached, w + 2 * MIB as usize, 3 * MIB).unwrap(); // large aligned
    assert!(h.mem.gpu_address_of(w - 1).is_none());
    let (ba, oa, da) = h.mem.gpu_address_of(w).unwrap();
    assert_eq!(da, a.device_address());
    assert_eq!(ba, a.buffer());
    assert_eq!(oa, a.extents[0].buffer_offset);
    let last = h.mem.locate(w + 64 * KIB as usize - 1).unwrap();
    assert_eq!(last.offset, oa + 64 * KIB - 1);
    assert_eq!(last.remaining, 1);
    assert_eq!(last.device_address, da + 64 * KIB - 1);
    // adjacent block starts exactly where a ends
    let (_, ob, db) = h.mem.gpu_address_of(w + 64 * KIB as usize).unwrap();
    assert_eq!(db, b.device_address());
    assert_eq!(ob, b.extents[0].buffer_offset);
    assert!(h.mem.gpu_address_of(w + 64 * KIB as usize + 4096).is_none());
    // aligned big one: first, last, one past
    assert_eq!(h.mem.gpu_address_of(w + 2 * MIB as usize).unwrap().2, c.device_address());
    assert_eq!(h.mem.gpu_address_of(w + 5 * MIB as usize - 1).unwrap().2, c.device_address() + 3 * MIB - 1);
    assert!(h.mem.gpu_address_of(w + 5 * MIB as usize).is_none());
    // a, b, c share one chunk -> same buffer, offsets differ
    assert_eq!(a.buffer(), c.buffer());
    // view boundaries: view of c's last page at an odd place
    let v = w + 20 * MIB as usize;
    h.mem.view(&c, 3 * MIB - 4096, 4096, v + 4096).unwrap();
    assert!(h.mem.gpu_address_of(v).is_none());
    // A view's device address is its own place in the window; its bytes are c's last page.
    assert_eq!(h.mem.gpu_address_of(v + 4096).unwrap().2, h.mem.device_bias() + (v + 4096) as u64);
    assert_eq!(h.mem.gpu_address_of(v + 8191).unwrap().2, h.mem.device_bias() + (v + 8191) as u64);
    assert_eq!(h.mem.backing_of(v + 4096).unwrap().0, h.mem.backing_of(w + 5 * MIB as usize - 4096).unwrap().0);
    assert!(h.mem.gpu_address_of(v + 8192).is_none());
    // invalid arguments
    assert!(h.mem.view(&c, 0, 4 * MIB, v).is_err());
    assert!(h.mem.view(&c, 100, 4096, v).is_err());
    assert!(h.mem.commit(Kind::GttCached, w + 30 * MIB as usize + 1, 4096).is_err());
    for blk in [a, b, c] { h.mem.decommit(&blk).unwrap(); }
}

#[test]
fn large_commit_extents_and_chunk_reuse() {
    let cfg = Config { max_bo: 8 * MIB, ..small_cfg() };
    let h = harness(cfg);
    let w = window(256 * MIB);
    // 20 MiB with max_bo 8 MiB -> 3 extents, all dedicated (> chunk_size/2)
    let big = h.mem.commit(Kind::GttCached, w, 20 * MIB).unwrap();
    assert_eq!(big.extents.len(), 3);
    unsafe {
        wr(w + 8 * MIB as usize - 4, 11);
        wr(w + 8 * MIB as usize, 22);
        h.copy(w + 8 * MIB as usize - 4, w + 16 * MIB as usize + 4096, 4); // across the extent border: separate copies below
        assert_eq!(rd(w + 16 * MIB as usize + 4096), 11);
    }
    // a view spanning the extent border is split into two mappings
    h.mem.view(&big, 8 * MIB - 8192, 16384, w + 100 * MIB as usize).unwrap();
    unsafe {
        assert_eq!(rd(w + 100 * MIB as usize + 8188), 11);
        assert_eq!(rd(w + 100 * MIB as usize + 8192), 22);
    }
    let l1 = h.mem.locate(w + 100 * MIB as usize + 8188).unwrap();
    let l2 = h.mem.locate(w + 100 * MIB as usize + 8192).unwrap();
    assert_eq!(l1.remaining, 4);
    let mem = |a: usize| h.mem.memory_of(a).unwrap().0;
    assert_ne!(mem(w + 100 * MIB as usize + 8188), mem(w + 100 * MIB as usize + 8192), "two extents, two buffer objects");
    let _ = l2;
    h.mem.decommit(&big).unwrap();
    assert_eq!(h.mem.budget(Kind::GttCached).used, 0);
    assert!(h.mem.budget(Kind::GttCached).held <= 16 * MIB, "dedicated chunks freed, at most one empty shared chunk kept");

    // many small commits share a chunk; freeing makes room again; empty chunks go away
    let before = h.mem.stats();
    let blocks: Vec<_> = (0..64).map(|i| h.mem.commit(Kind::GttCached, w + 128 * MIB as usize + i * 256 * KIB as usize, 256 * KIB).unwrap()).collect();
    let after = h.mem.stats();
    // chunk size is min(chunk_size 16 MiB, max_bo 8 MiB) = 8 MiB: 16 MiB of commits = 2 chunks, one kept from before
    assert_eq!(after.chunks_created - before.chunks_created, 1, "64 x 256 KiB fit two 8 MiB chunks (one reused)");
    let distinct: std::collections::HashSet<_> = blocks.iter().map(|b| ash::vk::Handle::as_raw(b.memory())).collect();
    assert_eq!(distinct.len(), 2);
    assert_eq!(h.mem.budget(Kind::GttCached).used, 16 * MIB);
    for b in blocks.iter().step_by(2) { h.mem.decommit(b).unwrap(); }
    let again = h.mem.commit(Kind::GttCached, w + 128 * MIB as usize, 256 * KIB).unwrap();
    assert_eq!(h.mem.stats().chunks_created, after.chunks_created, "reuses the freed holes");
    h.mem.decommit(&again).unwrap();
    for b in blocks.iter().skip(1).step_by(2) { h.mem.decommit(b).unwrap(); }
    assert_eq!(h.mem.budget(Kind::GttCached).used, 0);
}

#[test]
fn vram_full_spills_to_gtt_write_combined() {
    let cfg = Config { vram_limit: Some(32 * MIB), ..small_cfg() };
    let h = harness(cfg);
    let w = window(256 * MIB);
    let mut blocks = Vec::new();
    for i in 0..4 {
        blocks.push(h.mem.commit(Kind::Vram, w + i * 16 * MIB as usize, 16 * MIB).unwrap());
    }
    let kinds: Vec<_> = blocks.iter().map(|b| b.kind).collect();
    println!("  kinds: {kinds:?}");
    assert_eq!(&kinds[..2], &[Kind::Vram, Kind::Vram]);
    assert_eq!(&kinds[2..], &[Kind::GttWriteCombined, Kind::GttWriteCombined]);
    assert!(blocks[3].requested == Kind::Vram);
    assert_eq!(h.mem.stats().spills, 2);
    assert_eq!(h.mem.budget(Kind::Vram).held, 32 * MIB);
    // spilled memory works
    unsafe {
        wr(blocks[3].addr, 77);
        h.copy(blocks[3].addr, blocks[2].addr, 4096);
        assert_eq!(rd(blocks[2].addr), 77);
    }
    // freeing VRAM makes it available again
    h.mem.decommit(&blocks[0]).unwrap();
    h.mem.decommit(&blocks[1]).unwrap();
    let again = h.mem.commit(Kind::Vram, w + 100 * MIB as usize, 4 * MIB).unwrap();
    assert_eq!(again.kind, Kind::Vram);
    println!("  budget: {:?}", h.mem.budget(Kind::Vram));
}

#[test]
fn threads_commit_view_lookup() {
    let h = harness(small_cfg());
    let w = window(512 * MIB);
    let root = h.mem.commit(Kind::GttCached, w, 4 * MIB).unwrap();
    let mem = &h.mem;
    let root_ref = &root;
    let stop = std::sync::atomic::AtomicBool::new(false);
    let stop = &stop;
    std::thread::scope(|s| {
        let readers: Vec<_> = (0..3).map(|_| s.spawn(move || {
            let mut n = 0u64;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                // stable block must always resolve
                let l = mem.locate(w + 4096 * 100).expect("stable address lost");
                assert_eq!(l.offset, root_ref.extents[0].buffer_offset + 4096 * 100);
                n += 1;
            }
            n
        })).collect();
        let writers: Vec<_> = (0..4usize).map(|t| s.spawn(move || {
            let base = w + 16 * MIB as usize + t * 64 * MIB as usize;
            for i in 0..200usize {
                let b = mem.commit(Kind::GttCached, base, 64 * KIB * (1 + (i % 4) as u64)).unwrap();
                mem.view(&b, 0, 64 * KIB, base + 8 * MIB as usize).unwrap();
                mem.view(root_ref, (i as u64 % 16) * 64 * KIB, 64 * KIB, base + 16 * MIB as usize).unwrap();
                assert!(mem.gpu_address_of(base + 8 * MIB as usize + 5).is_some());
                mem.decommit(&b).unwrap();
                assert!(mem.gpu_address_of(base).is_none());
            }
            mem.unview(base + 16 * MIB as usize, 64 * KIB).unwrap();
        })).collect();
        for t in writers { t.join().unwrap(); }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let total: u64 = readers.into_iter().map(|r| r.join().unwrap()).sum();
        println!("  readers did {total} lookups during the churn");
    });
    h.mem.decommit(&root).unwrap();
}

#[test]
fn xbox_attributes() {
    assert_eq!(Kind::from_xbox_attributes(0x2404), Some(Kind::Vram));
    assert_eq!(Kind::from_xbox_attributes(0x2004), Some(Kind::GttCached));
    assert_eq!(Kind::from_xbox_attributes(0x22004), Some(Kind::GttCached));
    assert_eq!(Kind::from_xbox_attributes(0x4), None);
    assert_eq!(Kind::from_xbox_attributes(0x801), Some(Kind::Vram));
}

#[test]
fn protect_and_noaccess_commit() {
    let h = harness(small_cfg());
    let w = window(16 * MIB);
    // committed no-access (kind decided by attributes, not protection), opened later
    let b = h.mem.commit_prot(Kind::Vram, w, MIB, Prot::None).unwrap();
    assert_eq!(b.kind, Kind::Vram);
    assert!(!readable(w));
    h.fill(w, 4096, 0x1234); // the GPU does not care about CPU protection
    h.mem.protect(w, MIB, Prot::ReadWrite).unwrap();
    unsafe { wr(w + 8, 5); assert_eq!(rd(w + 8), 5); assert_eq!(rd(w), 0x1234); }
    h.mem.protect(w, 4096, Prot::None).unwrap();
    assert!(!readable(w) && readable(w + 4096));
    assert_eq!(h.mem.gpu_address_of(w).unwrap().2, b.device_address());
    h.mem.decommit(&b).unwrap();
}

#[test]
fn pool_backed_on_demand_with_spill() {
    let cfg = Config { vram_limit: Some(8 * MIB), ..small_cfg() };
    let h = harness(cfg);
    let w = window(2048 * MIB);
    // 1 GiB of pool address space in 4 MiB chunks; only touched chunks get memory
    let pool = h.mem.create_pool(Kind::Vram, GIB, 4 * MIB).unwrap();
    assert_eq!(h.mem.budget(Kind::Vram).held, 0);
    assert_eq!(h.mem.pool_chunk_kind(pool, 0), None);
    let v1 = w;
    let v2 = w + 512 * MIB as usize;
    h.mem.pool_view(pool, 0, 64 * KIB, v1).unwrap(); // chunk 0
    assert_eq!(h.mem.budget(Kind::Vram).held, 4 * MIB);
    // the same physical page at a second address, and a view crossing chunk 1/2
    h.mem.pool_view(pool, 0, 64 * KIB, v2).unwrap();
    assert_eq!(h.mem.budget(Kind::Vram).held, 4 * MIB, "no new backing for a second view");
    unsafe { wr(v1 + 16, 99); assert_eq!(rd(v2 + 16), 99); }
    h.mem.pool_view(pool, 4 * MIB + 3 * MIB, 2 * MIB, v1 + MIB as usize).unwrap(); // chunks 1 and 2
    assert_eq!(h.mem.pool_chunk_kind(pool, 4 * MIB), Some(Kind::Vram));
    assert_eq!(h.mem.pool_chunk_kind(pool, 8 * MIB), Some(Kind::GttWriteCombined), "limit 8 MiB: third chunk spills");
    assert_eq!(h.mem.stats().spills, 1);
    // GPU sees views of both kinds
    let mem = |a: usize| h.mem.memory_of(a).unwrap().0;
    assert_ne!(mem(v1 + MIB as usize), mem(v1 + 2 * MIB as usize), "two chunks of two kinds");
    h.fill(v1 + MIB as usize, 4096, 0xABCD);
    unsafe { assert_eq!(rd(v1 + MIB as usize), 0xABCD); }
    // release chunk 0 (views at v1 and v2 go away), then it can be backed again
    h.mem.pool_release(pool, 0, 4 * MIB).unwrap();
    assert!(!readable(v1) && !readable(v2));
    assert_eq!(h.mem.pool_chunk_kind(pool, 0), None);
    h.mem.pool_view(pool, 0, 64 * KIB, v2).unwrap();
    assert_eq!(h.mem.pool_chunk_kind(pool, 0), Some(Kind::Vram));
    h.mem.destroy_pool(pool).unwrap();
    assert!(!readable(v2));
    assert_eq!(h.mem.budget(Kind::Vram).held, 0);
    assert_eq!(h.mem.budget(Kind::GttWriteCombined).used, 0);
}

#[test]
fn threads_back_one_pool_chunk_once() {
    // pool_view makes missing chunks without the state lock; threads racing for the same chunk
    // must end up with one backing (the others' chunks freed unused) and see the same bytes.
    let h = harness(small_cfg());
    let w = window(1024 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    let mem = &h.mem;
    for round in 0..8u64 {
        let off = round * 4 * MIB;
        std::thread::scope(|s| {
            for t in 0..8usize {
                s.spawn(move || mem.pool_view(pool, off, 64 * KIB, w + (t * 64 + round as usize) * MIB as usize).unwrap());
            }
        });
        assert_eq!(h.mem.budget(Kind::GttCached).used, (round + 1) * 4 * MIB, "one backing per chunk");
        unsafe {
            wr(w + round as usize * MIB as usize + 8, 7 + round as u32);
            for t in 1..8usize {
                assert_eq!(rd(w + (t * 64 + round as usize) * MIB as usize + 8), 7 + round as u32);
            }
        }
    }
    h.mem.destroy_pool(pool).unwrap();
    assert_eq!(h.mem.budget(Kind::GttCached).used, 0);
}

#[test]
fn span_of_follows_view_changes() {
    let h = harness(small_cfg());
    let w = window(32 * MIB);
    let blk = h.mem.commit(Kind::GttCached, w, MIB).unwrap();
    let pool = |i: usize| w + (8 + i) * 64 * KIB as usize;
    let check = |what: &str| {
        for i in 0..6usize {
            for a in [pool(i), pool(i) + 4096, pool(i) + 64 * KIB as usize - 4096] {
                let tree = h.mem.memory_of(a).map(|r| r.2);
                assert_eq!(h.mem.span_of(a), tree, "{what}: span at {a:#x}");
                // locate_span reaches past the chunk's run over every committed byte that follows in title address.
                let l = h.mem.locate_span(a, u64::MAX).map(|l| l.remaining);
                assert!(l >= tree.map(|t| t.max(h.mem.locate(a).unwrap().remaining)), "{what}: locate_span at {a:#x}");
            }
        }
        assert_eq!(h.mem.span_of(w), h.mem.memory_of(w).map(|r| r.2));
    };
    // In rising order, then one in front: one run of five.
    for i in 1..5usize { h.mem.view(&blk, i as u64 * 64 * KIB, 64 * KIB, pool(i)).unwrap(); }
    h.mem.view(&blk, 0, 64 * KIB, pool(0)).unwrap();
    check("five in a row");
    assert_eq!(h.mem.span_of(pool(0)), Some(5 * 64 * KIB));
    assert_eq!(h.mem.span_of(pool(1) + 4096), Some(4 * 64 * KIB - 4096));
    // A hole in the middle cuts the run.
    h.mem.unview(pool(2) + 8192, 4096).unwrap();
    check("hole");
    assert_eq!(h.mem.span_of(pool(0)), Some(2 * 64 * KIB + 8192));
    // Re-pointed elsewhere: the bytes after it are another place.
    h.mem.view(&blk, 9 * 64 * KIB, 64 * KIB, pool(2)).unwrap();
    check("re-pointed");
    assert_eq!(h.mem.span_of(pool(0)), Some(2 * 64 * KIB));
    assert_eq!(h.mem.span_of(pool(2)), Some(64 * KIB));
    // Back in place: one run again.
    h.mem.view(&blk, 2 * 64 * KIB, 64 * KIB, pool(2)).unwrap();
    check("back");
    assert_eq!(h.mem.span_of(pool(0)), Some(5 * 64 * KIB));
    h.mem.decommit(&blk).unwrap();
    assert!(h.mem.span_of(pool(0)).is_none());
}


/// boat30-3 (C2): a GPU-only pool view is bound for the GPU (the GPU writes and reads it) with nothing mapped
/// for the CPU at its address; `read_backing` reads its bytes (vkback's wait values there); an unview leaves the
/// caller's reservation as it was; a CPU view of the same page elsewhere sees the GPU's writes.
#[test]
fn gpu_only_pool_view_has_no_cpu_mapping_and_reads_through_backing() {
    let h = harness(small_cfg());
    let w = window(256 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    let (cpu, gpu) = (w, w + 128 * MIB as usize);
    h.mem.pool_view(pool, 0, 64 * KIB, cpu).unwrap();
    h.mem.pool_view_gpu_only(pool, 0, 64 * KIB, gpu, None).unwrap();
    assert!(!readable(gpu), "a GPU-only view maps nothing for the CPU");
    // The GPU writes through the GPU-only address; the CPU view of the same page sees it.
    h.fill(gpu + 4096, 4096, 0x5157_0001);
    unsafe { assert_eq!(rd(cpu + 4096), 0x5157_0001) };
    // A wait value the GPU wrote there is read from the backing, not "unreadable".
    let mut v = [0u8; 8];
    h.mem.read_backing(gpu + 4096, &mut v).unwrap();
    assert_eq!(u32::from_le_bytes(v[..4].try_into().unwrap()), 0x5157_0001);
    assert!(h.mem.read_backing(gpu + 64 * KIB as usize, &mut v).is_err(), "past the view: not umem's");
    // protect leaves it alone; unview drops the GPU binding without touching the reservation.
    h.mem.protect(gpu, 64 * KIB, Prot::Read).unwrap();
    h.mem.unview(gpu, 64 * KIB).unwrap();
    assert!(!readable(gpu));
    assert!(h.mem.read_backing(gpu + 4096, &mut v).is_err());
    // A GPU-only view replaced by a CPU view at the same address works (and back again).
    h.mem.pool_view_gpu_only(pool, 0, 64 * KIB, gpu, None).unwrap();
    h.mem.pool_view(pool, 0, 64 * KIB, gpu).unwrap();
    unsafe { assert_eq!(rd(gpu + 4096), 0x5157_0001) };
    h.mem.unview(gpu, 64 * KIB).unwrap();
    h.mem.destroy_pool(pool).unwrap();
}

/// On RADV the chunks are plain memory mapped through the driver's DRM fd (chunk.rs); the export is
/// only the fallback (forced with UMEM_CHUNK_EXPORT=1). Elsewhere either is valid.
#[test]
fn radv_chunks_are_not_exported() {
    let h = harness(small_cfg());
    let mut drv = ash::vk::PhysicalDeviceDriverProperties::default();
    let mut p2 = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
    unsafe { h.mem.instance().get_physical_device_properties2(h.mem.physical_device(), &mut p2) };
    let forced = std::env::var("UMEM_CHUNK_EXPORT").is_ok_and(|v| v.trim() == "1");
    if drv.driver_id == ash::vk::DriverId::MESA_RADV {
        assert_eq!(h.mem.chunk_handle().is_empty(), !forced, "RADV: plain chunks unless UMEM_CHUNK_EXPORT=1");
    }
}

/// Pinning a chunk for an in-place image prevents `free()` from destroying/burying the chunk while
/// the pin is held; `unpin_chunk` triggers deferred destruction once the pin drops to 0.
#[test]
fn pinned_chunk_survives_free_until_unpinned() {
    let h = harness(small_cfg());
    // Dedicated chunk (> small_cfg().chunk_size / 2) so `decommit()` immediately attempts `destroy_chunk`.
    let len = 12 * MIB;
    let addr = window(len);
    let blk = h.mem.commit(Kind::Vram, addr, len).unwrap();
    let (_, off, run, _, kind, chunk_id, cpu_mapped) = h.mem.pin_memory(addr, len).expect("pin_memory");
    assert_eq!(kind, Kind::Vram);
    assert!(run >= len);
    assert!(cpu_mapped);
    let before_freed = h.mem.stats().chunks_freed;
    h.mem.decommit(&blk).unwrap();
    assert_eq!(h.mem.stats().chunks_freed, before_freed, "pinned chunk must not be destroyed on decommit()");
    h.mem.unpin_chunk(chunk_id, off, len);
    assert_eq!(h.mem.stats().chunks_freed, before_freed + 1, "deferred chunk must be destroyed once unpinned");
}

/// Decommitting a sub-range inside a non-empty pinned chunk must NOT hand that range back to a
/// subsequent `commit()` while the pin is active; once `unpin_chunk` releases the span, the range
/// returns to the chunk's free list and is reusable.
#[test]
fn pinned_span_blocks_freelist_reuse_until_unpinned() {
    let h = harness(small_cfg());
    // Suballocated pieces (<= small_cfg().chunk_size / 2 = 4 MiB) share one non-dedicated chunk.
    let len = 2 * MIB;
    let a1 = window(len);
    let a2 = window(len);
    let a3 = window(len);
    let a4 = window(len);
    let b1 = h.mem.commit(Kind::Vram, a1, len).unwrap();
    let _b2 = h.mem.commit(Kind::Vram, a2, len).unwrap();
    let (_, off1, run1, _, kind1, chunk1, cpu1) = h.mem.pin_memory(a1, len).expect("pin_memory b1");
    assert_eq!(kind1, Kind::Vram);
    assert!(run1 >= len);
    assert!(cpu1);
    let (_, _, _, _, _, chunk2, _) = h.mem.pin_memory(a2, len).expect("pin_memory b2");
    assert_eq!(chunk1, chunk2, "both 2 MiB pieces should live in the same 8 MiB chunk");
    h.mem.unpin_chunk(chunk2, h.mem.memory_of(a2).unwrap().1, len);

    // Decommit b1 while its span [off1, off1 + len) is still pinned.
    h.mem.decommit(&b1).unwrap();

    // A subsequent commit must NOT receive the pinned span [off1, off1 + len) inside chunk1.
    let b3 = h.mem.commit(Kind::Vram, a3, len).unwrap();
    let (_, off3, _, _) = h.mem.memory_of(a3).expect("memory_of b3");
    let (_, _, _, _, _, chunk3, _) = h.mem.pin_memory(a3, len).expect("pin_memory b3");
    h.mem.unpin_chunk(chunk3, off3, len);
    assert!(
        chunk3 != chunk1 || off3 >= off1 + len || off3 + len <= off1,
        "commit() reused pinned span ({chunk1}, {off1:#x}..{:#x}) while pin was active (got chunk {chunk3}, {off3:#x})",
        off1 + len
    );

    // Unpinning releases the deferred free back to chunk1's free list; a later commit can reuse it.
    h.mem.unpin_chunk(chunk1, off1, len);
    let b4 = h.mem.commit(Kind::Vram, a4, len).unwrap();
    let (_, off4, _, _) = h.mem.memory_of(a4).expect("memory_of b4");
    assert_eq!(off4, off1, "unpinned span should return to chunk's free list and be reusable");

    h.mem.decommit(&b3).unwrap();
    h.mem.decommit(&b4).unwrap();
    h.mem.decommit(&_b2).unwrap();
}

/// Multi-chunk opaque sparse image bind via `bind_sparse_image_spans`: clears a 1920x1080 color
/// image spanning two distinct VRAM chunks, synchronised solely through `umem`'s `Order::tl`
/// timeline semaphore (no CPU bind wait), verifies pixels from both chunks, and confirms deferred
/// chunk destruction while pinned.
#[test]
fn sparse_image_binds_across_multiple_chunks_and_defers_free() {
    use ash::vk;
    let mut cfg = small_cfg();
    cfg.chunk_size = 8 * MIB;
    let h = harness(cfg);
    let dev = h.mem.device();

    // Two dedicated 6 MiB VRAM chunks (> small_cfg().chunk_size / 2 = 4 MiB) placed contiguously.
    let base = window(12 * MIB);
    let b0 = h.mem.commit(Kind::Vram, base, 6 * MIB).unwrap();
    let b1 = h.mem.commit(Kind::Vram, base + (6 * MIB) as usize, 6 * MIB).unwrap();

    // Note: VUID-VkImageCreateInfo-flags-00969 forbids SPARSE_ALIASED without SPARSE_RESIDENCY;
    // opaque multi-chunk binding uses SPARSE_BINDING | ALIAS.
    let flags = vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::ALIAS;
    let ci = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D { width: 1920, height: 1080, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let img = unsafe { dev.create_image(&ci, None).unwrap() };
    let req = unsafe { dev.get_image_memory_requirements(img) };
    assert!(req.size > 6 * MIB && req.size <= 12 * MIB, "expected 1920x1080 RGBA8 to span both 6 MiB chunks, got {}", req.size);

    let (spans, cpu_mapped) = h.mem.bind_sparse_image_spans(img, base, req).expect("bind_sparse_image_spans");
    assert_eq!(spans.len(), 2, "expected 2 chunk spans");
    assert_ne!(spans[0].chunk_id, spans[1].chunk_id, "spans must come from distinct chunks");
    assert!(cpu_mapped);

    // Host-cached GTT readback buffer for top + bottom row (2 x 16 x 4 bytes).
    let rb_len = 64 * KIB;
    let rb_addr = window(rb_len);
    let rb = h.mem.commit(Kind::GttCached, rb_addr, rb_len).unwrap();
    let (rb_buf, rb_off, _) = h.mem.gpu_address_of(rb_addr).expect("gpu_address_of rb");
    unsafe { std::ptr::write_bytes(rb_addr as *mut u8, 0xAA, 512) };

    let cb = unsafe {
        let cbs = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(h.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)).unwrap();
        let cb = cbs[0];
        dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let to_dst = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .image(img)
            .subresource_range(range);
        dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
        let clear = vk::ClearColorValue { float32: [0.25, 0.5, 0.75, 1.0] };
        dev.cmd_clear_color_image(cb, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clear, &[range]);
        let to_src = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .image(img)
            .subresource_range(range);
        dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let copies = [
            vk::BufferImageCopy::default().buffer_offset(rb_off + 64).image_subresource(layers).image_offset(vk::Offset3D { x: 0, y: 0, z: 0 }).image_extent(vk::Extent3D { width: 16, height: 1, depth: 1 }),
            vk::BufferImageCopy::default().buffer_offset(rb_off + 256).image_subresource(layers).image_offset(vk::Offset3D { x: 0, y: 1079, z: 0 }).image_extent(vk::Extent3D { width: 16, height: 1, depth: 1 }),
        ];
        dev.cmd_copy_image_to_buffer(cb, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb_buf, &copies);
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[mb], &[], &[]);
        dev.end_command_buffer(cb).unwrap();
        cb
    };

    // Submit solely through umem::queue_submit (waits on Order::tl with zero CPU bind wait).
    let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap() };
    h.mem.queue_submit(h.queue, &[cb], None, fence).unwrap();
    unsafe {
        dev.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        dev.destroy_fence(fence, None);
        dev.free_command_buffers(h.pool, &[cb]);
    }
    // Verify top row (chunk 0) and bottom row (chunk 1) match [64, 128, 191, 255].
    let check_px = |off: usize, label: &str| {
        let px = unsafe { std::slice::from_raw_parts((rb_addr + off) as *const u8, 4) };
        for (c, &want) in [64u8, 128, 191, 255].iter().enumerate() {
            assert!(px[c].abs_diff(want) <= 1, "{label} channel {c}: got {}, want {want}", px[c]);
        }
    };
    check_px(64, "top row (chunk 0)");
    check_px(256, "bottom row (chunk 1)");

    // Decommitting chunk 0 while pinned must defer its destruction.
    let before_freed = h.mem.stats().chunks_freed;
    h.mem.decommit(&b0).unwrap();
    assert_eq!(h.mem.stats().chunks_freed, before_freed, "pinned chunk 0 must not be freed on decommit");

    h.mem.wait_sparse_image(img);
    unsafe { dev.destroy_image(img, None) };
    h.mem.unpin_spans(&spans);
    assert_eq!(h.mem.stats().chunks_freed, before_freed + 1, "deferred chunk 0 must be freed once unpinned");

    h.mem.decommit(&b1).unwrap();
    h.mem.decommit(&rb).unwrap();
}

/// A VA range with an unmapped hole or mixed VRAM+GTT must return `None` from
/// `bind_sparse_image_spans` without leaking any chunk pins.
#[test]
fn sparse_image_rejects_gap_and_gtt_without_leaking_pins() {
    use ash::vk;
    let mut cfg = small_cfg();
    cfg.chunk_size = 8 * MIB;
    let h = harness(cfg);
    let dev = h.mem.device();
    let ci = vk::ImageCreateInfo::default()
        .flags(vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::ALIAS)
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D { width: 1920, height: 1080, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let img = unsafe { dev.create_image(&ci, None).unwrap() };
    let req = unsafe { dev.get_image_memory_requirements(img) };

    // 1) Hole: only first 6 MiB committed; tail is unmapped.
    let base1 = window(12 * MIB);
    let v0 = h.mem.commit(Kind::Vram, base1, 6 * MIB).unwrap();
    assert!(h.mem.bind_sparse_image_spans(img, base1, req).is_none());
    let freed_before = h.mem.stats().chunks_freed;
    h.mem.decommit(&v0).unwrap();
    assert_eq!(h.mem.stats().chunks_freed, freed_before + 1, "hole rejection must not leak a pin on chunk 0");

    // 2) Mixed VRAM + GTT: second 6 MiB is GttCached.
    let base2 = window(12 * MIB);
    let v1 = h.mem.commit(Kind::Vram, base2, 6 * MIB).unwrap();
    let g1 = h.mem.commit(Kind::GttCached, base2 + (6 * MIB) as usize, 6 * MIB).unwrap();
    assert!(h.mem.bind_sparse_image_spans(img, base2, req).is_none());
    let freed_before = h.mem.stats().chunks_freed;
    h.mem.decommit(&v1).unwrap();
    assert_eq!(h.mem.stats().chunks_freed, freed_before + 1, "VRAM+GTT rejection must not leak a pin on VRAM chunk");
    h.mem.decommit(&g1).unwrap();

    unsafe { dev.destroy_image(img, None) };
}

/// Calling `wait_sparse_image` before any flush removes an unsubmitted bind from
/// `pending_image_binds` so destroying the image never leaves a dangling handle for `vkQueueBindSparse`.
#[test]
fn wait_sparse_image_cancels_unsubmitted_bind() {
    use ash::vk;
    let mut cfg = small_cfg();
    cfg.chunk_size = 8 * MIB;
    let h = harness(cfg);
    let dev = h.mem.device();
    let base = window(12 * MIB);
    let b0 = h.mem.commit(Kind::Vram, base, 6 * MIB).unwrap();
    let b1 = h.mem.commit(Kind::Vram, base + (6 * MIB) as usize, 6 * MIB).unwrap();
    let ci = vk::ImageCreateInfo::default()
        .flags(vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::ALIAS)
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D { width: 1920, height: 1080, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let img = unsafe { dev.create_image(&ci, None).unwrap() };
    let req = unsafe { dev.get_image_memory_requirements(img) };

    let (spans, _) = h.mem.bind_sparse_image_spans(img, base, req).expect("bind_sparse_image_spans");
    // Immediately cancel + destroy before any bind_wait / submit.
    h.mem.wait_sparse_image(img);
    unsafe { dev.destroy_image(img, None) };
    h.mem.unpin_spans(&spans);
    assert!(h.mem.wait_binds(5_000_000_000), "subsequent flush must succeed cleanly");

    h.mem.decommit(&b0).unwrap();
    h.mem.decommit(&b1).unwrap();
}
