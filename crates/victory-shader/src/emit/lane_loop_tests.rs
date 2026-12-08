//! A loop that lanes outside EXEC run, in a branch the wave takes together
//! ([`super::lower::lane_loops`]): the distant-shadow walkers' LDS stack pop (a1b20bc4 0x16c0,
//! 0x2750, ...), where `v_readfirstlane_b32` behind a `vccz` loop took a stale stack pointer.

use std::collections::HashSet;

use super::lower::{self, Parts, lower};
use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

/// A 32-lane console wave. The lanes above s0 (lane 0 never) run
/// `v8 = s1; do { v8 -= 1 } while (no lane's v8 <= 0); s6 = readfirstlane(v8)`
/// (the pop loop's shape: `v_cmp`, `s_cbranch_vccz`, the exit taken on a lane's own bit); v8 of the lanes outside EXEC holds
/// `t + 100` from before. The console reads the first lane of EXEC: 0. The region holds a
/// `v_writelane_b32`, so `lower::scalar_splits` has its skip taken wave-wide, and the lanes
/// outside EXEC then run the loop too.
fn pop_loop() -> NativeProgram {
    native(&pop_loop_words(true))
}

/// The words of [`pop_loop`]; `read` is whether the loop's exit leads to vector code (the first-lane read and
/// a `v_mov`), else to scalar code only.
fn pop_loop_words(read: bool) -> Vec<u32> {
    let mut words = vec![
        0x4A10_00FFu32, // v_add_nc_u32 v8, 100, v0
        100,
        0x7D82_0000, // v_cmp_lt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0007, // s_cbranch_execz over the region
        0xD761_0007, // v_writelane_b32 v7, s1, 31
        (128 + 31) << 9 | 1,
        0x7E10_0201, // v_mov_b32 v8, s1
        0x4A10_10C1, // L: v_add_nc_u32 v8, -1, v8
        0x7D08_1081, //    v_cmp_gt_i32 vcc_lo, 1, v8
        0xBF86_FFFD, //    s_cbranch_vccz L
        0x7E0C_0508, // v_readfirstlane_b32 s6, v8
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0x7E0A_0206, // v_mov_b32 v5, s6
        0xBF81_0000, // s_endpgm
    ];
    if !read {
        // the exit goes to scalar code: s_mov_b32 s6, 0 / s_mov_b32 exec_lo, s13 / s_nop
        words[11] = 0xBE86_0380;
        words[13] = 0xBF80_0000;
    }
    words
}

fn native(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Whether the first-lane read behind the loop keeps an EXEC guard.
fn first_lane_guard(p: &ir::Program, st: &structure::Structured) -> bool {
    let (b, i) = p
        .blocks
        .iter()
        .enumerate()
        .find_map(|(b, blk)| blk.insts.iter().position(|i| i.name() == "v_readfirstlane_b32").map(|i| (b, i)))
        .expect("the first-lane read");
    st.guards[b][i].is_some()
}

#[test]
fn a_loop_lanes_outside_exec_run_is_taken_wave_wide_with_the_skip_around_it() {
    let native = pop_loop();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let skip = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    // per lane the lanes outside EXEC skip the region: nothing to take
    assert_eq!(lower::scalar_splits(&p, &st), Some(vec![skip]));
    assert!(lower::lane_loops(&p, &st).is_empty());
    // wave-wide, every lane runs the loop; its closing branch decided by each lane's own bit sends
    // the lanes outside EXEC round to the loop limit, and the read behind it counts only the lanes
    // that left: lane 0's stale value
    let wide = HashSet::from([skip]);
    let st = structure::structure_wide(&p, &wide).expect("structure_wide");
    let loops = lower::lane_loops(&p, &st);
    assert_eq!(loops.len(), 1, "the loop's closing branch: {loops:?}");
    // the whole wave leaves together, and the read is of the first lane in EXEC
    let wide: HashSet<usize> = wide.union(&loops).copied().collect();
    let st = structure::structure_wide(&p, &wide).expect("structure_wide");
    assert!(lower::lane_loops(&p, &st).is_empty(), "nothing left per lane");
    assert!(first_lane_guard(&p, &st), "the read is of the first lane in EXEC");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    for host_wave in [32u32, 64] {
        let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
        let out = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        });
        lower::TEST_HOST_WAVE.set(was);
        out.unwrap_or_else(|e| panic!("host waves of {host_wave}: {e}"));
    }
}

fn parts(native: &NativeProgram) -> (ir::Program, structure::Structured) {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    (p, st)
}

/// The whole of [`super::emit`] on the pop's shape: the loop's branches are wave-wide (a vote of the wave:
/// `lower::wave_wide`), the first-lane read keeps its EXEC guard, and nothing is reported as kept per lane;
/// the form without the loops translates to something else.
#[test]
fn emit_takes_the_loop_with_the_skip_and_reports_nothing_kept() {
    let native = pop_loop();
    let (p, st) = parts(&native);
    let skip = lower::scalar_splits(&p, &st).expect("splits")[0];
    let loops = lower::lane_loops(&p, &structure::structure_wide(&p, &HashSet::from([skip])).unwrap());
    let wide: HashSet<usize> = HashSet::from([skip]).union(&loops).copied().collect();
    let st_wide = structure::structure_wide(&p, &wide).unwrap();
    assert!(loops.iter().all(|b| st_wide.wide.contains(b) && st_wide.wave_any[*b].is_some()), "wave votes");
    assert!(first_lane_guard(&p, &st_wide));
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).expect("container");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let out = super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
    assert_eq!(out.kept_per_lane, None);
    let plain = super::widen(&c, &native, &p, &[skip], false, false, None).expect("plain form").0;
    let wider = super::widen(&c, &native, &p, &[skip], false, true, None).expect("wider form").0;
    assert_eq!(out.dxil, wider.dxil, "emit gives the wider form");
    assert_ne!(out.dxil, plain.dxil, "the loops make a difference");
}

/// A loop whose exit leads to scalar code only, and one no lane outside EXEC runs, stay per lane: what
/// the narrowing of `lane_loops` rests on (taking every EXEC-guarded loop wave-wide changed 920 of the
/// store's 2,734 compute programs).
#[test]
fn loops_without_a_stale_read_behind_them_or_without_lanes_outside_exec_stay_per_lane() {
    // exit to scalar code only
    let native = native(&pop_loop_words(false));
    let (p, _) = parts(&native);
    let skip = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    let st_wide = structure::structure_wide(&p, &HashSet::from([skip])).unwrap();
    assert!(!lower::lane_branches(&st_wide).is_empty(), "a loop branch per lane");
    assert!(lower::lane_loops(&p, &st_wide).is_empty(), "no vector code behind the loop");
    // no lane outside EXEC: all 32 lanes loop (no skip, no saveexec)
    let native = native_all_lanes();
    let (p, st) = parts(&native);
    assert!(!lower::lane_branches(&st).is_empty(), "a loop branch per lane");
    assert!(lower::lane_loops(&p, &st).is_empty(), "no EXEC-guarded body");
}

fn native_all_lanes() -> NativeProgram {
    native(&[
        0x7E10_0201, // v_mov_b32 v8, s1
        0x4A10_10C1, // L: v_add_nc_u32 v8, -1, v8
        0x7D08_1081, //    v_cmp_gt_i32 vcc_lo, 1, v8
        0xBF86_FFFD, //    s_cbranch_vccz L
        0x7E0C_0508, // v_readfirstlane_b32 s6, v8
        0x7E0A_0206, // v_mov_b32 v5, s6
        0xBF81_0000, // s_endpgm
    ])
}

fn cbv_mask_join_program(read_cbv_directly: bool) -> NativeProgram {
    // Table root param at s0, constant s1.
    // If s1 == 0: arm A loads a CBV descriptor into s[4:7] and reads dword 0 via s_buffer_load_dword.
    // Else: arm B sets s6 to a lane mask via s_and_saveexec_b32.
    // Join: s6 is a mask phi joining [stale CBV descriptor word 2, live lane mask];
    // use s6 as a mask in s_andn2_b32 vcc_lo, exec_lo, s6 (or if read_cbv_directly, read s6 directly on arm A).
    let words: Vec<u32> = if !read_cbv_directly {
        vec![
            0xBE85_0380, // 0x00: s_mov_b32 s5, 0 (hi of table addr s[0:1] -> use s[2:3])
            0xBE82_0300, // 0x04: s_mov_b32 s2, s0
            0xBE83_0380, // 0x08: s_mov_b32 s3, 0
            0xBF06_8001, // 0x0c: s_cmp_eq_u32 s1, 0
            0xBF85_0006, // 0x10: s_cbranch_scc1 +6 -> 0x2c (arm A)
            // Arm B (0x14..0x2c): set s6 to a lane mask, jump to join (0x44)
            0x7D94_0080, // 0x14: v_cmp_ne_u32 vcc_lo, 0, v0
            0xBE86_3C6A, // 0x18: s_and_saveexec_b32 s6, vcc_lo
            0xBEFE_0306, // 0x1c: s_mov_b32 exec_lo, s6
            0xBF82_0005, // 0x20: s_branch +5 -> 0x38 (join)
            0xBF80_0000, // 0x24: s_nop 0
            0xBF80_0000, // 0x28: s_nop 0
            // Arm A (0x2c..0x38): load CBV descriptor into s[4:7], read CBV via s_buffer_load_dword
            0xF408_0101,
            0xFA00_0000, // 0x2c: s_load_dwordx4 s[4:7], s[2:3], 0x0
            0xF420_0202,
            0xFA00_0000, // 0x34: s_buffer_load_dword s8, s[4:7], 0x0 -> wait: 0x34+8=0x3c!
            // Join (0x3c): s6 joins [arm B lane mask, arm A stale CBV word 2]
            0x896A_067E, // 0x3c: s_andn2_b32 vcc_lo, exec_lo, s6
            0xBF87_0001, // 0x40: s_cbranch_vccnz +1 -> 0x48
            0xBF80_0000, // 0x44: s_nop 0
            0xBF81_0000, // 0x48: s_endpgm
        ]
    } else {
        vec![
            0xBE82_0300, // s_mov_b32 s2, s0
            0xBE83_0380, // s_mov_b32 s3, 0
            0xF408_0101,
            0xFA00_0000, // s_load_dwordx4 s[4:7], s[2:3], 0x0
            0xF420_0202,
            0xFA00_0000, // s_buffer_load_dword s8, s[4:7], 0x0
            0x7E02_0206, // v_mov_b32 v1, s6 (directly reads CBV descriptor word as data)
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1 (observable side effect)
            0xBF81_0000, // s_endpgm
        ]
    };
    let mut prog = native(&words);
    if let StageIo::Cs(ref mut cs) = prog.io {
        cs.rsrc2 |= 1 << 15;
    }
    prog.layout = vec![
        crate::RootParam {
            root: crate::RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        },
        crate::RootParam {
            root: crate::RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 1,
            slot: 0,
        },
    ];
    prog
}

#[test]
fn mask_join_ignores_stale_cbv_descriptor_arm() {
    let mut prog = cbv_mask_join_program(false);
    // Fix s_branch +5 (0x20 -> 0x3c is +6 dwords)
    let mut w: Vec<u32> = prog.code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    w[8] = 0xBF82_0006; // 0x20 + 4 + 6*4 = 0x3c
    prog.code = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let (p, st) = parts(&prog);
    let res = resource::track(&p, &prog.layout, HwStage::Cs, Some(&st)).expect("resource");
    let io = io::raise(&p, &prog).expect("io");
    let out = lower(&Parts {
        native: &prog,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    });
    assert!(out.is_ok(), "mask join with stale CBV descriptor arm must lower cleanly: {:?}", out.err());
}

#[test]
fn cbv_descriptor_read_directly_as_data_still_rejected() {
    let prog = cbv_mask_join_program(true);
    let (p, st) = parts(&prog);
    let res = resource::track(&p, &prog.layout, HwStage::Cs, Some(&st)).expect("resource");
    let io = io::raise(&p, &prog).expect("io");
    let err = lower(&Parts {
        native: &prog,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .err()
    .expect("direct read of CBV descriptor word as data must still fail");
    assert!(
        matches!(err, crate::ShaderError::Unsupported { what: "a constant buffer's descriptor read as data", .. }),
        "unexpected error: {err:?}"
    );
}
