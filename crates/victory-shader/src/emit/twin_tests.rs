//! The raw-twin index clamp (`Lower::raw_twin`), cross-platform: only the lowering is checked
//! (the same program's D3D12 run lives in `size_tests`, which needs Windows).

use super::lower;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// The table at s[2:3] and the UAV store, as in `size_tests`: the program picks a buffer from the
/// view heap at `at` and reads it as raw bytes, storing two dwords.
pub(super) fn picked_raw_program(at: u32) -> Vec<u32> {
    [
        &[
            0xBE82_0300u32, // s_mov_b32 s2, s0
            0xBE83_0380,    // s_mov_b32 s3, 0
            0xF408_0501,    // s_load_dwordx4 s[20:23], s[2:3], 64
            0xFA00_0040,
        ][..],
        &[
            0xBE86_0301u32, // s_mov_b32 s6, s1
            0xBE87_0380,    // s_mov_b32 s7, 0
            0xBE8C_03FF,    // s_mov_b32 s12, at
            at,
            0xF408_0203, // s_load_dwordx4 s[8:11], s[6:7], s12
            0x1800_0000,
            0xE030_0004, // buffer_load_dword v5, off, s[8:11], 0 offset:4
            0x8002_0500,
            0x7E0A_0505, // v_readfirstlane_b32 s5, v5
            0xBE84_0380, // s_mov_b32 s4, 0
        ][..],
        &[
            0x7E08_0204u32, // v_mov_b32 v4, s4
            0x7E0A_0205,    // v_mov_b32 v5, s5
            0xE070_0000,    // buffer_store_dword v4, off, s[20:23], 0
            0x8005_0400,
            0xE070_0004, // buffer_store_dword v5, off, s[20:23], 0 offset:4
            0x8005_0500,
            0xBF81_0000, // s_endpgm
        ][..],
    ]
    .concat()
}

/// Lowers [`picked_raw_program`] with `raw_views` and `heap_limit` for this thread's settings.
fn lower_picked_raw(first: u32, heap_limit: u32, at: u32) -> lower::Lowered {
    let param = |root, user_data| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: 0,
    };
    let range = |kind, table_offset_dwords, dwords, stride| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let code = picked_raw_program(at);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![param(RootType::Table, 0), param(RootType::ResourceHeap, 1)],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0),
            range(ResourceType::Uav, 16, 4, 0),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("io");
    super::shader::RAW_VIEWS_HERE.set(Some(first));
    super::shader::VIEW_LIMIT_HERE.set(Some(heap_limit));
    let r = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    super::shader::RAW_VIEWS_HERE.set(None);
    super::shader::VIEW_LIMIT_HERE.set(None);
    r.expect("translates")
}

/// A garbage title index picked as a raw buffer clamps to the view heap's null slot before the
/// twin base is ORed in: the largest twin index is `raw_views + VKBACK_HEAP_SLOTS` (the twin null
/// slot binding 4/5 keep past the title's), not `2^22 - 1` past the binding.
#[test]
fn a_garbage_raw_index_clamps_to_the_twin_null_slot() {
    let (first, limit) = (super::VKBACK_RAW_VIEWS, super::VKBACK_HEAP_SLOTS);
    let lowered = lower_picked_raw(first, limit, 0x7FFF_FFFF);
    assert_eq!(lowered.twin_limit, Some(limit), "the twin clamp is the view heap's null slot");
    assert_eq!(first | limit, first + limit, "the twin index is raw_views + the null slot");
    assert_eq!(first | limit, 3_604_480);
    assert_ne!(first | limit, 2 * first - 1, "not the last slot below the twins");
}

/// A host with no view heap limit keeps the old bound: the last slot below the twins.
#[test]
fn without_a_heap_limit_the_twin_clamp_is_the_last_slot_below_the_twins() {
    let first = 8;
    let lowered = lower_picked_raw(first, 0, 32 * 1000);
    assert_eq!(lowered.twin_limit, Some(first - 1));
}