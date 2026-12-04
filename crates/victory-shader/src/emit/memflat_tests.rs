//! Loads of title memory by address that share one view over the title window
//! (`lower/memory_flat.rs`): synthetic compute programs whose address comes from root constants
//! (title memory as the address stands, `resource::MEMORY`). (No title window here: these check the
//! lowering, not the bytes; the bytes' equality is argued at `memory_loads`.)

use super::lower;
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{gfx10, io, ir, resource, structure};

/// `global_load_dword*` (`n` dwords) `v[dst..]`, `v[addr:addr+1]`, off, `offset`.
fn load(n: u8, dst: u8, addr: u8, offset: i16) -> [u32; 2] {
    let op = match n {
        1 => 12,
        2 => 13,
        3 => 15,
        _ => 14,
    };
    [0xDC00_8000 | op << 18 | (offset as u32 & 0xFFF), u32::from(dst) << 24 | 0x7D << 16 | u32::from(addr)]
}

/// `global_store_dword v[addr:addr+1], v<data>, off`.
fn store(addr: u8, data: u8) -> [u32; 2] {
    [0xDC70_8000, 0x7D << 16 | u32::from(data) << 8 | u32::from(addr)]
}

/// The program: the address in v[1:2] from root constants s0, s1; `body`; v[3:6] stored to the
/// table's UAV at 16 bytes a thread.
fn program(body: &[u32]) -> Vec<u32> {
    let mut w = vec![
        0x7E02_0200, // v_mov_b32 v1, s0
        0x7E04_0201, // v_mov_b32 v2, s1
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
    ];
    w.extend_from_slice(body);
    w.extend([
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0
        0xE078_1000,
        0x8003_0315, // buffer_store_dwordx4 v[3:6], v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    w
}

fn native(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Lowers `body` in [`program`].
fn lowered(body: &[u32]) -> lower::Lowered {
    let native = native(&program(body));
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let l = lower::lower(&lower::Parts {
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
    l.expect("lower")
}

/// A node's fields: `global_load_dword v3, v[1:2], off offset:16`, `... v4 ... offset:20`,
/// `global_load_dwordx2 v[5:6] ... offset:24`, as f22a76fc reads them.
fn node() -> Vec<u32> {
    [load(1, 3, 1, 16), load(1, 4, 1, 20), load(2, 5, 1, 24)].concat()
}

#[test]
fn encodings_are_what_they_say() {
    let mut words = node();
    words.extend(store(1, 3));
    words.push(0xBF81_0000); // s_endpgm
    let text: Vec<String> = gfx10::decode(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())
        .unwrap()
        .iter()
        .map(|i| i.text(false))
        .collect();
    assert!(text[0].starts_with("global_load_dword v3, v[1:2], off"), "{text:?}");
    assert!(text[1].starts_with("global_load_dword v4, v[1:2], off"), "{text:?}");
    assert!(text[2].starts_with("global_load_dwordx2 v[5:6], v[1:2], off"), "{text:?}");
    assert!(text[3].starts_with("global_store_dword v[1:2], v3, off"), "{text:?}");
}

#[test]
fn a_run_shares_its_first_loads_view() {
    let on = lowered(&node());
    // One view for the run; contiguous 16, 20, 24..32 coalesce into a single dwordx4 load.
    assert_eq!(on.memory_shared, 2);
    assert_eq!(on.memory_lookups, 1);
    assert_eq!(on.raw_buffer_loads, 1);
    // Every view through the read-only binding: the program does not store by address.
    assert_eq!(on.memory_read_handles, 1);
}

#[test]
fn contiguous_scalar_loads_coalesce_into_dwordx4_and_dwordx3() {
    // 7 contiguous scalar loads (+76..+100) coalesce into 2 fast-path loads (dwordx4 + dwordx3)
    // plus 1 cross-slice fixup load for the second chunk (3 rawBufferLoads total vs 13 uncoalesced).
    let body = [
        load(1, 3, 1, 76),
        load(1, 4, 1, 80),
        load(1, 5, 1, 84),
        load(1, 6, 1, 88),
        load(1, 7, 1, 92),
        load(1, 8, 1, 96),
        load(1, 9, 1, 100),
    ]
    .concat();
    let on = lowered(&body);
    assert_eq!(on.memory_shared, 6);
    assert_eq!(on.raw_buffer_loads, 3);
    // 1 lookup for the first chunk (+76, 4) + 1 cross-slice fixup lookup for the second (+92, 3).
    assert_eq!(on.memory_lookups, 2);
}

#[test]
fn non_contiguous_loads_do_not_overread_gaps() {
    // Gap at +20..+64 must stay split into 2 fast-path loads + 1 fixup load (never merged across the hole).
    let body = [load(1, 3, 1, 16), load(2, 4, 1, 64)].concat();
    let on = lowered(&body);
    assert_eq!(on.memory_shared, 1);
    assert_eq!(on.raw_buffer_loads, 3);
    assert_eq!(on.memory_lookups, 2);
}

#[test]
fn guarded_flat_load_moves_memory_lookup_out_of_entry_block() {
    // Single guarded global_load_dword under v_cmpx_ne_u32 exec_lo, 0, v0.
    let mut body = vec![
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7DAA_0080, // v_cmpx_ne_u32 exec_lo, 0, v0
    ];
    body.extend(load(1, 3, 1, 16));
    body.push(0xBEFE_0314); // s_mov_b32 exec_lo, s20
    let single = lowered(&body);
    assert_eq!(single.memory_lookups, 1);
    // Only the UAV table handle (s[12:15]) is created in entry block 0; flat memory lookup is guarded.
    assert_eq!(single.entry_heap_handles, 1);

    // Guarded coalesced run under the same EXEC mask.
    let mut run_body = vec![
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7DAA_0080, // v_cmpx_ne_u32 exec_lo, 0, v0
    ];
    run_body.extend(node());
    run_body.push(0xBEFE_0314); // s_mov_b32 exec_lo, s20
    let run = lowered(&run_body);
    assert_eq!(run.memory_shared, 2);
    assert_eq!(run.memory_lookups, 1);
    assert_eq!(run.raw_buffer_loads, 1);
    assert_eq!(run.entry_heap_handles, 1);
}

#[test]
fn a_load_that_writes_the_address_ends_the_run() {
    // The second load writes v1: the third reads another address.
    let body = [load(1, 3, 1, 16), load(1, 1, 1, 20), load(2, 5, 1, 24)].concat();
    let on = lowered(&body);
    assert_eq!(on.memory_shared, 1);
    // Another instruction between two loads ends the run too.
    let mut body = load(1, 3, 1, 16).to_vec();
    body.push(0x7E08_0280); // v_mov_b32 v4, 0
    body.extend(load(2, 5, 1, 24));
    assert_eq!(lowered(&body).memory_shared, 0);
}

#[test]
fn a_program_that_stores_by_address_reads_through_the_writable_views() {
    let mut body = node();
    body.extend(store(1, 3));
    let on = lowered(&body);
    assert_eq!(on.memory_shared, 2);
    assert_eq!(on.memory_read_handles, 0);
}

#[test]
fn a_wide_scalar_load_shares_one_view() {
    // s_load_dwordx8 s[16:23], s[0:1], 0x0 (title memory at the root constants' address)
    let body = [
        0xF40C_0400,
        0xFA00_0000,
        0x7E06_0210, // v_mov_b32 v3, s16
        0x7E08_0214, // v_mov_b32 v4, s20
        0x7E0A_0217, // v_mov_b32 v5, s23
        0x7E0C_0211, // v_mov_b32 v6, s17
    ];
    let on = lowered(&body);
    assert_eq!((on.memory_lookups, on.memory_shared), (2, 1));
}
