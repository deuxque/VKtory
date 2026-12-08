//! `v_perm_b32` and `v_movrels_b32` for the DXIL emitter.
//!
//! For `v_perm_b32`, each result byte is a byte of `{src0, src1}` (`src1` the low dword) picked by
//! the matching selector byte of `src2`; 8-11 repeat the sign of bytes 1 and 3 of `src1`, then of
//! `src0`; 12 is `0x00`, higher `0xFF`.
//!
//! For `v_movrels_b32`, `regs[m0]` (or `0` when `M0` names no register in `regs`) lowers as a
//! `log2(regs.len())`-deep binary select tree instead of a linear chain of compares and selects.

use super::{Attr, Bin, Lower, V, pred};

/// What one result byte of `v_perm_b32` is, for a constant selector byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Byte {
    /// Byte `j` of `src0` (`true`) or `src1` (`false`).
    Data(bool, u32),
    /// Sign of bit 15 (`false`) or bit 31 (`true`) of `src0` (`true`) or `src1` (`false`).
    Sign(bool, bool),
    Zero,
    Ones,
}

fn byte(pick: u32) -> Byte {
    match pick {
        0..=3 => Byte::Data(false, pick),
        4..=7 => Byte::Data(true, pick - 4),
        8..=11 => Byte::Sign(pick >= 10, pick % 2 == 1),
        12 => Byte::Zero,
        _ => Byte::Ones,
    }
}

impl Lower<'_> {
    /// `v_perm_b32` with selector `sel` known at translation time: result bytes coming from the
    /// same source moved by the same distance become one shift and one mask (omitted when the shift
    /// already clears every other bit), sign bytes of one source become one arithmetic shift and
    /// a mask (omitted for `0xFFFF_FFFF`), and `0xFF` bytes fold into one constant.
    pub(super) fn perm_constant(&mut self, a: V, b: V, sel: u32) -> V {
        let c = self.cur;
        // (source, left shift in bits, negative right) -> result bit mask
        let mut moves: Vec<(bool, i32, u32)> = Vec::new();
        let mut signs: Vec<(bool, bool, u32)> = Vec::new();
        let mut ones = 0u32;
        for i in 0..4u32 {
            let at = 0xFFu32 << (8 * i);
            match byte(sel >> (8 * i) & 0xFF) {
                Byte::Data(src, j) => {
                    let shift = 8 * (i as i32 - j as i32);
                    match moves.iter_mut().find(|m| m.0 == src && m.1 == shift) {
                        Some(m) => m.2 |= at,
                        None => moves.push((src, shift, at)),
                    }
                }
                Byte::Sign(src, high) => match signs.iter_mut().find(|s| s.0 == src && s.1 == high)
                {
                    Some(s) => s.2 |= at,
                    None => signs.push((src, high, at)),
                },
                Byte::Zero => {}
                Byte::Ones => ones |= at,
            }
        }
        let mut parts = Vec::new();
        for (src, shift, mask) in moves {
            let x = if src { a } else { b };
            let (x, live) = match shift {
                0 => (x, u32::MAX),
                s if s > 0 => {
                    let k = self.s.m.i32(s as u32);
                    (self.s.m.bin(c, Bin::Shl, x, k), u32::MAX << s)
                }
                s => {
                    let k = self.s.m.i32((-s) as u32);
                    (self.s.m.bin(c, Bin::LShr, x, k), u32::MAX >> -s)
                }
            };
            parts.push(if live & !mask == 0 {
                x
            } else {
                let m = self.s.m.i32(mask);
                self.s.m.bin(c, Bin::And, x, m)
            });
        }
        for (src, high, mask) in signs {
            let mut x = if src { a } else { b };
            if !high {
                let k16 = self.s.m.i32(16);
                x = self.s.m.bin(c, Bin::Shl, x, k16);
            }
            let k31 = self.s.m.i32(31);
            let x = self.s.m.bin(c, Bin::AShr, x, k31);
            parts.push(if mask == u32::MAX {
                x
            } else {
                let m = self.s.m.i32(mask);
                self.s.m.bin(c, Bin::And, x, m)
            });
        }
        if ones != 0 || parts.is_empty() {
            parts.push(self.s.m.i32(ones));
        }
        let mut r = parts[0];
        for &p in &parts[1..] {
            r = self.s.m.bin(c, Bin::Or, r, p);
        }
        r
    }

    /// `v_perm_b32` with a selector known only at run time. Selector bytes 0-15 index the 16 bytes
    /// of four dwords: `src1`, `src0`, the sign bytes (8-11) and `0xFFFF_FF00` (12 is `0x00`,
    /// 13-15 `0xFF`); a byte above 15 counts as 15. Per result byte: the selector byte, an
    /// unsigned minimum (`UMin`), a choice of dword among the four, a shift and a mask.
    pub(super) fn perm_dynamic(&mut self, a: V, b: V, sv: V) -> V {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        // The sign bytes: bit 15 then 31 of src1, then of src0.
        let mut sx = None;
        for (i, (src, high)) in [(b, false), (b, true), (a, false), (a, true)]
            .into_iter()
            .enumerate()
        {
            let mut x = src;
            if !high {
                let k16 = k(self, 16);
                x = self.s.m.bin(c, Bin::Shl, x, k16);
            }
            let k31 = k(self, 31);
            let x = self.s.m.bin(c, Bin::AShr, x, k31);
            let m = k(self, 0xFF << (8 * i));
            let x = self.s.m.bin(c, Bin::And, x, m);
            sx = Some(match sx {
                None => x,
                Some(s) => self.s.m.bin(c, Bin::Or, s, x),
            });
        }
        let sx = sx.expect("four sign bytes");
        let fixed = k(self, 0xFFFF_FF00);
        let (ff, fifteen, seven, four, three, zero) = (
            k(self, 0xFF),
            k(self, 15),
            k(self, 7),
            k(self, 4),
            k(self, 3),
            k(self, 0),
        );
        let mut r = None;
        for i in 0..4u32 {
            let mut s = sv;
            if i > 0 {
                let at = k(self, 8 * i);
                s = self.s.m.bin(c, Bin::LShr, s, at);
            }
            if i < 3 {
                s = self.s.m.bin(c, Bin::And, s, ff);
            }
            let i32t = self.s.t.i32;
            let s = self
                .s
                .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[s, fifteen]);
            let high = self.s.m.cmp(c, pred::IUGT, s, seven);
            let odd = self.s.m.bin(c, Bin::And, s, four);
            let odd = self.s.m.cmp(c, pred::NE, odd, zero);
            let low_word = self.s.m.select(c, odd, a, b);
            let high_word = self.s.m.select(c, odd, fixed, sx);
            let word = self.s.m.select(c, high, high_word, low_word);
            let n = self.s.m.bin(c, Bin::And, s, three);
            let n = self.s.m.bin(c, Bin::Shl, n, three);
            let x = self.s.m.bin(c, Bin::LShr, word, n);
            let mut x = self.s.m.bin(c, Bin::And, x, ff);
            if i > 0 {
                let at = k(self, 8 * i);
                x = self.s.m.bin(c, Bin::Shl, x, at);
            }
            r = Some(match r {
                None => x,
                Some(r) => self.s.m.bin(c, Bin::Or, r, x),
            });
        }
        r.expect("four bytes")
    }

    /// `regs[m0]`, or 0 when `M0` names no register of `regs` (`v_movrels_b32`): a tree of selects
    /// on `M0`'s bits, `log2(regs.len())` deep, rather than a linear compare-and-select chain.
    pub(super) fn indexed_read(&mut self, c: usize, m0: V, regs: Vec<V>) -> V {
        let zero = self.s.m.i32(0);
        if regs.is_empty() {
            return zero;
        }
        let levels = regs.len().next_power_of_two().trailing_zeros();
        let (mut level, one) = (regs, self.s.m.i32(1));
        for bit in 0..levels {
            let at = self.s.m.i32(bit);
            let shifted = self.s.m.bin(c, Bin::LShr, m0, at);
            let low = self.s.m.bin(c, Bin::And, shifted, one);
            let set = self.s.m.cmp(c, pred::NE, low, zero);
            level = level
                .chunks(2)
                .map(|pair| {
                    let hi = pair.get(1).copied().unwrap_or(zero);
                    self.s.m.select(c, set, hi, pair[0])
                })
                .collect();
        }
        // Past the last power of two the tree covers: no register.
        let span = self.s.m.i32(1 << levels);
        let within = self.s.m.cmp(c, pred::IULT, m0, span);
        self.s.m.select(c, within, level[0], zero)
    }
}

#[cfg(test)]
mod tests {
    use super::{Byte, byte};
    use crate::dxbc::{Container, FourCC};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }

    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (op as u32 & 0x3F) << 25
            | (vdst as u32) << 17
            | (vsrc1 as u32) << 9
            | (src0 as u32 & 0x1FF)
    }

    const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        [
            0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
            (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
        ]
    }

    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    fn lower_cs(native: NativeProgram) -> Vec<u8> {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        super::super::lower(&super::super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower")
        .dxil
    }

    fn sfi0_flags(dxil: &[u8]) -> u64 {
        let parsed = Container::parse(dxil).expect("parse DXBC");
        let sfi0 = parsed.part(FourCC::SFI0).expect("SFI0 part");
        u64::from_le_bytes(sfi0.data.try_into().expect("SFI0 len"))
    }

    #[test]
    fn byte_classification_covers_all_selector_codes() {
        for j in 0..4u32 {
            assert_eq!(byte(j), Byte::Data(false, j));
            assert_eq!(byte(4 + j), Byte::Data(true, j));
        }
        assert_eq!(byte(8), Byte::Sign(false, false));
        assert_eq!(byte(9), Byte::Sign(false, true));
        assert_eq!(byte(10), Byte::Sign(true, false));
        assert_eq!(byte(11), Byte::Sign(true, true));
        assert_eq!(byte(12), Byte::Zero);
        for p in 13..=255u32 {
            assert_eq!(byte(p), Byte::Ones);
        }
    }

    #[test]
    fn perm_constant_sgpr_and_dynamic_lower_without_int64() {
        let build = |body: &[u32]| {
            let mut words = vec![s_mov_b32(5, 0x80)];
            words.extend_from_slice(&s_load_dwordx4(8, 4));
            for i in 0..4u8 {
                words.push(vop1(0x001, i + 1, sgpr(i)));
            }
            words.extend_from_slice(body);
            words.extend_from_slice(&buffer_store_dword(0, 8, 0));
            words.push(S_ENDPGM);
            lower_cs(NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 8,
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
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                }],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 5 << 1,
                    threads: [1, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            })
        };
        let dyn_dxil = build(&vop3(0x344, 0, vgpr(1), vgpr(2), vgpr(3)));
        assert_eq!(sfi0_flags(&dyn_dxil) & 0x8000, 0);
        for sel in [
            0x0405_0607u32,
            0x0504_0100,
            0x0302_0100,
            0x0A0A_0504,
            0x0B09_080C,
            0x0C0C_0C0C,
            0x80FF_0C03,
        ] {
            let mut lit = vop3(0x344, 0, vgpr(1), vgpr(2), 0xFF).to_vec();
            lit.push(sel);
            let lit_dxil = build(&lit);
            assert_eq!(sfi0_flags(&lit_dxil) & 0x8000, 0);

            // Constant selector moved into an SGPR so `s.m.int_k(sv)` triggers `perm_constant`.
            let mut sgpr_sel = vec![0xBE8C_03FF, sel];
            sgpr_sel.extend_from_slice(&vop3(0x344, 0, vgpr(1), vgpr(2), sgpr(12)));
            let sgpr_dxil = build(&sgpr_sel);
            assert_eq!(sfi0_flags(&sgpr_dxil) & 0x8000, 0);
            assert!(
                sgpr_dxil.len() < dyn_dxil.len(),
                "SGPR constant selector {sel:#010x} should fold smaller than dynamic"
            );
        }
    }

    #[test]
    fn movrels_tree_lowers_for_non_power_of_two_ranges() {
        for vgprs in [10u32, 20, 130] {
            let last = vgprs - 1;
            let mut words = vec![s_mov_b32(5, 0x80)];
            words.extend_from_slice(&s_load_dwordx4(8, 4));
            for r in 1..last {
                if r <= 64 {
                    words.push(vop2(0x25, r as u8, 128 + r as u16, 0));
                } else {
                    words.extend([vop2(0x25, r as u8, 255, 0), r]);
                }
            }
            words.extend([
                vop1(0x01, last as u8, 255),
                7777,
                0xBE80_0300 | (124u32 << 16) | 1, // s_mov_b32 m0, s1
                vop1(0x43, last as u8, vgpr(1)),
                vop2(0x1A, 1, 130, 0),
                0xE070_1000,
                0x8002_0000 | last << 8 | 1,
                S_ENDPGM,
            ]);
            let dxil = lower_cs(NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: vgprs as u16,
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
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                }],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 5 << 1,
                    threads: [64, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            });
            assert!(!dxil.is_empty());
        }
    }

    #[cfg(windows)]
    mod gpu {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::Interface;

        use super::super::super::super::host::Host;
        use super::super::super::super::{HostShader, validator};
        use super::{
            S_ENDPGM, buffer_store_dword, s_load_dwordx4, s_mov_b32, sfi0_flags, sgpr, vgpr, vop1,
            vop2, vop3,
        };
        use crate::native::{
            ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo,
            UsedResource,
        };
        use crate::{io, ir, resource, structure};

        fn lower_validated(native: NativeProgram) -> HostShader {
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("resource::track");
            let io = io::raise(&p, &native).expect("io::raise");
            let l = super::super::super::lower(&super::super::super::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            })
            .expect("lower");
            let mut dxil = l.dxil;
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                v.validate(&mut dxil).expect("DXIL validation failed");
            }
            HostShader {
                stage: HwStage::Cs,
                dxil,
                user_data: l.user_data,
                static_samplers: Vec::new(),
                samplers: l.samplers,
                root_cbvs: l.root_cbvs,
                root_srvs: l.root_srvs,
                root_uavs: l.root_uavs,
                root_indexed_views: res.root_indexed_views.clone(),
                kept_per_lane: None,
            }
        }

        fn build_cs(body: &[u32]) -> HostShader {
            let mut words = vec![s_mov_b32(5, 0x80)];
            words.extend_from_slice(&s_load_dwordx4(8, 4));
            for i in 0..4u8 {
                words.push(vop1(0x001, i + 1, sgpr(i)));
            }
            words.extend_from_slice(body);
            words.extend_from_slice(&buffer_store_dword(0, 8, 0));
            words.push(S_ENDPGM);
            lower_validated(NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 8,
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
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                }],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 5 << 1,
                    threads: [1, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            })
        }

        fn device(warp: bool) -> Result<Host, String> {
            let err = |e: windows::core::Error| e.message().to_string();
            // SAFETY: plain D3D12/DXGI calls with valid out pointers.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
                let mut device: Option<ID3D12Device> = None;
                if warp {
                    let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                        .map_err(err)?;
                } else {
                    D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                    if let Some(made) = &device
                        && let Ok(adapter) =
                            factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                        && let Ok(desc) = adapter.GetDesc1()
                        && (desc.Flags & 2 != 0
                            || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                    {
                        return Err("the default device is the software adapter".to_owned());
                    }
                }
                let device = device.ok_or("no device")?;
                let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
                    HighestShaderModel: D3D_SHADER_MODEL_6_6,
                };
                device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_SHADER_MODEL,
                        (&raw mut sm).cast(),
                        size_of_val(&sm) as u32,
                    )
                    .map_err(err)?;
                if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                    return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
                }
                Ok(Host { device })
            }
        }

        fn buffer(
            device: &ID3D12Device,
            bytes: u64,
            heap: D3D12_HEAP_TYPE,
            state: D3D12_RESOURCE_STATES,
        ) -> ID3D12Resource {
            let props = D3D12_HEAP_PROPERTIES {
                Type: heap,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                } else {
                    D3D12_RESOURCE_FLAG_NONE
                },
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: valid descriptions and out pointer.
            unsafe {
                device.CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut r,
                )
            }
            .expect("CreateCommittedResource");
            r.expect("a buffer")
        }

        fn transition(
            r: &ID3D12Resource,
            from: D3D12_RESOURCE_STATES,
            to: D3D12_RESOURCE_STATES,
        ) -> D3D12_RESOURCE_BARRIER {
            D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        // SAFETY: a borrowed pointer the barrier never releases.
                        pResource: unsafe { std::mem::transmute_copy(r) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: from,
                        StateAfter: to,
                    }),
                },
            }
        }

        fn run_dwords(
            host: &Host,
            shader: &HostShader,
            cases: &[[u32; 4]],
            dwords_per_case: usize,
        ) -> Result<Vec<Vec<u32>>, String> {
            let (root, pso) = host.compute_pipeline(shader)?;
            let device = &host.device;
            let case_bytes = (4 * dwords_per_case) as u64;
            let out_bytes = case_bytes * cases.len() as u64;
            let target_bytes = case_bytes.max(256);
            // SAFETY: valid D3D12 calls; buffers live until the fence completes.
            unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .map_err(|e| e.to_string())?;
                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .map_err(|e| e.to_string())?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .map_err(|e| e.to_string())?;
                let target = buffer(
                    device,
                    target_bytes,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let back = buffer(
                    device,
                    out_bytes.max(256),
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let zeros = buffer(
                    device,
                    256,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_COMMON,
                );
                let heap: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 16,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(|e| e.to_string())?;
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: (target_bytes / 4) as u32,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                device.CreateUnorderedAccessView(
                    &target,
                    None,
                    Some(&uav),
                    heap.GetCPUDescriptorHandleForHeapStart(),
                );
                let tables = buffer(
                    device,
                    256,
                    D3D12_HEAP_TYPE_UPLOAD,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let mut p = std::ptr::null_mut();
                tables.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
                std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
                tables.Unmap(0, None);
                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);
                let mut views: Vec<(u8, u8)> = shader
                    .root_cbvs
                    .iter()
                    .map(|&r| (r, 0))
                    .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                    .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                    .collect();
                views.sort_unstable();
                views.dedup();
                let zero_va = zeros.GetGPUVirtualAddress();
                for (k, &(slot, kind)) in views.iter().enumerate() {
                    let param = 1 + k as u32;
                    match kind {
                        0 => list.SetComputeRootConstantBufferView(param, zero_va),
                        1 if slot == crate::emit::SLOT_STRIDES => list
                            .SetComputeRootShaderResourceView(param, tables.GetGPUVirtualAddress()),
                        1 => list.SetComputeRootShaderResourceView(param, zero_va),
                        _ => list.SetComputeRootUnorderedAccessView(param, zero_va),
                    }
                }
                let dwords = shader.user_data_dwords().max(1) as usize;
                for (i, case) in cases.iter().enumerate() {
                    let mut ud = vec![0u32; dwords];
                    for u in &shader.user_data {
                        ud[u.index as usize] = match (u.root, u.slot) {
                            (RootType::Constants, 0) => case[u.dword as usize],
                            (RootType::Table, _) => 0,
                            other => return Err(format!("unexpected user data {other:?}")),
                        };
                    }
                    list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                    list.Dispatch(1, 1, 1);
                    list.ResourceBarrier(&[transition(
                        &target,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    list.CopyBufferRegion(&back, case_bytes * i as u64, &target, 0, case_bytes);
                    list.ResourceBarrier(&[transition(
                        &target,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                }
                list.Close().map_err(|e| e.to_string())?;
                queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
                let fence: ID3D12Fence = device
                    .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                    .map_err(|e| e.to_string())?;
                queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
                let start = std::time::Instant::now();
                while fence.GetCompletedValue() < 1 {
                    if let Err(e) = device.GetDeviceRemovedReason() {
                        return Err(format!("device removed: {e}"));
                    }
                    if start.elapsed().as_secs() > 60 {
                        return Err("the dispatches did not complete".to_owned());
                    }
                    std::thread::yield_now();
                }
                let mut out_ptr = std::ptr::null_mut();
                back.Map(0, None, Some(&mut out_ptr))
                    .map_err(|e| e.to_string())?;
                let flat = std::slice::from_raw_parts(
                    out_ptr.cast::<u32>(),
                    cases.len() * dwords_per_case,
                );
                let out = flat.chunks(dwords_per_case).map(|c| c.to_vec()).collect();
                back.Unmap(0, None);
                Ok(out)
            }
        }

        fn run_cases(
            shader: &HostShader,
            cases: &[[u32; 4]],
            dwords_per_case: usize,
            mut check: impl FnMut(&str, usize, &[u32]),
        ) {
            let _one = crate::emit::host::GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut ran = 0;
            for (label, warp) in [("hardware", false), ("warp", true)] {
                let host = match device(warp) {
                    Ok(host) => host,
                    Err(e) => {
                        eprintln!("no SM 6.6 {label} device ({e}); skipped");
                        continue;
                    }
                };
                let got = run_dwords(&host, shader, cases, dwords_per_case)
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                for (idx, val) in got.iter().enumerate() {
                    check(label, idx, val);
                }
                ran += 1;
            }
            assert!(ran > 0, "no SM 6.6 device");
        }

        #[test]
        fn perm_b32_constant_and_dynamic_selectors_match_rdna2() {
            fn perm_model(a: u32, b: u32, sel: u32) -> u32 {
                let mut out = 0;
                for i in 0..4 {
                    let s = sel >> (8 * i) & 0xFF;
                    let byte = match s {
                        0..=3 => b >> (8 * s) & 0xFF,
                        4..=7 => a >> (8 * (s - 4)) & 0xFF,
                        8..=11 => {
                            let src = if s < 10 { b } else { a };
                            let bit = if s.is_multiple_of(2) { 15 } else { 31 };
                            if src >> bit & 1 != 0 { 0xFF } else { 0 }
                        }
                        12 => 0,
                        _ => 0xFF,
                    };
                    out |= byte << (8 * i);
                }
                out
            }

            let dyn_shader = build_cs(&vop3(0x344, 0, vgpr(1), vgpr(2), vgpr(3)));
            assert_eq!(
                sfi0_flags(&dyn_shader.dxil) & 0x8000,
                0,
                "dynamic v_perm_b32 must not require INT64"
            );

            let a = 0x81_42_F3_04u32;
            let b = 0x11_99_22_FFu32;
            let sels = [
                0x0405_0607u32,
                0x0504_0100,
                0x0302_0100,
                0x0A0A_0504,
                0x0A0A_0A0A,
                0x0B09_080C,
                0x0C0C_0C0C,
                0x0C0D_0E0F,
                0x80FF_0C03,
            ];
            let inputs: Vec<[u32; 4]> = sels.iter().map(|&s| [a, b, s, 0]).collect();
            run_cases(&dyn_shader, &inputs, 1, |backend, i, got| {
                assert_eq!(
                    got[0],
                    perm_model(a, b, sels[i]),
                    "{backend} dyn {:#010x}",
                    sels[i]
                );
            });

            for &sel in &sels {
                let mut lit_words = vop3(0x344, 0, vgpr(1), vgpr(2), 0xFF).to_vec();
                lit_words.push(sel);
                let lit_shader = build_cs(&lit_words);
                assert_eq!(
                    sfi0_flags(&lit_shader.dxil) & 0x8000,
                    0,
                    "constant v_perm_b32 must not require INT64"
                );
                run_cases(&lit_shader, &[[a, b, 0, 0]], 1, |backend, _, got| {
                    assert_eq!(got[0], perm_model(a, b, sel), "{backend} lit {sel:#010x}");
                });

                let mut sgpr_words = vec![0xBE8C_03FF, sel];
                sgpr_words.extend_from_slice(&vop3(0x344, 0, vgpr(1), vgpr(2), sgpr(12)));
                let sgpr_shader = build_cs(&sgpr_words);
                assert_eq!(sfi0_flags(&sgpr_shader.dxil) & 0x8000, 0);
                run_cases(&sgpr_shader, &[[a, b, 0, 0]], 1, |backend, _, got| {
                    assert_eq!(got[0], perm_model(a, b, sel), "{backend} sgpr {sel:#010x}");
                });
            }
        }

        #[test]
        fn indexed_read_handles_non_power_of_two_ranges_and_oob() {
            for vgprs in [10u32, 20, 130] {
                let last = vgprs - 1;
                let mut words = vec![s_mov_b32(5, 0x80)];
                words.extend_from_slice(&s_load_dwordx4(8, 4));
                for r in 1..last {
                    if r <= 64 {
                        words.push(vop2(0x25, r as u8, 128 + r as u16, 0));
                    } else {
                        words.extend([vop2(0x25, r as u8, 255, 0), r]);
                    }
                }
                words.extend([
                    vop1(0x01, last as u8, 255),
                    7777,
                    0xBE80_0300 | (124u32 << 16) | 1,
                    vop1(0x43, last as u8, vgpr(1)),
                    vop2(0x1A, 1, 130, 0),
                    0xE070_1000,
                    0x8002_0000 | last << 8 | 1,
                    S_ENDPGM,
                ]);
                let shader = lower_validated(NativeProgram {
                    stage: HwStage::Cs,
                    wave64: false,
                    vgprs: vgprs as u16,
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
                            slot: 0,
                        },
                    ],
                    used: vec![UsedResource {
                        kind: ResourceType::Uav,
                        root: RootType::Table,
                        table_offset_dwords: 0,
                        lower_bound: 0,
                        stride: 0,
                        dwords: 4,
                        user_data: 4,
                        slot: 0,
                    }],
                    io: StageIo::Cs(ComputeIo {
                        rsrc2: 5 << 1,
                        threads: [64, 1, 1],
                    }),
                    code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                });
                let pow2 = (vgprs - 1).next_power_of_two();
                let m0_vals = [0u32, 1, vgprs - 3, vgprs - 2, vgprs - 1, pow2, u32::MAX];
                let cases: Vec<[u32; 4]> = m0_vals.iter().map(|&m| [0, m, 0, 0]).collect();
                run_cases(&shader, &cases, 64, |backend, i, got| {
                    let m0 = m0_vals[i];
                    let want: Vec<u32> = (0..64)
                        .map(|t| match m0 {
                            m if m < vgprs - 2 => t + 1 + m,
                            m if m == vgprs - 2 => 7777,
                            _ => 0,
                        })
                        .collect();
                    assert_eq!(got, want.as_slice(), "{backend} {vgprs} vgprs, m0={m0:#x}");
                });
            }
        }
    }
}
