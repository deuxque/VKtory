//! translate-dir IN_DIR OUT_DIR: every `<stage>-<hash>.bin` console container in IN_DIR is translated with
//! victory-shader; OUT/<STAGE>/<hash>.dxil + .meta.json (same schema as tools/extract_corpus.py) on success,
//! OUT/failures.tsv (hash, stage, error) otherwise.
//!
//! `--host LANES,RDNA` anywhere: vkback's device, its widest subgroup and 1 for AMD hardware (vkback
//! `shader::Host`). Without it RADV on RDNA (victory-shader `VKBACK_HOST`).
//!
//! translate-dir --fingerprint: victory-shader's `emit::translation_fingerprint()` in hex, with this
//! tool's settings and the environment's switches applied: everything a translation made by this
//! process environment depends on besides the container. vkback keys its shader cache on it
//! (`shader::cache_folder`), so every switch the translator reads is in the key (audit A24).
use std::{fmt::Write as _, fs, path::PathBuf};
use rayon::prelude::*;
use victory_shader::{HwStage, RootType};
use victory_shader::emit::{self, HostShader};

fn stage_name(s: HwStage) -> &'static str {
    match s { HwStage::Ls => "LS", HwStage::Hs => "HS", HwStage::Es => "ES", HwStage::Gs => "GS", HwStage::Vs => "VS", HwStage::Ps => "PS", HwStage::Ms => "MS", HwStage::Cs => "CS" }
}
fn root_code(r: RootType) -> u32 {
    match r { RootType::Constants => 0, RootType::Descriptor => 1, RootType::Table => 2, RootType::ImmediateSampler => 3, RootType::ResourceHeap => 4, RootType::SamplerHeap => 5, RootType::Other(x) => 6 + x }
}
fn list(v: &[u8]) -> String { format!("[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")) }
fn meta(s: &HostShader, threads: Option<[u32; 3]>) -> String {
    let mut o = String::new();
    write!(o, "{{\"stage\":\"{}\",\"user_data\":[", stage_name(s.stage)).unwrap();
    o += &s.user_data.iter().map(|u| format!("[{},{},{},{}]", u.index, u.slot, root_code(u.root), u.dword)).collect::<Vec<_>>().join(",");
    write!(o, "],\"user_dwords\":{},\"root_cbvs\":{},\"root_srvs\":{},\"root_uavs\":{},\"root_indexed_views\":[", s.user_data_dwords(), list(&s.root_cbvs), list(&s.root_srvs), list(&s.root_uavs)).unwrap();
    o += &s.root_indexed_views.iter().map(|v| format!("[{},{},{},{},{}]", v.table_slot, v.constant_slot, v.constant_dword, v.byte_offset, v.shift)).collect::<Vec<_>>().join(",");
    write!(o, "],\"static_samplers\":{},\"samplers\":[", s.static_samplers.len()).unwrap();
    o += &s.static_samplers.iter().map(|q| format!("{{\"filter\":{},\"address\":[{},{},{}],\"bias\":{},\"aniso\":{},\"cmp\":{},\"border\":{},\"min_lod\":{},\"max_lod\":{}}}", q.filter_for_host(true), q.address[0], q.address[1], q.address[2], q.mip_lod_bias, q.max_anisotropy, q.comparison, q.border, q.min_lod, q.max_lod)).collect::<Vec<_>>().join(",");
    o += "]";
    // A compute program's group size: a dispatch counted in threads (`DispatchX` flag 0x20) runs
    // the groups that hold them, as victory-gpu's `dispatch_groups` does. Taken from the native
    // programs as victory-gpu's `pipeline::translate` takes it.
    if let Some([x, y, z]) = threads {
        write!(o, ",\"threads\":[{x},{y},{z}]").unwrap();
    }
    // Lane branches the console runs for every lane that stayed per lane, and why (victory-shader
    // `HostShader::kept_per_lane`): vkback counts the pipeline (rule 32).
    if let Some(why) = &s.kept_per_lane {
        write!(o, ",\"kept_per_lane\":{}", json_str(why)).unwrap();
    }
    o += "}";
    o
}
/// `text` as a JSON string (the refusal texts are plain ASCII; quotes and backslashes escaped).
fn json_str(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}
/// A compute container's group size (victory-gpu `pipeline::translate`).
fn cs_threads(container: &[u8]) -> Option<[u32; 3]> {
    let c = victory_shader::Container::parse(container).ok()?;
    let part = c.part(victory_shader::FourCC::DXIL).or(c.part(victory_shader::FourCC::ACCC))?;
    victory_shader::native_programs(part.data).ok()?.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    })
}

fn main() {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let (mut lanes, mut rdna) = emit::VKBACK_HOST;
    if let Some(i) = a.iter().position(|x| x == "--host") {
        let v: Vec<u32> = a.drain(i..i + 2).nth(1).unwrap().split(',').map(|n| n.parse().unwrap()).collect();
        (lanes, rdna) = (v[0], v[1] != 0);
    }
    let mut a = a.into_iter();
    let first = a.next().unwrap();
    if first == "--spilled" {
        // translate-dir --spilled IN_DIR: hashes of the compute containers whose programs read a spilled
        // user-data table, i.e. the console's ray-tracing structure builder (victory-gpu's `of_builder`).
        let inp = PathBuf::from(a.next().unwrap());
        for e in fs::read_dir(&inp).unwrap().filter_map(|e| e.ok()) {
            let name = e.file_name().to_string_lossy().to_string();
            let Some(hash) = name.strip_prefix("compute-").and_then(|n| n.strip_suffix(".bin")) else { continue };
            let Ok(bytes) = fs::read(e.path()) else { continue };
            let Ok(c) = victory_shader::Container::parse(&bytes) else { continue };
            let spilled = c.part(victory_shader::FourCC::DXIL).and_then(|part| victory_shader::native_programs(part.data).ok()).is_some_and(|ps| ps.iter().any(victory_shader::spill::is_spilled));
            if spilled {
                println!("{hash}");
            }
        }
        return;
    }
    // vkback's host settings (one definition, shared with the PE side's translation).
    // Also sets host_native_fp16(rdna) so VICTORY_NATIVE_FP16=1 lowers SM 6.2 half ops on RDNA/RADV.
    emit::set_vkback_host(lanes, rdna);
    // Pixel programs whose DB_SHADER_CONTROL has DEPTH_BEFORE_SHADER get the early depth-stencil
    // test, as the console runs them (victory-shader `early_depth`, port of trustno1 41b4a056). Was
    // VKB_EARLY_DEPTH=1; on for good since the user's validate1 (2026-11-28: prison hair seam gone).
    emit::set_early_depth(true);
    if first == "--fingerprint" {
        // After every setting above: the fingerprint reads them.
        println!("{}", emit::translation_fingerprint().iter().map(|b| format!("{b:02x}")).collect::<String>());
        return;
    }
    let (inp, out) = (PathBuf::from(first), PathBuf::from(a.next().unwrap()));
    let files: Vec<_> = fs::read_dir(&inp).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    let results: Vec<(String, String, Result<(), String>)> = files.par_iter().map(|p| {
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        let (stage, hash) = name.split_once('-').map(|(s, h)| (s.to_string(), h.to_string())).unwrap_or_default();
        let bytes = fs::read(p).unwrap();
        let r = std::panic::catch_unwind(|| emit::translate(&bytes));
        let r = match r {
            Ok(Ok(h)) => {
                let d = out.join(stage_name(h.stage));
                fs::create_dir_all(&d).unwrap();
                fs::write(d.join(format!("{hash}.dxil")), &h.dxil).unwrap();
                fs::write(d.join(format!("{hash}.meta.json")), meta(&h, cs_threads(&bytes))).unwrap();
                Ok(())
            }
            Ok(Err(e)) => Err(format!("{e}")),
            Err(_) => Err("PANIC".to_string()),
        };
        (hash, stage, r)
    }).collect();
    let mut tsv = String::new();
    let (mut ok, mut bad) = (0, 0);
    for (h, s, r) in &results { match r { Ok(()) => ok += 1, Err(e) => { bad += 1; writeln!(tsv, "{h}\t{s}\t{}", e.replace('\n', " ")).unwrap(); } } }
    fs::write(out.join("failures.tsv"), tsv).unwrap();
    println!("translated {ok}, failed {bad}");
}
