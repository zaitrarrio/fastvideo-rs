// SPDX-License-Identifier: AGPL-3.0-or-later
//! DWD UltraFrame against its reference (`reference/make_fixtures.py`: the
//! node pack's `SolH3DWDHead` / `MiniMaxH3DWDNormOut` on ComfyUI's
//! `NonCausalViT3DDecoder`, comfy_kitchen's ConvRot dequantization and the
//! pack's pi-Flow presets, torch 2.15.0+cpu), the fixture h3-rs's `h3-dwd`
//! is held to, on the host twins of fastvideo-rs's tensor ops.

use std::path::{Path, PathBuf};

use fastvideo_cudarc::rt::tensor::CudaTensor;
use fastvideo_cudarc::rt::weights::WeightMap;
use fastvideo_dwd::head::{DwdHead, SolConfig};

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dwd_tiny.safetensors")
}

fn fixture() -> WeightMap {
    WeightMap::open_files(&[fixture_path()]).unwrap()
}

fn meta(m: &WeightMap, k: &str) -> String {
    m.lazy().unwrap().metadata().get(k).unwrap().clone()
}

fn get(m: &WeightMap, k: &str) -> (Vec<usize>, Vec<f32>) {
    m.get_f32(k).unwrap()
}

fn tiny_cfg(m: &WeightMap) -> SolConfig {
    let n = |k: &str| meta(m, k).parse::<usize>().unwrap();
    let head_dim = n("head_dim");
    SolConfig {
        heads: n("heads"),
        head_dim,
        layers: n("layers"),
        registers: n("registers"),
        window: n("window"),
        rot: head_dim * 3 / 4,
        ..SolConfig::ultraframe(0)
    }
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn head_matches_the_reference() {
    let m = fixture();
    let cfg = tiny_cfg(&m);
    let eps: f32 = meta(&m, "eps").parse().unwrap();
    let head = DwdHead::load_with(&m, cfg.clone(), eps).unwrap();
    let g: Vec<usize> = meta(&m, "grid")
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let (t, h, w) = (g[0], g[1], g[2]);
    let (fshape, feats) = get(&m, "in.features");
    let (_, t_emb) = get(&m, "in.t_emb");
    let rows = CudaTensor::from_vec(feats, fshape).unwrap();

    // The modulated norm.
    let normed = head.norm(&rows, &t_emb).unwrap();
    let (_, want) = get(&m, "out.normed");
    let got = normed.host_cow().unwrap().into_owned();
    assert!(rel(&got, &want) < 1e-5, "norm {}", rel(&got, &want));

    // The expansion onto Sol rows: the reference keeps them block-major (a
    // block's tokens, then its global rows), ours tokens first.
    let x = head.expand(&normed, (t, h, w)).unwrap();
    let x = x.host_cow().unwrap().into_owned();
    let (_, exp) = get(&m, "out.expanded");
    let (_, bounds) = get(&m, "out.rows");
    let d = cfg.dim();
    let n = t * 4 * h * w;
    let s = cfg.globals();
    let mut tok = 0;
    for (b, &[r0, r1]) in bounds.as_chunks::<2>().0.iter().enumerate() {
        let (r0, r1) = (r0 as usize, r1 as usize);
        let nt = r1 - r0 - s;
        let e = max_abs(&x[tok * d..(tok + nt) * d], &exp[r0 * d..(r0 + nt) * d]);
        assert!(e < 1e-5, "block {b} tokens {e}");
        let e = max_abs(
            &x[(n + b * s) * d..(n + (b + 1) * s) * d],
            &exp[(r1 - s) * d..r1 * d],
        );
        assert!(e < 1e-6, "block {b} globals {e}");
        tok += nt;
    }
    assert_eq!(tok, n);

    // The whole head.
    let px = head.decode(&rows, (t, h, w), &t_emb).unwrap();
    let (ws, want) = get(&m, "out.image"); // [F, 3, H, W]
    assert_eq!((px.c, px.f, px.h, px.w), (ws[1], ws[0], ws[2], ws[3]));
    let (f, c, ph, pw) = (ws[0], ws[1], ws[2], ws[3]);
    let mut want_cm = vec![0f32; want.len()];
    for fi in 0..f {
        for ci in 0..c {
            let s = (fi * c + ci) * ph * pw;
            let o = (ci * f + fi) * ph * pw;
            want_cm[o..o + ph * pw].copy_from_slice(&want[s..s + ph * pw]);
        }
    }
    let e = max_abs(&px.data, &want_cm);
    assert!(
        e < 2e-5,
        "pixels max abs {e}, rel {}",
        rel(&px.data, &want_cm)
    );
}

#[test]
fn convrot_matches_comfy_kitchen() {
    let m = fixture();
    let (_, q) = get(&m, "convrot.q");
    let q: Vec<i8> = q.iter().map(|&v| v as i8).collect();
    let (_, scale) = get(&m, "convrot.scale");
    let (_, want) = get(&m, "convrot.w");
    let (rows, cols) = (scale.len(), q.len() / scale.len());
    let w = fastvideo_dwd::convrot::dequantize(&q, &scale, rows, cols, Some(256)).unwrap();
    assert!(max_abs(&w, &want) < 1e-5, "{}", max_abs(&w, &want));
}

#[test]
fn modes_match_the_node_pack() {
    let s = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dwd_sigmas.json"),
    )
    .unwrap();
    let v: serde_json::Value = serde_json::from_str(&s).unwrap();
    let mut seen = 0;
    for (name, m) in v.as_object().unwrap() {
        let mode = fastvideo_dwd::sampler::MODES
            .into_iter()
            .find(|x| {
                x.steps as u64 == m["steps"].as_u64().unwrap()
                    && x.split as u64 == m["split_step"].as_u64().unwrap()
            })
            .unwrap_or_else(|| panic!("no mode for {name}"));
        assert_eq!(mode.max_raw_t, m["max_raw_t"].as_f64().unwrap() as f32);
        assert_eq!(
            mode.final_step_size_scale,
            m["final_step_size_scale"].as_f64().unwrap() as f32
        );
        let want: Vec<f32> = m["sigmas"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let got = mode.sigmas();
        assert!(max_abs(&got, &want) < 1e-6, "{name}: {got:?} vs {want:?}");
        seen += 1;
    }
    assert_eq!(seen, 3);
}

#[test]
fn a_lazily_opened_adapter_counts_its_refiner_layers() {
    let m = fixture();
    assert!(m.lazy().is_some());
    let layers: usize = meta(&m, "layers").parse().unwrap();
    assert!(layers > 0);
    assert_eq!(fastvideo_dwd::head::adapter_refiner_layers(&m), layers);
}
