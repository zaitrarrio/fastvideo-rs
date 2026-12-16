// SPDX-License-Identifier: AGPL-3.0-or-later
//! The DWD head on the device against the host path, at the release's
//! refiner width (D = 2048, 32 heads of 64) on random weights and a grid
//! wider than one window, so the shifted partial windows, the slab-crossing
//! global rows and the device attention kernels all run. The host path is
//! the one `tests/parity.rs` holds to the node pack.

use std::path::{Path, PathBuf};

use fastvideo_cudarc::rt::tensor::CudaTensor;
use fastvideo_cudarc::rt::weights::WeightMap;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};
use safetensors::tensor::{Dtype, TensorView};

use crate::head::{DwdHead, SolConfig, EXPANSION, FIRST_FRAMES};
use crate::{msg, Result};

/// One compared stage: its name and `‖device − host‖ / ‖host‖`.
#[derive(Debug, Clone)]
pub struct Stage {
    pub name: String,
    pub rel: f32,
}

/// Writes a random-weight head file of `layers` refiner layers (release
/// geometry) for a DiT of width `hidden` and AdaLN input `t_dim`.
pub fn synthetic_head(
    dir: &Path,
    layers: usize,
    hidden: usize,
    t_dim: usize,
    seed: u64,
) -> Result<PathBuf> {
    let cfg = SolConfig::ultraframe(layers);
    let d = cfg.dim();
    let ff = cfg.ffn_mult * d;
    let ee = EXPANSION * EXPANSION;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut add =
        |name: String, shape: Vec<usize>, std: f32, mean: f32, rng: &mut rand::rngs::StdRng| {
            let n: usize = shape.iter().product();
            let dist = Normal::new(0.0f32, std.max(1e-12))
                .unwrap_or_else(|_| Normal::new(0.0, 1.0).unwrap());
            let v: Vec<f32> = (0..n).map(|_| mean + dist.sample(rng)).collect();
            tensors.push((name, shape, v));
        };
    let lin = |rows: usize, cols: usize| (vec![rows, cols], 1.0 / (cols as f32).sqrt());
    add(
        "dwd_norm_out.linear.weight".into(),
        vec![2 * hidden, t_dim],
        0.1,
        0.0,
        &mut rng,
    );
    add(
        "dwd_norm_out.linear.bias".into(),
        vec![2 * hidden],
        0.1,
        0.0,
        &mut rng,
    );
    let p = |k: &str| format!("dwd_pixel_refiner.{k}");
    let (s, sd) = lin(ee * d, hidden);
    add(p("feature_expand.weight"), s, sd, 0.0, &mut rng);
    add(p("feature_expand.bias"), vec![ee * d], 0.02, 0.0, &mut rng);
    add(
        p("register_tokens"),
        vec![1, cfg.registers, d],
        1.0,
        0.0,
        &mut rng,
    );
    for l in 0..layers {
        let b = |k: &str| p(&format!("blocks.{l}.{k}"));
        add(b("norm1.weight"), vec![d], 0.1, 1.0, &mut rng);
        let (s, sd) = lin(3 * d, d);
        add(b("attn.to_qkv.weight"), s, sd, 0.0, &mut rng);
        add(b("attn.to_qkv.bias"), vec![3 * d], 0.02, 0.0, &mut rng);
        let (s, sd) = lin(d, d);
        add(b("attn.to_out.weight"), s, sd, 0.0, &mut rng);
        add(b("attn.to_out.bias"), vec![d], 0.02, 0.0, &mut rng);
        add(b("scale1"), vec![d], 0.1, 0.3, &mut rng);
        add(b("norm2.weight"), vec![d], 0.1, 1.0, &mut rng);
        let (s, sd) = lin(2 * ff, d);
        add(b("ff.w1.weight"), s, sd, 0.0, &mut rng);
        add(b("ff.w1.bias"), vec![2 * ff], 0.02, 0.0, &mut rng);
        let (s, sd) = lin(d, ff);
        add(b("ff.w2.weight"), s, sd, 0.0, &mut rng);
        add(b("ff.w2.bias"), vec![d], 0.02, 0.0, &mut rng);
        add(b("scale2"), vec![d], 0.1, 0.3, &mut rng);
    }
    add(p("norm_out.weight"), vec![d], 0.1, 1.0, &mut rng);
    add(p("norm_out.bias"), vec![d], 0.1, 0.0, &mut rng);
    let px = cfg.patch * cfg.patch * cfg.out_channels;
    let (s, sd) = lin(px * FIRST_FRAMES, d);
    add(p("first_frame_proj_out.weight"), s, sd, 0.0, &mut rng);
    add(
        p("first_frame_proj_out.bias"),
        vec![px * FIRST_FRAMES],
        0.02,
        0.0,
        &mut rng,
    );
    let (s, sd) = lin(px * cfg.patch_t, d);
    add(p("proj_out.weight"), s, sd, 0.0, &mut rng);
    add(
        p("proj_out.bias"),
        vec![px * cfg.patch_t],
        0.02,
        0.0,
        &mut rng,
    );

    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .map(|(n, s, v)| (n, s, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    let views = bytes
        .iter()
        .map(|(n, s, b)| {
            TensorView::new(Dtype::F32, s.clone(), b)
                .map(|v| (n.clone(), v))
                .map_err(|e| msg(format!("{n}: {e}")))
        })
        .collect::<Result<Vec<_>>>()?;
    std::fs::create_dir_all(dir).map_err(|e| msg(format!("{}: {e}", dir.display())))?;
    let path = dir.join(format!("dwd_head_check_{layers}l.safetensors"));
    safetensors::serialize_to_file(views, None, &path)
        .map_err(|e| msg(format!("{}: {e}", path.display())))?;
    Ok(path)
}

fn host(x: &CudaTensor) -> Result<Vec<f32>> {
    Ok(x.host_cow()?.into_owned())
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt() as f32
}

/// Each stage of the head on `grid = (t, h, w)` DiT tokens, run once on
/// the host and once on `device`, compared. `layers` refiner layers.
pub fn device_vs_host(
    dir: &Path,
    device: &str,
    layers: usize,
    grid: (usize, usize, usize),
    seed: u64,
) -> Result<Vec<Stage>> {
    let (hidden, t_dim) = (256, 8);
    let file = synthetic_head(dir, layers, hidden, t_dim, seed)?;
    let map = WeightMap::open_files(&[file]).map_err(|e| msg(e.to_string()))?;
    let (t, h, w) = grid;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0x5eed);
    let feats: Vec<f32> = (0..t * h * w * hidden)
        .map(|_| rng.random_range(-2.0f32..2.0))
        .collect();
    let t_emb: Vec<f32> = (0..t_dim).map(|_| rng.random_range(-1.0f32..1.0)).collect();
    let sol_grid = (t, EXPANSION * h, EXPANSION * w);

    let run = || -> Result<Vec<(String, Vec<f32>)>> {
        let mut out = Vec::new();
        for upto in 1..=layers {
            let head = DwdHead::load_with(&map, SolConfig::ultraframe(upto), 1e-6)?;
            let rows = CudaTensor::from_vec(feats.clone(), vec![t * h * w, hidden])?.to_device()?;
            let normed = head.norm(&rows, &t_emb)?;
            let x = head.expand(&normed, (t, h, w))?;
            if upto == 1 {
                out.push(("norm".to_string(), host(&normed)?));
                out.push(("expand".to_string(), host(&x)?));
            }
            let sol = head.refine(x, sol_grid)?;
            out.push((format!("refine {upto} layer(s)"), host(&sol)?));
            if upto == layers {
                out.push(("pixels".to_string(), head.pixels(&sol, sol_grid)?.data));
            }
        }
        Ok(out)
    };
    fastvideo_cudarc::resolve_device("cpu").map_err(|e| msg(e.to_string()))?;
    let want = run()?;
    fastvideo_cudarc::resolve_device(device).map_err(|e| msg(e.to_string()))?;
    let got = run()?;
    Ok(want
        .iter()
        .zip(&got)
        .map(|((name, a), (_, b))| Stage {
            name: name.clone(),
            rel: rel(b, a),
        })
        .collect())
}

/// The head on another implementation's real inputs: `dump` is h3-rs's
/// `H3_DWD_DUMP` directory (`rows.f32`, `meta.txt`, `pixels.f32`), `adapter`
/// the DWD file. Runs [`DwdHead::decode`] on `device` and compares its pixels
/// with the dump's: the whole clip, then per channel.
pub fn against_dump(dump: &Path, adapter: &Path, device: &str, eps: f32) -> Result<Vec<Stage>> {
    let io = |e: std::io::Error| msg(format!("{}: {e}", dump.display()));
    let floats = |name: &str| -> Result<Vec<f32>> {
        let b = std::fs::read(dump.join(name)).map_err(io)?;
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    };
    let meta = std::fs::read_to_string(dump.join("meta.txt")).map_err(io)?;
    let field = |key: &str| -> Vec<String> {
        meta.lines()
            .find_map(|l| l.strip_prefix(&format!("{key} ")))
            .map(|r| r.split_whitespace().map(str::to_string).collect())
            .unwrap_or_default()
    };
    let nums = |key: &str| -> Result<Vec<usize>> {
        field(key)
            .iter()
            .map(|v| {
                v.parse::<usize>()
                    .map_err(|e| msg(format!("meta {key}: {e}")))
            })
            .collect()
    };
    let g = nums("grid")?;
    let p = nums("pixels")?;
    let t_emb: Vec<f32> = field("t_emb")
        .iter()
        .map(|v| {
            v.parse::<f32>()
                .map_err(|e| msg(format!("meta t_emb: {e}")))
        })
        .collect::<Result<_>>()?;
    let (&[t, h, w], &[c, f, ph, pw]) = (&g[..], &p[..]) else {
        return Err(msg("meta.txt: grid T H W and pixels C F H W"));
    };
    fastvideo_cudarc::resolve_device(device).map_err(|e| msg(e.to_string()))?;
    let map = WeightMap::open_files(&[adapter.to_path_buf()]).map_err(|e| msg(e.to_string()))?;
    let head = DwdHead::load(&map, eps)?;
    let rows = floats("rows.f32")?;
    let n = t * h * w;
    if rows.len() != n * head.hidden {
        return Err(msg(format!(
            "rows.f32 holds {} values, the grid {n} × {}",
            rows.len(),
            head.hidden
        )));
    }
    // `dwd_norm_out` in f64, two-pass, as the reference to the head's norm.
    let hd = head.hidden;
    let (scale, shift) = head.modulation(&t_emb)?;
    let mut normed_ref = vec![0f32; rows.len()];
    let mut row_stats = (0f64, 0f64);
    for (src, dst) in rows.chunks_exact(hd).zip(normed_ref.chunks_exact_mut(hd)) {
        let mu = src.iter().map(|&v| f64::from(v)).sum::<f64>() / hd as f64;
        let var = src
            .iter()
            .map(|&v| (f64::from(v) - mu).powi(2))
            .sum::<f64>()
            / hd as f64;
        row_stats.0 = row_stats.0.max(mu.abs());
        row_stats.1 = row_stats.1.max(var.sqrt());
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for (k, (d, &v)) in dst.iter_mut().zip(src).enumerate() {
            *d = ((f64::from(v) - mu) * inv * (1.0 + f64::from(scale[k])) + f64::from(shift[k]))
                as f32;
        }
    }
    let rows = CudaTensor::from_vec(rows, vec![n, head.hidden])?.to_device()?;
    let normed = head.norm(&rows, &t_emb)?;
    let normed_host = normed.host_cow()?.into_owned();
    // Stage by stage against the dump's own (when h3-rs wrote them).
    let mut staged = Vec::new();
    if dump.join("refined.f32").exists() {
        let x = head.expand(&normed, (t, h, w))?;
        let xh = x.host_cow()?.into_owned();
        let sol = head.refine(x, (t, EXPANSION * h, EXPANSION * w))?;
        let sh = sol.host_cow()?.into_owned();
        for (name, got) in [
            ("normed.f32", &normed_host),
            ("expanded.f32", &xh),
            ("refined.f32", &sh),
        ] {
            let want = floats(name)?;
            // h3-rs's refined buffer still holds the global rows after the tokens.
            let want = &want[..got.len().min(want.len())];
            staged.push(Stage {
                name: format!("h3-rs {name}"),
                rel: rel(got, want),
            });
        }
        // Each refiner layer's input against h3-rs is not dumped; the first
        // layer alone on h3-rs's expanded rows narrows a refine mismatch.
        let x1 = CudaTensor::from_vec(
            floats("expanded.f32")?,
            vec![xh.len() / head.cfg.dim(), head.cfg.dim()],
        )?
        .to_device()?;
        let sol1 = head.refine(x1, (t, EXPANSION * h, EXPANSION * w))?;
        let s1 = sol1.host_cow()?.into_owned();
        let want = floats("refined.f32")?;
        staged.push(Stage {
            name: "refine of h3-rs's expanded rows".into(),
            rel: rel(&s1, &want[..s1.len().min(want.len())]),
        });
        // fastvideo's projections on h3-rs's refined rows, against h3-rs's pixels.
        let d = head.cfg.dim();
        let n_sol = t * EXPANSION * h * EXPANSION * w;
        let sol_h3 =
            CudaTensor::from_vec(want[..n_sol * d].to_vec(), vec![n_sol, d])?.to_device()?;
        let pix = head.pixels(&sol_h3, (t, EXPANSION * h, EXPANSION * w))?;
        staged.push(Stage {
            name: "pixels of h3-rs's refined rows".into(),
            rel: rel(&pix.data, &floats("pixels.f32")?),
        });
    }
    drop(normed);
    let got = head.decode(&rows, (t, h, w), &t_emb)?;
    let want = floats("pixels.f32")?;
    if (got.c, got.f, got.h, got.w) != (c, f, ph, pw) {
        return Err(msg(format!(
            "pixels {}×{}×{}×{}, the dump {c}×{f}×{ph}×{pw}",
            got.c, got.f, got.h, got.w
        )));
    }
    let plane = f * ph * pw;
    let staged_out = staged;
    let mut stages = vec![
        Stage {
            name: format!(
                "norm vs f64 (max |row mean| {:.3e}, max row std {:.3e})",
                row_stats.0, row_stats.1
            ),
            rel: rel(&normed_host, &normed_ref),
        },
        Stage {
            name: "pixels".into(),
            rel: rel(&got.data, &want),
        },
    ];
    for ch in 0..c {
        let (a, b) = (
            &got.data[ch * plane..][..plane],
            &want[ch * plane..][..plane],
        );
        stages.push(Stage {
            name: format!("channel {ch} (means {:.4} / {:.4})", mean(a), mean(b)),
            rel: rel(a, b),
        });
    }
    stages.extend(staged_out);
    let first = ph * pw;
    stages.push(Stage {
        name: "frame 0".into(),
        rel: rel(
            &(0..c)
                .flat_map(|ch| got.data[ch * plane..][..first].to_vec())
                .collect::<Vec<_>>(),
            &(0..c)
                .flat_map(|ch| want[ch * plane..][..first].to_vec())
                .collect::<Vec<_>>(),
        ),
    });
    Ok(stages)
}

fn mean(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len().max(1) as f64
}
