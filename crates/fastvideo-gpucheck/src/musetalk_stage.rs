//! MuseTalk stage. `dub` runs our MuseTalk v1.5 port on a finished clip
//! plus a speech wav (the Wan sidecar's work, standalone): video, audio
//! and face crop boxes in, dubbed mp4 out, timed over `--runs` dubs (the
//! first is the warm-up when `--runs` > 1). Writes `dubbed.mp4` and
//! `musetalk.json` (stage split, frames, rtf, peak MiB) into `--out` and
//! the gpucheck report. Stage dump/inject hooks are not implemented
//! in v1 (docs/ports/musetalk.md "Oracle").
//!
//! v1 has no face detector: `--bbox` (or `FASTVIDEO_MUSETALK_BBOX`) is
//! required — one `x1,y1,x2,y2` box or a per-frame box file, FINAL
//! crop-box coordinates (extra_margin +10 already included in y2).

use std::path::PathBuf;

use clap::Subcommand;
use fastvideo_cudarc::musetalk::pipeline::{MuseTalkPipeline, MuseTalkRequest};
use fastvideo_models::musetalk::parse_bboxes;
use serde_json::json;

use crate::report::{Report, StageResult};

#[derive(Subcommand)]
pub enum Stage {
    Dub {
        /// Weight root (`scripts/gpu/fetch-musetalk.py` layout).
        #[arg(long, default_value = "/workspace/weights/musetalk-v15")]
        weights: PathBuf,
        /// Source clip (mp4; read back with ffmpeg, as the sidecar does).
        #[arg(long)]
        video: PathBuf,
        /// Speech wav driving the mouth (any rate; resampled to 16 kHz).
        #[arg(long)]
        audio: PathBuf,
        /// Face crop box(es): `x1,y1,x2,y2` or a per-frame box file
        /// (default: `FASTVIDEO_MUSETALK_BBOX`).
        #[arg(long)]
        bbox: Option<String>,
        /// Output frame rate (upstream trains at 25).
        #[arg(long, default_value_t = 25)]
        fps: u32,
        #[arg(long, default_value_t = 1)]
        runs: usize,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "cuda")]
        device: String,
    },
}

pub fn run(report: &mut Report, stage: &Stage) -> StageResult<()> {
    let Stage::Dub {
        weights,
        video,
        audio,
        bbox,
        fps,
        runs,
        out,
        device,
    } = stage;
    report.set("device", crate::gpu::init(device)?);
    std::fs::create_dir_all(out).map_err(anyhow::Error::from)?;
    let bbox_spec = bbox
        .clone()
        .or_else(|| fastvideo_models::settings::env_var("FASTVIDEO_MUSETALK_BBOX").ok())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "musetalk dub needs --bbox x1,y1,x2,y2 (or a per-frame box file): \
                 v1 has no face detector (docs/ports/musetalk.md)"
            )
        })?;
    let bboxes = parse_bboxes(&bbox_spec).map_err(|e| anyhow::anyhow!(e))?;
    let t = std::time::Instant::now();
    let pipe = MuseTalkPipeline::load(weights)
        .map_err(|e| anyhow::anyhow!("load {}: {e}", weights.display()))?;
    let load_s = t.elapsed().as_secs_f64();
    let req = MuseTalkRequest {
        video: video.clone(),
        audio: audio.clone(),
        bboxes,
        fps: *fps,
    };
    let mut timings = Vec::new();
    let mut last = None;
    let mem = crate::gpu::PeakMem::start();
    for i in 0..(*runs).max(1) {
        let t = std::time::Instant::now();
        let o = pipe
            .generate(&req)
            .map_err(|e| anyhow::anyhow!("dub: {e}"))?;
        let wall = t.elapsed().as_secs_f64();
        let clip_s = o.frames as f64 / f64::from((*fps).max(1));
        eprintln!(
            "musetalk dub run {i}: {wall:.3}s (face {:.3} audio {:.3} unet {:.3} blend {:.3}) \
             {} frames clip {:.3}s rtf {:.3}",
            o.face_s,
            o.audio_s,
            o.unet_s,
            o.blend_s,
            o.frames,
            clip_s,
            wall / clip_s.max(1e-9)
        );
        timings.push(json!({
            "wall_s": wall, "face_s": o.face_s, "audio_s": o.audio_s,
            "unet_s": o.unet_s, "blend_s": o.blend_s, "frames": o.frames,
        }));
        last = Some((o, wall));
    }
    let peak_mib = mem.stop();
    let (o, wall) = last.expect("one run");
    let clip_s = o.frames as f64 / f64::from((*fps).max(1));
    let dubbed = out.join("dubbed.mp4");
    if o.mp4 != dubbed {
        std::fs::copy(&o.mp4, &dubbed).map_err(anyhow::Error::from)?;
    }
    let doc = json!({
        "pipeline": "MuseTalkDub (fastvideo-rs cudarc)",
        "variant": "v1.5",
        "clip_s": clip_s,
        "frames": o.frames,
        "fps": *fps,
        "dub_s": wall,
        "dub_rtf": wall / clip_s.max(1e-9),
        "face_s": o.face_s,
        "audio_s": o.audio_s,
        "unet_s": o.unet_s,
        "blend_s": o.blend_s,
        "load_s": load_s,
        "runs": timings,
        "peak_mib": peak_mib,
        "video": video, "audio": audio, "mp4": dubbed,
    });
    std::fs::write(
        out.join("musetalk.json"),
        serde_json::to_string_pretty(&doc).unwrap_or_default(),
    )
    .map_err(anyhow::Error::from)?;
    report.set("musetalk", doc);
    Ok(())
}
