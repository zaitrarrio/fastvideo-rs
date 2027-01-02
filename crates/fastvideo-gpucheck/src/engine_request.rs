//! The request of one `fv-gpucheck engine` job, built as the serve front end
//! builds a client's. Apart from `engine_stage` (which needs a GPU build) so
//! that its tests negotiate it on a CPU.

use std::path::Path;

use fastvideo_protocol::{
    Anchor, CanvasSpec, GenerationRequest, Keyframe, Length, MediaRef, ProtocolId, Snap,
    StagedInputs, StagedMedia, Task, TimingSpec, UploadId,
};

/// What the command line says about the job. A `None` is the model's default.
pub struct Clip<'a> {
    pub model: &'a str,
    pub prompt: &'a str,
    pub seed: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub num_frames: Option<u32>,
    /// The first frame: the job is image-to-video.
    pub image: Option<&'a Path>,
}

/// The request and the files staged for it.
pub fn build(clip: &Clip<'_>) -> anyhow::Result<(GenerationRequest, StagedInputs)> {
    let mut req = GenerationRequest::text(ProtocolId::Native, clip.model, clip.prompt);
    req.seed = Some(clip.seed);
    if let (Some(width), Some(height)) = (clip.width, clip.height) {
        req.canvas = CanvasSpec::Exact { width, height };
    }
    req.timing = TimingSpec {
        length: match clip.num_frames {
            Some(n) => Length::Frames {
                value: n,
                snap: Snap::Exact,
            },
            None => Length::ModelDefault,
        },
        fps: None,
    };
    let staged = match clip.image {
        Some(image) => first_frame(&mut req, image)?,
        None => StagedInputs::default(),
    };
    Ok((req, staged))
}

/// Makes `req` image-to-video from `image`, a local file staged as an upload.
fn first_frame(req: &mut GenerationRequest, image: &Path) -> anyhow::Result<StagedInputs> {
    let path = image
        .canonicalize()
        .map_err(|e| anyhow::anyhow!("--image {}: {e}", image.display()))?;
    let probe = fastvideo_media::probe::probe_image(&path)?
        .ok_or_else(|| anyhow::anyhow!("--image {}: not a PNG or JPEG", image.display()))?;
    req.task = Task::I2V;
    req.keyframes = vec![Keyframe {
        at: Anchor::First,
        image: MediaRef::Upload(UploadId(path.display().to_string())),
    }];
    let staged = StagedMedia {
        mime: format!("image/{}", probe.format),
        bytes: std::fs::metadata(&path)?.len(),
        probe: (&probe).into(),
        path,
    };
    Ok(StagedInputs {
        keyframes: vec![(Anchor::First, staged)],
        ..StagedInputs::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastvideo_engine_service::cuda::{self, validate, CudaModel, CudaRecipe, WeightLayout};
    use fastvideo_protocol::negotiate;

    fn fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/gpu/fixtures/ti2v-beach-832x480.jpg")
    }

    fn clip<'a>(model: &'a CudaModel, image: Option<&'a Path>) -> Clip<'a> {
        Clip {
            model: model.id.as_str(),
            prompt: "waves roll in",
            seed: 1024,
            width: None,
            height: None,
            num_frames: None,
            image,
        }
    }

    /// Every Wan variant that takes a first frame accepts the one `--image`
    /// gives, and the job names the file the pipeline opens.
    #[test]
    fn an_image_becomes_a_job_of_every_wan_i2v_model() {
        let (image, mut ids) = (fixture(), Vec::new());
        for m in cuda::catalog(&WeightLayout::default()).unwrap() {
            let caps = m.caps();
            let CudaRecipe::Wan(recipe) = &m.recipe else {
                continue;
            };
            if !caps.tasks.contains(&Task::I2V) {
                continue;
            }
            let (req, staged) = build(&clip(&m, Some(&image))).unwrap();
            let job = negotiate(&req, &caps, &staged).unwrap_or_else(|e| panic!("{}: {e}", m.id));
            assert_eq!(job.task, Task::I2V, "{}", m.id);
            assert_eq!(
                job.keyframes,
                [(Anchor::First, image.canonicalize().unwrap())],
                "{}",
                m.id
            );
            validate::wan(recipe, &job).unwrap_or_else(|e| panic!("{}: {e}", m.id));
            ids.push(m.id.to_string());
        }
        for id in ["wan22-i2v-a14b-4step", "wan22-i2v-a14b-4step-taehv"] {
            assert!(ids.iter().any(|i| i == id), "{id} not in {ids:?}");
        }
    }

    /// The image-to-video-only variants refuse a job without one.
    #[test]
    fn an_i2v_only_model_needs_an_image() {
        let cat = cuda::catalog(&WeightLayout::default()).unwrap();
        let m = cuda::find(&cat, "wan22-i2v-a14b-4step").unwrap();
        let (req, staged) = build(&clip(&m, None)).unwrap();
        assert!(negotiate(&req, &m.caps(), &staged).is_err());
    }

    /// The gold cells' canvas and length.
    #[test]
    fn the_command_lines_geometry_is_the_jobs() {
        let cat = cuda::catalog(&WeightLayout::default()).unwrap();
        let m = cuda::find(&cat, "wan22-i2v-a14b-4step").unwrap();
        let image = fixture();
        let (req, staged) = build(&Clip {
            width: Some(1280),
            height: Some(720),
            num_frames: Some(81),
            ..clip(&m, Some(&image))
        })
        .unwrap();
        let job = negotiate(&req, &m.caps(), &staged).unwrap();
        assert_eq!((job.width, job.height, job.num_frames), (1280, 720, 81));
        assert_eq!((job.fps, job.seed), (16, 1024));
    }
}
