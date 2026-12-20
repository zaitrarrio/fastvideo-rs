//! Open-H3-Regenerate-2K device pieces: the Sharp curve branch loader and
//! the latent-upscaler entry at Regen geometry. Host semantics (canvases,
//! sigmas, draft contract, curve math) live in
//! [`fastvideo_models::h3::regen`]; docs/ports/h3-regen-2k.md.
//!
//! The upscaler is the Spark bridge's `LatentResizer3D` device graph
//! ([`super::spark`]) reused at the Regen scale (1.8899 at 16:9, latent
//! 48x84 -> 90x160) instead of Spark's fixed x2 canvas, with the same
//! author-node normalisation around it (`N` in, `D` out on an already
//! VAE-normalised latent).

use fastvideo_models::h3::regen::{RegenPlan, RegenWeights, SharpCurve, CURVE_DIM, SHARP_RANK};
use fastvideo_models::h3::spark::{author_node_input, author_node_output};

use crate::rt::tensor::{CudaTensor, Result, TensorError};
use crate::rt::weights::WeightMap;

fn msg(s: impl Into<String>) -> TensorError {
    TensorError::Message(s.into())
}

/// Load the Sharp curve branches + `adaln_t_table` for a `layers`-block,
/// `hidden`-wide DiT. Keys are
/// `transformer.transformer_blocks.{l}.adaln_proj.linear.curve_{A,B}.weight`
/// (FP32, strength folded); every block must be present at the released
/// shapes or the load refuses.
pub fn load_sharp_curve(
    weights: &RegenWeights,
    layers: usize,
    hidden: usize,
) -> Result<SharpCurve> {
    let map = WeightMap::open_files(std::slice::from_ref(&weights.sharp_branches))?;
    let mut factors = Vec::with_capacity(layers);
    for l in 0..layers {
        let p = format!("transformer.transformer_blocks.{l}.adaln_proj.linear");
        let (a_shape, a) = map.get_f32(&format!("{p}.curve_A.weight"))?;
        let (b_shape, b) = map.get_f32(&format!("{p}.curve_B.weight"))?;
        if a_shape != [SHARP_RANK, CURVE_DIM] || b_shape != [18 * hidden, SHARP_RANK] {
            return Err(msg(format!(
                "h3 regen sharp: block {l} curve_A {a_shape:?} / curve_B {b_shape:?}, expected [{SHARP_RANK}, {CURVE_DIM}] / [{}, {SHARP_RANK}]",
                18 * hidden
            )));
        }
        factors.push((a, b));
    }
    let bytes = std::fs::read(&weights.curve_table)
        .map_err(|e| msg(format!("{}: {e}", weights.curve_table.display())))?;
    let table = SharpCurve::table_from_bytes(&bytes).map_err(msg)?;
    SharpCurve::new(table, factors, SHARP_RANK, hidden).map_err(msg)
}

/// The 3-D latent upscaler at Regen geometry.
pub struct RegenUpscaler {
    inner: super::spark::Upscaler,
}

impl RegenUpscaler {
    pub fn load(weights: &RegenWeights) -> Result<Self> {
        Ok(Self {
            inner: super::spark::Upscaler::load(&weights.upscaler)?,
        })
    }

    /// VAE-normalised draft latent `[1, 24, T, h, w]` to the plan's output
    /// latent grid, still VAE-normalised: author-node `N`, the network at
    /// the plan's scale, `D` (h3-rs `Upscaler::upscale`).
    pub fn forward(&self, latent: &CudaTensor, plan: &RegenPlan) -> Result<CudaTensor> {
        if latent.rank() != 5 {
            return Err(msg(format!(
                "h3 regen upscaler: expected NCDHW, got {:?}",
                latent.shape
            )));
        }
        let (b, c, t, h, w) = (
            latent.shape[0],
            latent.shape[1],
            latent.shape[2],
            latent.shape[3],
            latent.shape[4],
        );
        if b != 1 || c != 24 || (h, w) != plan.draft_latent || t != plan.latent_frames {
            return Err(msg(format!(
                "h3 regen upscaler: latent {:?}, plan wants [1, 24, {}, {}, {}]",
                latent.shape, plan.latent_frames, plan.draft_latent.0, plan.draft_latent.1
            )));
        }
        let shape = [b, c, t, h, w];
        let host = latent.host_cow()?.into_owned();
        let normed = author_node_input(&host, shape).map_err(msg)?;
        let mut x = CudaTensor::from_vec(normed, shape.to_vec())?;
        x.pin_device()?;
        let target = [t, plan.output_latent.0, plan.output_latent.1];
        let up = self.inner.forward(&x, plan.upscale_scale as f32, target)?;
        let up_shape = [b, c, t, plan.output_latent.0, plan.output_latent.1];
        if up.shape.as_slice() != up_shape {
            return Err(msg(format!(
                "h3 regen upscaler: {:?}, expected {up_shape:?}",
                up.shape
            )));
        }
        let up_host = up.host_cow()?.into_owned();
        let denorm = author_node_output(&up_host, up_shape).map_err(msg)?;
        let mut out = CudaTensor::from_vec(denorm, up_shape.to_vec())?;
        out.pin_device()?;
        Ok(out)
    }
}
