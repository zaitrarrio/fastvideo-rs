//! pi-Flow scheduler (host reference, f32).
//!
//! Faithful port of Diffusers `PiflowScheduler` (v0.43.0,
//! `src/diffusers/schedulers/scheduling_piflow.py`, itself from the
//! pi-Flow reference implementation): the distilled DiT emits `n_grid`
//! velocity predictions per latent channel, grouped by grid point
//! (`model_output[..., g*C:(g+1)*C]` is grid point `g`). One scheduler
//! step builds a network-free DX policy from those predictions —
//! `x0_g = x_src - sigma_src * pred_g`, linearly interpolated over the
//! segment in unwarped (raw) time — and integrates it with
//! `num_policy_substeps` Euler substeps per raw-time unit. No CFG:
//! guidance must be exactly 1.0 (enforced by the pipeline plan).
//!
//! The same scheduler instance shape serves video and audio latents;
//! the pipeline keeps two instances so each modality owns its step
//! counter (upstream does the same via `copy.deepcopy`).

use serde::Deserialize;

/// `scheduler/scheduler_config.json` (`PiflowScheduler`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PiflowConfig {
    pub num_train_timesteps: usize,
    pub shift: f64,
    pub n_grid: usize,
    pub eps: f64,
    pub final_step_size_scale: f64,
    pub num_policy_substeps: usize,
}

impl PiflowConfig {
    /// Lite distilled checkpoint values, verbatim.
    pub fn lite_distill() -> Self {
        Self {
            num_train_timesteps: 1000,
            shift: 5.0,
            n_grid: 10,
            eps: 1e-6,
            final_step_size_scale: 0.5,
            num_policy_substeps: 128,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_grid < 2 {
            return Err(format!(
                "PiflowScheduler requires n_grid >= 2, got {}",
                self.n_grid
            ));
        }
        if self.eps <= 0.0 {
            return Err(format!(
                "PiflowScheduler requires eps > 0, got {}",
                self.eps
            ));
        }
        if !(0.0 < self.final_step_size_scale && self.final_step_size_scale <= 1.0) {
            return Err("PiflowScheduler requires 0 < final_step_size_scale <= 1".into());
        }
        if self.num_policy_substeps < 1 {
            return Err("PiflowScheduler requires num_policy_substeps >= 1".into());
        }
        Ok(())
    }
}

/// Map raw flow-matching time to shifted DiT sigma:
/// `shift * t / (1 + (shift - 1) * t)`.
pub fn shift_timesteps(t: f32, shift: f32) -> f32 {
    shift * t / (1.0 + (shift - 1.0) * t)
}

/// Inverse of [`shift_timesteps`]: `sigma / (shift + (1 - shift) * sigma)`.
pub fn unwarp_t(sigma: f32, shift: f32) -> f32 {
    sigma / (shift + (1.0 - shift) * sigma)
}

#[derive(Debug, Clone)]
pub struct PiflowScheduler {
    pub config: PiflowConfig,
    num_inference_steps: usize,
    raw_timesteps: Vec<f32>,
    segments: Vec<f64>,
    sigmas: Vec<f32>,
    timesteps: Vec<f32>,
    step_index: usize,
}

impl PiflowScheduler {
    pub fn new(config: PiflowConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            num_inference_steps: 0,
            raw_timesteps: Vec::new(),
            segments: Vec::new(),
            sigmas: Vec::new(),
            timesteps: Vec::new(),
            step_index: 0,
        })
    }

    /// `set_timesteps`: equal raw-time segments, the final one scaled by
    /// `final_step_size_scale`. Raw times are walked one segment at a
    /// time in f32, as upstream does (`1 - i * segment` differs in the
    /// last bits).
    pub fn set_timesteps(&mut self, num_inference_steps: usize) -> Result<(), String> {
        if num_inference_steps < 1 {
            return Err(format!(
                "num_inference_steps must be positive, got {num_inference_steps}"
            ));
        }
        let one_minus_final = 1.0 - self.config.final_step_size_scale;
        let segment = 1.0 / (num_inference_steps as f64 - one_minus_final);
        let mut segments = vec![segment; num_inference_steps - 1];
        segments.push(segment * self.config.final_step_size_scale);

        let eps = self.config.eps as f32;
        let mut raw_t = 1.0f32;
        let mut raws = Vec::with_capacity(num_inference_steps);
        for &seg in &segments {
            raws.push(raw_t);
            raw_t = (raw_t - seg as f32).max(eps);
        }
        let shift = self.config.shift as f32;
        let sigmas: Vec<f32> = raws.iter().map(|&r| shift_timesteps(r, shift)).collect();
        self.timesteps = sigmas
            .iter()
            .map(|&s| s * self.config.num_train_timesteps as f32)
            .collect();
        self.sigmas = sigmas;
        self.sigmas.push(0.0);
        self.raw_timesteps = raws;
        self.segments = segments;
        self.num_inference_steps = num_inference_steps;
        self.step_index = 0;
        Ok(())
    }

    pub fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    /// Sigmas including the trailing 0 (`len == steps + 1`).
    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    pub fn raw_timesteps(&self) -> &[f32] {
        &self.raw_timesteps
    }

    pub fn segments(&self) -> &[f64] {
        &self.segments
    }

    pub fn step_index(&self) -> usize {
        self.step_index
    }

    /// One pi-Flow step over a channel-last sample.
    ///
    /// `sample` is `[..., C]`, `model_output` is `[..., C * n_grid]`
    /// grouped by grid point. Only the last dimension matters to the
    /// math (everything else is elementwise), so `shape` is the sample
    /// shape and both slices are flat row-major.
    pub fn step(
        &mut self,
        model_output: &[f32],
        sample: &[f32],
        shape: &[usize],
    ) -> Result<Vec<f32>, String> {
        if self.step_index >= self.num_inference_steps {
            return Err("PiflowScheduler.step called after the schedule was exhausted".into());
        }
        let channels = *shape.last().ok_or("piflow: empty shape")?;
        let count: usize = shape.iter().product();
        if sample.len() != count {
            return Err(format!(
                "piflow: sample {} values for shape {shape:?}",
                sample.len()
            ));
        }
        let n_grid = self.config.n_grid;
        if model_output.len() != count * n_grid {
            return Err(format!(
                "Piflow model output channels do not match the sample: expected {}, got {}",
                channels * n_grid,
                if channels == 0 {
                    0
                } else {
                    model_output.len() / (count / channels)
                }
            ));
        }

        let shift = self.config.shift as f32;
        let eps = self.config.eps as f32;
        let raw_src = self.raw_timesteps[self.step_index];
        let segment = self.segments[self.step_index];
        // The policy sees the nominal segment, so the final one ends at
        // 0; only the rollout stops at eps (upstream comment).
        let raw_dst_rollout = (raw_src - segment as f32).max(eps);
        let sigma_src = self.sigmas[self.step_index];

        // DX policy state.
        let policy_raw_src = unwarp_t(sigma_src, shift);
        let policy_raw_dst = (policy_raw_src - segment as f32).max(0.0);
        let policy_segment_size = (policy_raw_src - policy_raw_dst).max(eps);
        // x0 predictions per grid point: x_src - sigma_src * pred_g.
        // Layout [grid][element] for the interpolation gathers.
        let mut x0 = vec![0.0f32; n_grid * count];
        for (i, &x) in sample.iter().enumerate() {
            let token = i / channels;
            let c = i % channels;
            for g in 0..n_grid {
                let pred = model_output[token * channels * n_grid + g * channels + c];
                x0[g * count + i] = x - sigma_src * pred;
            }
        }

        // Policy rollout: Euler substeps in raw time, velocity from the
        // interpolated x0 policy.
        let delta_raw = raw_src - raw_dst_rollout;
        let num_substeps =
            ((delta_raw * self.config.num_policy_substeps as f32).round() as i64).max(1) as usize;
        let substep_size = delta_raw / num_substeps as f32;
        let mut x = sample.to_vec();
        let mut raw_t = raw_src;
        let mut sigma_t = sigma_src;
        let mut x0_interp = vec![0.0f32; count];
        for _ in 0..num_substeps {
            let raw = unwarp_t(sigma_t, shift);
            let u = ((raw - policy_raw_dst) / policy_segment_size).clamp(0.0, 1.0);
            let t = u * (n_grid - 1) as f32;
            let t0 = (t.floor() as i64).clamp(0, n_grid as i64 - 2) as usize;
            let t1 = t0 + 1;
            let w1 = t - t0 as f32;
            let w0 = t1 as f32 - t;
            for i in 0..count {
                x0_interp[i] = w0 * x0[t0 * count + i] + w1 * x0[t1 * count + i];
            }
            let denom = sigma_t.max(eps);
            let raw_minus = (raw_t - substep_size).max(0.0);
            let sigma_minus = shift_timesteps(raw_minus, shift);
            let d_sigma = sigma_minus - sigma_t;
            for i in 0..count {
                let velocity = (x[i] - x0_interp[i]) / denom;
                x[i] += velocity * d_sigma;
            }
            raw_t = raw_minus;
            sigma_t = sigma_minus;
        }

        self.step_index += 1;
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lite(steps: usize) -> PiflowScheduler {
        let mut s = PiflowScheduler::new(PiflowConfig::lite_distill()).unwrap();
        s.set_timesteps(steps).unwrap();
        s
    }

    #[test]
    fn ten_step_schedule() {
        let s = lite(10);
        assert_eq!(s.timesteps().len(), 10);
        assert_eq!(s.sigmas().len(), 11);
        assert_eq!(*s.sigmas().last().unwrap(), 0.0);
        // segment = 1/9.5; final segment half of that.
        assert!((s.segments()[0] - 1.0 / 9.5).abs() < 1e-12);
        assert!((s.segments()[9] - 0.5 / 9.5).abs() < 1e-12);
        assert!((s.segments().iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(s.raw_timesteps()[0], 1.0);
        assert!((s.raw_timesteps()[9] - (1.0 - 9.0 / 9.5) as f32).abs() < 1e-6);
        assert!((s.timesteps()[0] - 1000.0).abs() < 1e-3);
        // sigma(raw=0.05263, shift 5) = 0.21739...
        assert!((s.sigmas()[9] - 0.2173913).abs() < 1e-6);
        // Strictly decreasing.
        assert!(s.timesteps().windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn zero_prediction_is_fixed_point() {
        // pred = 0 => x0 = x_src for every grid point => velocity 0 at
        // the start and the sample never moves.
        let mut s = lite(10);
        let sample = vec![0.5f32, -1.25, 3.0, 0.0];
        let out = s.step(&vec![0.0; 4 * 10], &sample, &[2, 2]).unwrap();
        assert_eq!(out, sample);
    }

    #[test]
    fn grid_ordering_first_point_wins_at_segment_end() {
        // One step, C=1: x0 grid = [-pred_g]. The policy interpolates
        // at u = (raw - raw_dst) / segment_size, so u=1 (segment
        // start) reads the LAST grid point and u=0 (segment end) the
        // FIRST: as sigma -> eps the rollout lands on x0_0.
        // pred = [1, 0, ..., 0] must land near -1, and the reversed
        // grid near 0: this pins the [grid][channel] grouping.
        let mut cfg = PiflowConfig::lite_distill();
        cfg.n_grid = 10;
        let mut s = PiflowScheduler::new(cfg.clone()).unwrap();
        s.set_timesteps(1).unwrap();
        let mut pred = vec![0.0f32; 10];
        pred[0] = 1.0;
        let out = s.step(&pred, &[0.0], &[1, 1]).unwrap();
        assert!((out[0] + 1.0).abs() < 0.1, "got {}", out[0]);

        let mut s = PiflowScheduler::new(cfg).unwrap();
        s.set_timesteps(1).unwrap();
        let mut pred = vec![0.0f32; 10];
        pred[9] = 1.0;
        let out = s.step(&pred, &[0.0], &[1, 1]).unwrap();
        assert!(out[0].abs() < 0.05, "got {}", out[0]);
    }

    #[test]
    fn shape_and_exhaustion_errors() {
        let mut s = lite(2);
        assert!(s.step(&vec![0.0; 3], &[0.0, 0.0], &[1, 2]).is_err());
        s.step(&vec![0.0; 20], &[0.0, 0.0], &[1, 2]).unwrap();
        s.step(&vec![0.0; 20], &[0.0, 0.0], &[1, 2]).unwrap();
        assert!(s.step(&vec![0.0; 20], &[0.0, 0.0], &[1, 2]).is_err());
    }

    #[test]
    fn shift_unwarp_roundtrip() {
        for t in [0.0f32, 0.05, 0.3, 0.9, 1.0] {
            let back = unwarp_t(shift_timesteps(t, 5.0), 5.0);
            assert!((back - t).abs() < 1e-6, "{t} -> {back}");
        }
    }
}
