//! The Wan DiT on a PJRT device: weights and host inputs, the compiled
//! program, one forward, and FastWan's DMD sampler around it.

use crate::compile_options;
use crate::io;
use crate::pjrt::{Buffer, Client, Device, Executable, PjrtError};
use crate::shlo::Elem;
use crate::wan_dit::{self, DitProgram, WeightSpec};
use crate::weights::{SafetensorsDir, WeightsError};
use fastvideo_models::DmdSchedule;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum WanTpuError {
    #[error(transparent)]
    Pjrt(#[from] PjrtError),
    #[error(transparent)]
    Weights(#[from] WeightsError),
    #[error("{0}")]
    Input(String),
    #[error("{path}: {err}")]
    Io { path: String, err: std::io::Error },
}

pub type Result<T> = std::result::Result<T, WanTpuError>;

/// Host data of one program argument.
#[derive(Debug, Clone)]
pub enum HostData {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    I32(Vec<i32>),
}

/// One program argument on the host.
#[derive(Debug, Clone)]
pub struct HostArray {
    pub name: String,
    pub dims: Vec<usize>,
    pub data: HostData,
}

impl HostArray {
    pub(crate) fn f32(name: &str, dims: &[usize], data: Vec<f32>) -> Self {
        Self {
            name: name.into(),
            dims: dims.to_vec(),
            data: HostData::F32(data),
        }
    }

    pub(crate) fn i32(name: &str, dims: &[usize], data: Vec<i32>) -> Self {
        Self {
            name: name.into(),
            dims: dims.to_vec(),
            data: HostData::I32(data),
        }
    }

    pub(crate) fn upload(&self, client: &Client, device: &Device) -> Result<Buffer> {
        let dims: Vec<i64> = self.dims.iter().map(|&d| d as i64).collect();
        Ok(match &self.data {
            HostData::F32(v) => client.upload_f32(v, &dims, device)?,
            HostData::Bf16(v) => client.upload_bf16(v, &dims, device)?,
            HostData::I32(v) => client.upload_i32(v, &dims, device)?,
        })
    }
}

/// Read every weight of `program` from a Diffusers `transformer/` directory,
/// linear weights in the program's weight element type.
pub fn load_weights(dir: &Path, program: &DitProgram) -> Result<Vec<HostArray>> {
    let st = SafetensorsDir::open(dir)?;
    wan_dit::weight_specs_for(program)
        .into_iter()
        .map(|WeightSpec { name, dims, matmul }| {
            let dims: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
            let data = if matmul && program.weight_elem == Elem::Bf16 {
                HostData::Bf16(st.bf16(&name, &dims)?)
            } else {
                HostData::F32(st.f32(&name, &dims)?)
            };
            Ok(HostArray { name, dims, data })
        })
        .collect()
}

/// UMT5 output `[n, text_dim]` (or `[1, n, text_dim]`) zero-padded to
/// `[text_len, text_dim]`, as `WanPipeline` pads prompt embeddings.
pub fn pad_text(shape: &[usize], data: &[f32], program: &DitProgram) -> Result<Vec<f32>> {
    let td = program.arch.text_dim;
    let rows = match shape {
        [n, d] | [1, n, d] if *d == td => *n,
        _ => {
            return Err(WanTpuError::Input(format!(
                "text embeddings {shape:?}: expected [n, {td}] or [1, n, {td}]"
            )))
        }
    };
    if rows > program.text_len {
        return Err(WanTpuError::Input(format!(
            "{rows} text rows, the program takes {}",
            program.text_len
        )));
    }
    let mut out = vec![0f32; program.text_len * td];
    out[..rows * td].copy_from_slice(&data[..rows * td]);
    Ok(out)
}

/// The rope tables of `program` (`[S, head_dim / 2]` each).
pub fn rope_args(program: &DitProgram) -> Result<(HostArray, HostArray)> {
    let grid = program.patch_grid().map_err(WanTpuError::Input)?;
    let s = program.tokens().map_err(WanTpuError::Input)?;
    let half = program.arch.attention_head_dim / 2;
    let (c, sn) = wan_dit::rope_tables(program.arch.attention_head_dim, grid);
    Ok((
        HostArray::f32("rope_cos", &[s, half], c),
        HostArray::f32("rope_sin", &[s, half], sn),
    ))
}

/// The VSA tile-index arguments of `program` (none for dense attention).
pub fn vsa_args(program: &DitProgram) -> Result<Vec<HostArray>> {
    let Some(plan) = program.vsa_plan().map_err(WanTpuError::Input)? else {
        return Ok(Vec::new());
    };
    Ok(plan
        .program_arrays()
        .into_iter()
        .zip(plan.program_dims())
        .zip(crate::vsa::IDX_NAMES)
        .map(|((data, n), name)| HostArray::i32(name, &[n], data))
        .collect())
}

/// The data arguments for one forward (latent, t_freq, padded text, rope
/// tables, and under VSA the tile indices).
pub fn data_args(
    program: &DitProgram,
    latent: &[f32],
    t: f32,
    text_padded: Vec<f32>,
) -> Result<Vec<HostArray>> {
    let ld = program.latent_dims();
    if latent.len() != ld.iter().product::<usize>() {
        return Err(WanTpuError::Input(format!(
            "latent of {} values, the program takes {ld:?}",
            latent.len()
        )));
    }
    let (cos, sin) = rope_args(program)?;
    let mut v = vec![
        HostArray::f32("latent", &ld, latent.to_vec()),
        HostArray::f32(
            "t_freq",
            &[program.arch.freq_dim],
            wan_dit::timestep_freqs(t, program.arch.freq_dim),
        ),
        HostArray::f32(
            "text",
            &[program.text_len, program.arch.text_dim],
            text_padded,
        ),
        cos,
        sin,
    ];
    v.extend(vsa_args(program)?);
    Ok(v)
}

/// The DMD program's first five arguments ([`wan_dit::build_dmd`]): the
/// initial latents, every step's noise (`[steps, C, F, H, W]`, zeros for the
/// last step, which returns `x0`), timestep frequencies, `sigma_t` and
/// `sigma_next`; the same draws as [`dmd_denoise`].
pub fn dmd_tables(
    program: &DitProgram,
    sched: &DmdSchedule,
    seed: u64,
    latents: &[f32],
) -> Result<Vec<HostArray>> {
    let ld = program.latent_dims();
    let n = ld.iter().product::<usize>();
    if latents.len() != n {
        return Err(WanTpuError::Input(format!(
            "latents of {} values, the program takes {ld:?}",
            latents.len()
        )));
    }
    let steps = sched.num_steps();
    let fd = program.arch.freq_dim;
    let mut noise = Vec::with_capacity(steps * n);
    let mut tfreqs = Vec::with_capacity(steps * fd);
    let mut sig = Vec::with_capacity(steps);
    let mut sig_next = Vec::with_capacity(steps);
    for (i, &t) in sched.train_timesteps.iter().enumerate() {
        let c = sched.step_coeffs(i);
        tfreqs.extend(wan_dit::timestep_freqs(t as f32, fd));
        sig.push(c.sigma_t as f32);
        sig_next.push(c.sigma_next.unwrap_or(0.0) as f32);
        if sched.is_last(i) {
            noise.extend(std::iter::repeat_n(0.0, n));
        } else {
            noise.extend(dmd_noise(seed, i, n));
        }
    }
    let mut nd = vec![steps];
    nd.extend_from_slice(&ld);
    Ok(vec![
        HostArray::f32("latent", &ld, latents.to_vec()),
        HostArray::f32("noise", &nd, noise),
        HostArray::f32("t_freqs", &[steps, fd], tfreqs),
        HostArray::f32("sigma", &[steps], sig),
        HostArray::f32("sigma_next", &[steps], sig_next),
    ])
}

/// The DMD program and every argument as a run directory (see [`export`]).
pub fn export_dmd(
    out: &Path,
    program: &DitProgram,
    sched: &DmdSchedule,
    seed: u64,
    latents: &[f32],
    text_padded: Vec<f32>,
    weights: Vec<HostArray>,
) -> Result<()> {
    let mlir = wan_dit::build_dmd(program, sched.num_steps()).map_err(WanTpuError::Input)?;
    let mut args = dmd_tables(program, sched, seed, latents)?;
    // text, rope tables and VSA indices: a forward's data arguments after
    // its latent and t_freq
    args.extend(
        data_args(program, latents, 0.0, text_padded)?
            .into_iter()
            .skip(2),
    );
    args.extend(weights);
    let dims: Vec<usize> = program.latent_dims().to_vec();
    export_program(out, &mlir, &[("latents", &dims)], &args)
}

/// Write a self-contained run directory: `program.mlir`, every argument as
/// `args/NNN.{f32|bf16}` + `.shape`, `args.json` (order, names, dtypes) and
/// `compile_options.hex`. `scripts/tpu/run_stablehlo.py` executes it on any
/// XLA backend jax has (its CPU here, a TPU on a TPU VM).
pub fn export(out: &Path, program: &DitProgram, args: &[HostArray]) -> Result<()> {
    let mlir = wan_dit::build(program).map_err(WanTpuError::Input)?;
    let dims: Vec<usize> = program.output_dims().to_vec();
    export_program(out, &mlir, &[("velocity", &dims)], args)
}

/// Any program and its arguments as a run directory (see [`export`]).
pub fn export_program(
    out: &Path,
    mlir: &str,
    outputs: &[(&str, &[usize])],
    args: &[HostArray],
) -> Result<()> {
    let ioe = |p: &Path, err: std::io::Error| WanTpuError::Io {
        path: p.display().to_string(),
        err,
    };
    std::fs::create_dir_all(out.join("args")).map_err(|e| ioe(out, e))?;
    let p = out.join("program.mlir");
    std::fs::write(&p, mlir).map_err(|e| ioe(&p, e))?;
    let p = out.join("compile_options.hex");
    std::fs::write(&p, compile_options::single_device_hex()).map_err(|e| ioe(&p, e))?;
    let mut list = Vec::new();
    for (i, a) in args.iter().enumerate() {
        let prefix = out.join("args").join(format!("{i:04}"));
        let dtype = match &a.data {
            HostData::F32(v) => {
                io::write_f32(&prefix, &a.dims, v).map_err(|e| ioe(&prefix, e))?;
                "f32"
            }
            HostData::Bf16(v) => {
                io::write_bf16(&prefix, &a.dims, v).map_err(|e| ioe(&prefix, e))?;
                "bf16"
            }
            HostData::I32(v) => {
                io::write_i32(&prefix, &a.dims, v).map_err(|e| ioe(&prefix, e))?;
                "i32"
            }
        };
        list.push(serde_json::json!({
            "file": format!("args/{i:04}"),
            "name": a.name,
            "dims": a.dims,
            "dtype": dtype,
        }));
    }
    let outputs: Vec<_> = outputs
        .iter()
        .map(|(n, d)| serde_json::json!({"name": n, "dims": d}))
        .collect();
    let p = out.join("args.json");
    let body = serde_json::to_string_pretty(&serde_json::json!({
        "program": "program.mlir",
        "outputs": outputs,
        "args": list,
    }))
    .map_err(|e| WanTpuError::Input(e.to_string()))?;
    std::fs::write(&p, body).map_err(|e| ioe(&p, e))
}

/// The Wan DiT compiled and resident on one PJRT device.
pub struct WanDitTpu {
    pub program: DitProgram,
    client: Client,
    device: Device,
    exe: Executable,
    weights: Vec<Buffer>,
    rope: (Buffer, Buffer),
    /// The VSA tile indices (empty for dense attention).
    vsa_idx: Vec<Buffer>,
    text: Option<Buffer>,
    /// The device-side DMD program and its step count.
    dmd: Option<(Executable, usize)>,
    /// Seconds spent in `PJRT_Client_Compile`.
    pub compile_s: f64,
}

impl WanDitTpu {
    /// Compile `program` and upload `weights` (from [`load_weights`]) to the
    /// client's first device, the one the program runs on.
    pub fn new(client: &Client, program: DitProgram, weights: &[HostArray]) -> Result<Self> {
        let device = client
            .devices()?
            .into_iter()
            .next()
            .ok_or_else(|| WanTpuError::Input("the PJRT client has no devices".into()))?;
        let mlir = wan_dit::build(&program).map_err(WanTpuError::Input)?;
        let t0 = std::time::Instant::now();
        let exe = client.compile(&mlir, &compile_options::single_device())?;
        let compile_s = t0.elapsed().as_secs_f64();
        let specs = wan_dit::weight_specs_for(&program);
        if weights.len() != specs.len() {
            return Err(WanTpuError::Input(format!(
                "{} weights, the program takes {}",
                weights.len(),
                specs.len()
            )));
        }
        let mut bufs = Vec::with_capacity(weights.len());
        for (w, s) in weights.iter().zip(&specs) {
            if w.name != s.name {
                return Err(WanTpuError::Input(format!(
                    "weight {} where the program takes {}",
                    w.name, s.name
                )));
            }
            bufs.push(w.upload(client, &device)?);
        }
        let (c, s) = rope_args(&program)?;
        let rope = (c.upload(client, &device)?, s.upload(client, &device)?);
        let vsa_idx = vsa_args(&program)?
            .iter()
            .map(|a| a.upload(client, &device))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            program,
            client: client.clone(),
            device,
            exe,
            weights: bufs,
            rope,
            vsa_idx,
            text: None,
            dmd: None,
            compile_s,
        })
    }

    /// Compile the device-side DMD program ([`wan_dit::build_dmd`]) for
    /// `steps` steps; it shares this model's resident weights. Returns the
    /// compile seconds.
    pub fn compile_dmd(&mut self, steps: usize) -> Result<f64> {
        let mlir = wan_dit::build_dmd(&self.program, steps).map_err(WanTpuError::Input)?;
        let t0 = std::time::Instant::now();
        let exe = self
            .client
            .compile(&mlir, &compile_options::single_device())?;
        let s = t0.elapsed().as_secs_f64();
        self.dmd = Some((exe, steps));
        Ok(s)
    }

    /// FastWan's DMD sampler in one device call (after [`Self::compile_dmd`]
    /// for this schedule's step count): the same latents, noise and steps as
    /// [`dmd_denoise`] around [`Self::forward`], with `x0` computed in f32
    /// on the device instead of f64 on the host.
    pub fn denoise_on_device(
        &self,
        sched: &DmdSchedule,
        seed: u64,
        latents: &[f32],
    ) -> Result<Vec<f32>> {
        let (exe, steps) = self
            .dmd
            .as_ref()
            .ok_or_else(|| WanTpuError::Input("compile_dmd before denoise_on_device".into()))?;
        if *steps != sched.num_steps() {
            return Err(WanTpuError::Input(format!(
                "the DMD program runs {steps} steps, the schedule has {}",
                sched.num_steps()
            )));
        }
        let text = self
            .text
            .as_ref()
            .ok_or_else(|| WanTpuError::Input("set_text before denoise_on_device".into()))?;
        let tables = dmd_tables(&self.program, sched, seed, latents)?;
        let bufs = tables
            .iter()
            .map(|a| a.upload(&self.client, &self.device))
            .collect::<Result<Vec<_>>>()?;
        let [x, e, tf, s, sn] = &bufs[..] else {
            unreachable!("five DMD tables")
        };
        let mut ins: Vec<&Buffer> = vec![x, e, tf, s, sn, text, &self.rope.0, &self.rope.1];
        ins.extend(self.vsa_idx.iter());
        ins.extend(self.weights.iter());
        let out = exe.execute(&ins)?;
        let z = out
            .first()
            .ok_or_else(|| WanTpuError::Input("program returned nothing".into()))?;
        Ok(z.to_host_f32()?)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Upload the (padded) text conditioning used by later forwards.
    pub fn set_text(&mut self, text_padded: &[f32]) -> Result<()> {
        let dims = [
            self.program.text_len as i64,
            self.program.arch.text_dim as i64,
        ];
        self.text = Some(self.client.upload_f32(text_padded, &dims, &self.device)?);
        Ok(())
    }

    /// One forward: the velocity `[C_out, F, H, W]` for `latent` at timestep
    /// `t`.
    pub fn forward(&self, latent: &[f32], t: f32) -> Result<Vec<f32>> {
        let text = self
            .text
            .as_ref()
            .ok_or_else(|| WanTpuError::Input("set_text before forward".into()))?;
        let ld = self.program.latent_dims().map(|v| v as i64);
        let x = self.client.upload_f32(latent, &ld, &self.device)?;
        let tf = wan_dit::timestep_freqs(t, self.program.arch.freq_dim);
        let tf = self
            .client
            .upload_f32(&tf, &[tf.len() as i64], &self.device)?;
        let mut ins: Vec<&Buffer> = vec![&x, &tf, text, &self.rope.0, &self.rope.1];
        ins.extend(self.vsa_idx.iter());
        ins.extend(self.weights.iter());
        let out = self.exe.execute(&ins)?;
        let v = out
            .first()
            .ok_or_else(|| WanTpuError::Input("program returned nothing".into()))?;
        Ok(v.to_host_f32()?)
    }
}

/// `StdRng(seed)` + `StandardNormal`, as fastvideo-cudarc's
/// `WanPipeline::initial_latents`: the TPU and CUDA paths start from the same
/// latents for a seed.
pub fn initial_latents(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| rng.sample::<f32, _>(StandardNormal))
        .collect()
}

/// fastvideo-cudarc's `dmd_noise`: independent seeded noise per DMD step.
pub fn dmd_noise(seed: u64, step: usize, n: usize) -> Vec<f32> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(
        seed ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(step as u64 + 1)),
    );
    (0..n)
        .map(|_| rng.sample::<f32, _>(StandardNormal))
        .collect()
}

/// FastWan's DMD sampler around any velocity function (the host step of
/// [`DmdSchedule::step`], the noise of fastvideo-cudarc's `dmd_denoise`).
/// `on_step(i, t, latents)` runs after each step.
pub fn dmd_denoise(
    sched: &DmdSchedule,
    seed: u64,
    mut latents: Vec<f32>,
    mut velocity: impl FnMut(&[f32], f32) -> Result<Vec<f32>>,
    mut on_step: impl FnMut(usize, f32, &[f32]),
) -> Result<Vec<f32>> {
    for (i, &t) in sched.train_timesteps.iter().enumerate() {
        let t = t as f32;
        let v = velocity(&latents, t)?;
        let noise = (!sched.is_last(i)).then(|| dmd_noise(seed, i, latents.len()));
        latents = sched
            .step(i, &latents, &v, noise.as_deref())
            .map_err(WanTpuError::Input)?;
        on_step(i, t, &latents);
    }
    Ok(latents)
}

/// The Wan architecture from a Diffusers `transformer/config.json`
/// (`WanTransformer3DModel`), refusing what the TPU program does not build
/// (image conditioning, `cross_attn_norm = false`, another `qk_norm`).
/// `text_len` is not in the config: Wan's 512 is kept.
pub fn arch_from_config_json(text: &str) -> Result<fastvideo_models::wan::WanVideoArchConfig> {
    let bad = |m: String| WanTpuError::Input(format!("transformer config: {m}"));
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| bad(e.to_string()))?;
    let mut a = fastvideo_models::wan::WanVideoArchConfig::wan_t2v_1_3b();
    let get = |k: &str| -> Result<Option<usize>> {
        match v.get(k) {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(x) => x
                .as_u64()
                .map(|n| Some(n as usize))
                .ok_or_else(|| bad(format!("{k} is not an integer"))),
        }
    };
    if let Some(n) = get("num_attention_heads")? {
        a.num_attention_heads = n;
    }
    if let Some(n) = get("attention_head_dim")? {
        a.attention_head_dim = n;
    }
    if let Some(n) = get("in_channels")? {
        a.in_channels = n;
    }
    if let Some(n) = get("out_channels")? {
        a.out_channels = n;
    }
    if let Some(n) = get("text_dim")? {
        a.text_dim = n;
    }
    if let Some(n) = get("freq_dim")? {
        a.freq_dim = n;
    }
    if let Some(n) = get("ffn_dim")? {
        a.ffn_dim = n;
    }
    if let Some(n) = get("num_layers")? {
        a.num_layers = n;
    }
    if let Some(n) = get("rope_max_seq_len")? {
        a.rope_max_seq_len = n;
    }
    if let Some(e) = v.get("eps").and_then(|x| x.as_f64()) {
        a.eps = e as f32;
    }
    if let Some(p) = v.get("patch_size").and_then(|x| x.as_array()) {
        let p: Vec<usize> = p
            .iter()
            .filter_map(|x| x.as_u64())
            .map(|x| x as usize)
            .collect();
        if p.len() != 3 {
            return Err(bad(format!("patch_size {p:?}")));
        }
        a.patch_size = [p[0], p[1], p[2]];
    }
    if get("image_dim")?.is_some() || get("added_kv_proj_dim")?.is_some() {
        return Err(bad("image conditioning is not supported on TPU yet".into()));
    }
    if v.get("cross_attn_norm").and_then(|x| x.as_bool()) == Some(false) {
        return Err(bad("cross_attn_norm = false is not supported".into()));
    }
    match v.get("qk_norm").and_then(|x| x.as_str()) {
        None | Some("rms_norm_across_heads") => {}
        Some(other) => return Err(bad(format!("qk_norm {other} is not supported"))),
    }
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastvideo_models::wan::WanVideoArchConfig;

    #[test]
    fn arch_from_the_1_3b_config() {
        let text = include_str!(
            "../../fastvideo-cudarc/src/wan/manifests/wan21_t2v_1_3b_transformer.json"
        );
        let v: serde_json::Value = serde_json::from_str(text).unwrap();
        let a = arch_from_config_json(&v["config"].to_string()).unwrap();
        assert_eq!(a, WanVideoArchConfig::wan_t2v_1_3b());
        assert!(arch_from_config_json(r#"{"image_dim": 1280}"#).is_err());
        assert!(arch_from_config_json(r#"{"qk_norm": "rms_norm"}"#).is_err());
    }

    #[test]
    fn text_is_zero_padded() {
        let p = DitProgram::reference(WanVideoArchConfig::tiny(), 2, 4, 4);
        let td = p.arch.text_dim;
        let v = pad_text(&[1, 3, td], &vec![1.0; 3 * td], &p).unwrap();
        assert_eq!(v.len(), p.text_len * td);
        assert!(v[..3 * td].iter().all(|&x| x == 1.0));
        assert!(v[3 * td..].iter().all(|&x| x == 0.0));
        assert!(pad_text(&[3, td + 1], &vec![0.0; 3 * (td + 1)], &p).is_err());
    }

    #[test]
    fn dmd_runs_the_schedule() {
        let sched = DmdSchedule::fast_wan_1_3b();
        let n = 8;
        let mut ts = Vec::new();
        let out = dmd_denoise(
            &sched,
            7,
            initial_latents(7, n),
            |x, _| Ok(vec![0.0; x.len()]),
            |_, t, _| ts.push(t),
        )
        .unwrap();
        assert_eq!(ts, vec![1000.0, 757.0, 522.0]);
        // zero velocity: x0 = x, re-noised twice, the last step keeps x0,
        // which is the second re-noise of the previous step.
        let s = sched.sigmas[2] as f32;
        let x1: Vec<f32> = {
            let s1 = sched.sigmas[1] as f32;
            initial_latents(7, n)
                .iter()
                .zip(dmd_noise(7, 0, n))
                .map(|(x, e)| (1.0 - s1) * x + s1 * e)
                .collect()
        };
        let want: Vec<f32> = x1
            .iter()
            .zip(dmd_noise(7, 1, n))
            .map(|(x, e)| (1.0 - s) * x + s * e)
            .collect();
        assert_eq!(out, want);
    }
}
