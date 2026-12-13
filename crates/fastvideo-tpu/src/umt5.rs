//! The UMT5 encoder (Wan's `text_encoder/`, transformers' `UMT5EncoderModel`)
//! as one StableHLO program, and its host side.
//!
//! The program takes the embedded tokens: the `[vocab, d_model]` table
//! (256k × 4096 for UMT5-XXL) stays on the host, as on the CUDA path, and
//! [`Umt5Tpu::encode`] gathers the rows it needs. Its length is fixed
//! (`seq`, Wan's `text_len` 512), so every prompt runs the same compiled
//! program: padding keys are masked out (transformers' `finfo(f32).min` added
//! to the scores) and the rows past the prompt are zeroed afterwards, which is
//! what `WanPipeline` does to the encoder output (`u[:v]`, then zero padding).
//! A padded run equals the CUDA path's unpadded one on the prompt rows.
//!
//! Each layer has its own relative position bias (UMT5, unlike T5, gives
//! every layer a table): the program gets the bucket of every (query, key)
//! pair as a one-hot `[seq², buckets]` matrix, built once on the host, and
//! multiplies it by the layer's `[buckets, heads]` table at HIGHEST precision,
//! which reproduces the lookup exactly. T5 attention does not scale the
//! scores.

use crate::compile_options;
use crate::pjrt::{Buffer, Client, Device, Executable};
use crate::shlo::{module, Body, Elem, Func, Precision, Ty, Val};
use crate::wan::{HostArray, HostData, Result, WanTpuError};
use crate::wan_dit::WeightSpec;
use crate::weights::SafetensorsDir;
use fastvideo_models::wan::Umt5Config;
use std::path::Path;

/// transformers' mask value: `torch.finfo(torch.float32).min`.
pub const MASK_VALUE: f32 = f32::MIN;

/// What to compile: the encoder at a fixed sequence length.
#[derive(Debug, Clone)]
pub struct Umt5Program {
    pub cfg: Umt5Config,
    pub seq: usize,
    /// Element type of the linear weights (norms and bias tables are f32).
    pub weight_elem: Elem,
    pub precision: Precision,
}

/// Non-weight parameters before the weights: hidden `[seq, d]`, bucket
/// one-hot `[seq², buckets]`, key mask `[seq]`.
pub const DATA_PARAMS: usize = 3;

/// Weights per encoder layer.
const LAYER_WEIGHTS: usize = 10;

impl Umt5Program {
    /// f32 weights at HIGHEST precision: the parity configuration.
    pub fn reference(cfg: Umt5Config, seq: usize) -> Self {
        Self {
            cfg,
            seq,
            weight_elem: Elem::F32,
            precision: Precision::Highest,
        }
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.seq == 0 {
            return Err("UMT5 sequence length 0".into());
        }
        if self.cfg.relative_attention_num_buckets < 4 {
            return Err("UMT5 needs at least 4 relative-position buckets".into());
        }
        Ok(())
    }
}

/// The weights the program takes after its data parameters, in order, under
/// transformers' names.
pub fn weight_specs(c: &Umt5Config) -> Vec<WeightSpec> {
    let d = c.d_model as i64;
    let inner = (c.num_heads * c.d_kv) as i64;
    let ff = c.d_ff as i64;
    let w = |name: String, dims: &[i64], matmul: bool| WeightSpec {
        name,
        dims: dims.to_vec(),
        matmul,
    };
    let mut v = Vec::new();
    for i in 0..c.num_layers {
        let p = format!("encoder.block.{i}.layer");
        v.push(w(format!("{p}.0.layer_norm.weight"), &[d], false));
        for n in ["q", "k", "v"] {
            v.push(w(
                format!("{p}.0.SelfAttention.{n}.weight"),
                &[inner, d],
                true,
            ));
        }
        v.push(w(
            format!("{p}.0.SelfAttention.o.weight"),
            &[d, inner],
            true,
        ));
        v.push(w(
            format!("{p}.0.SelfAttention.relative_attention_bias.weight"),
            &[c.relative_attention_num_buckets as i64, c.num_heads as i64],
            false,
        ));
        v.push(w(format!("{p}.1.layer_norm.weight"), &[d], false));
        v.push(w(
            format!("{p}.1.DenseReluDense.wi_0.weight"),
            &[ff, d],
            true,
        ));
        v.push(w(
            format!("{p}.1.DenseReluDense.wi_1.weight"),
            &[ff, d],
            true,
        ));
        v.push(w(format!("{p}.1.DenseReluDense.wo.weight"), &[d, ff], true));
    }
    v.push(w("encoder.final_layer_norm.weight".into(), &[d], false));
    v
}

// ---- graph ------------------------------------------------------------------

struct Ctx {
    elem: Elem,
    precision: Precision,
    eps: f32,
}

impl Ctx {
    /// `x @ wᵀ` for `x [N, in]`, `w [out, in]`: f32 result.
    fn linear(&self, b: &mut Body, x: &Val, w: &Val) -> Val {
        let xin = b.convert(x, w.elem());
        b.dot_general(&xin, w, &[], &[], &[1], &[1], Elem::F32, self.precision)
    }

    /// `T5LayerNorm`: RMS over the last axis (no mean, no bias), then weight.
    fn t5_norm(&self, b: &mut Body, x: &Val, w: &Val) -> Val {
        let [n, d] = [x.dims()[0], x.dims()[1]];
        let sq = b.mul(x, x);
        let s = b.reduce_sum(&sq, &[1]);
        let ms = b.scale(&s, 1.0 / d as f32);
        let me = b.add_scalar(&ms, self.eps);
        let r = b.rsqrt(&me);
        let r = b.broadcast_in_dim(&r, &[n, d], &[0]);
        let y = b.mul(x, &r);
        let wb = b.broadcast_in_dim(w, &[n, d], &[1]);
        b.mul(&y, &wb)
    }

    /// transformers' `gelu_new` (the tanh approximation).
    fn gelu_new(b: &mut Body, x: &Val) -> Val {
        let x2 = b.mul(x, x);
        let x3 = b.mul(&x2, x);
        let k = b.scale(&x3, 0.044715);
        let inner = b.add(x, &k);
        let inner = b.scale(&inner, (2.0f64 / std::f64::consts::PI).sqrt() as f32);
        let t = b.tanh(&inner);
        let t1 = b.add_scalar(&t, 1.0);
        let hx = b.scale(x, 0.5);
        b.mul(&hx, &t1)
    }
}

fn layer_function(p: &Umt5Program) -> String {
    let c = &p.cfg;
    let s = p.seq as i64;
    let d = c.d_model as i64;
    let h = c.num_heads as i64;
    let dk = c.d_kv as i64;
    let nb = c.relative_attention_num_buckets as i64;
    let ctx = Ctx {
        elem: p.weight_elem,
        precision: p.precision,
        eps: c.eps as f32,
    };
    let mut f = Func::new("umt5_layer", false);
    let x = f.param(Ty::f32(&[s, d]));
    let onehot = f.param(Ty::f32(&[s * s, nb]));
    let mask = f.param(Ty::f32(&[s]));
    let w: Vec<Val> = weight_specs(c)[..LAYER_WEIGHTS]
        .iter()
        .map(|ws| {
            let elem = if ws.matmul { p.weight_elem } else { Elem::F32 };
            f.param(Ty::new(elem, &ws.dims))
        })
        .collect();
    let b = &mut f.body;
    // w: [ln1, q, k, v, o, rel_bias, ln2, wi_0, wi_1, wo]

    // self-attention
    let n = ctx.t5_norm(b, &x, &w[0]);
    let q = ctx.linear(b, &n, &w[1]);
    let k = ctx.linear(b, &n, &w[2]);
    let v = ctx.linear(b, &n, &w[3]);
    let heads = |b: &mut Body, t: &Val| {
        let t = b.reshape(t, &[s, h, dk]);
        let t = b.transpose(&t, &[1, 0, 2]);
        b.convert(&t, ctx.elem)
    };
    let (q, k, v) = (heads(b, &q), heads(b, &k), heads(b, &v));
    let scores = b.dot_general(&q, &k, &[0], &[0], &[2], &[2], Elem::F32, ctx.precision);
    // position bias [H, S, S]: the bucket lookup as an exact one-hot product
    let bias = b.dot_general(
        &onehot,
        &w[5],
        &[],
        &[],
        &[1],
        &[0],
        Elem::F32,
        Precision::Highest,
    );
    let bias = b.reshape(&bias, &[s, s, h]);
    let bias = b.transpose(&bias, &[2, 0, 1]);
    let m = b.broadcast_in_dim(&mask, &[h, s, s], &[2]);
    let scores = b.add(&scores, &bias);
    let scores = b.add(&scores, &m);
    let mx = b.reduce_max(&scores, &[2]);
    let mx = b.broadcast_in_dim(&mx, &[h, s, s], &[0, 1]);
    let e = b.sub(&scores, &mx);
    let e = b.exp(&e);
    let z = b.reduce_sum(&e, &[2]);
    let z = b.broadcast_in_dim(&z, &[h, s, s], &[0, 1]);
    let pr = b.div(&e, &z);
    let pr = b.convert(&pr, ctx.elem);
    let o = b.dot_general(&pr, &v, &[0], &[0], &[2], &[1], Elem::F32, ctx.precision);
    let o = b.transpose(&o, &[1, 0, 2]);
    let o = b.reshape(&o, &[s, h * dk]);
    let o = ctx.linear(b, &o, &w[4]);
    let x = b.add(&x, &o);

    // gated-gelu feed-forward
    let n = ctx.t5_norm(b, &x, &w[6]);
    let g = ctx.linear(b, &n, &w[7]);
    let g = Ctx::gelu_new(b, &g);
    let lin = ctx.linear(b, &n, &w[8]);
    let hdn = b.mul(&g, &lin);
    let ff = ctx.linear(b, &hdn, &w[9]);
    let x = b.add(&x, &ff);
    f.finish(&[&x])
}

/// The whole module (`main` + `umt5_layer`).
pub fn build(p: &Umt5Program) -> std::result::Result<String, String> {
    p.validate()?;
    let c = &p.cfg;
    let s = p.seq as i64;
    let d = c.d_model as i64;
    let nb = c.relative_attention_num_buckets as i64;
    let ctx = Ctx {
        elem: p.weight_elem,
        precision: p.precision,
        eps: c.eps as f32,
    };
    let mut f = Func::new("main", true);
    let hidden = f.param(Ty::f32(&[s, d]));
    let onehot = f.param(Ty::f32(&[s * s, nb]));
    let mask = f.param(Ty::f32(&[s]));
    assert_eq!(f.num_params(), DATA_PARAMS);
    let specs = weight_specs(c);
    let w: Vec<Val> = specs
        .iter()
        .map(|ws| {
            let elem = if ws.matmul { p.weight_elem } else { Elem::F32 };
            f.param(Ty::new(elem, &ws.dims))
        })
        .collect();
    let b = &mut f.body;
    let mut x = hidden;
    for i in 0..c.num_layers {
        let base = i * LAYER_WEIGHTS;
        let mut ins: Vec<&Val> = vec![&x, &onehot, &mask];
        ins.extend(w[base..base + LAYER_WEIGHTS].iter());
        x = b.call("umt5_layer", &ins, Ty::f32(&[s, d]));
    }
    let last = c.num_layers * LAYER_WEIGHTS;
    assert_eq!(w.len(), last + 1);
    let out = ctx.t5_norm(b, &x, &w[last]);
    let main = f.finish(&[&out]);
    Ok(module("umt5", &[main, layer_function(p)]))
}

// ---- host-side inputs -------------------------------------------------------

/// transformers' `UMT5Attention._relative_position_bucket` for an encoder
/// (bidirectional), with its f32 arithmetic: `[seq, seq]`, query-major.
pub fn relative_buckets(seq: usize, num_buckets: usize, max_distance: usize) -> Vec<u32> {
    let half = (num_buckets / 2) as i64;
    let max_exact = half / 2;
    // torch: log(rp.float() / max_exact) / math.log(max_distance / max_exact)
    // * (half - max_exact), all f32 (the python float scalar cast to f32).
    let denom = ((max_distance as f64) / (max_exact as f64)).ln() as f32;
    let span = (half - max_exact) as f32;
    let mut out = vec![0u32; seq * seq];
    for i in 0..seq as i64 {
        for j in 0..seq as i64 {
            let rel = j - i;
            let mut bucket = if rel > 0 { half } else { 0 };
            let rp = rel.abs();
            bucket += if rp < max_exact {
                rp
            } else {
                let r = (rp as f32 / max_exact as f32).ln() / denom * span;
                (max_exact + r as i64).min(half - 1)
            };
            out[(i * seq as i64 + j) as usize] = bucket as u32;
        }
    }
    out
}

/// One-hot of [`relative_buckets`]: `[seq², num_buckets]` f32.
pub fn bucket_onehot(seq: usize, num_buckets: usize, max_distance: usize) -> Vec<f32> {
    let buckets = relative_buckets(seq, num_buckets, max_distance);
    let mut v = vec![0.0f32; seq * seq * num_buckets];
    for (r, &bk) in buckets.iter().enumerate() {
        v[r * num_buckets + bk as usize] = 1.0;
    }
    v
}

/// The additive key mask for a prompt of `len` tokens padded to `seq`.
pub fn key_mask(len: usize, seq: usize) -> Vec<f32> {
    (0..seq)
        .map(|j| if j < len { 0.0 } else { MASK_VALUE })
        .collect()
}

/// `config.json` of a transformers UMT5 / T5 encoder: the fields the program
/// reads, over the XXL preset. Refuses anything that is not UMT5's gated-GELU
/// encoder.
pub fn config_from_json(text: &str) -> Result<Umt5Config> {
    let j: serde_json::Value =
        serde_json::from_str(text).map_err(|e| WanTpuError::Input(format!("config.json: {e}")))?;
    let mut c = Umt5Config::xxl();
    let get = |k: &str| j.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
    if let Some(v) = get("vocab_size") {
        c.vocab_size = v;
    }
    if let Some(v) = get("d_model") {
        c.d_model = v;
    }
    if let Some(v) = get("d_kv") {
        c.d_kv = v;
    }
    if let Some(v) = get("d_ff") {
        c.d_ff = v;
    }
    if let Some(v) = get("num_heads") {
        c.num_heads = v;
    }
    if let Some(v) = get("num_layers") {
        c.num_layers = v;
    }
    if let Some(v) = get("relative_attention_num_buckets") {
        c.relative_attention_num_buckets = v;
    }
    if let Some(v) = get("relative_attention_max_distance") {
        c.relative_attention_max_distance = v;
    }
    if let Some(v) = j.get("layer_norm_epsilon").and_then(|v| v.as_f64()) {
        c.eps = v;
    }
    if let Some(ff) = j.get("feed_forward_proj").and_then(|v| v.as_str()) {
        if ff != "gated-gelu" {
            return Err(WanTpuError::Input(format!(
                "text encoder feed_forward_proj {ff:?}: only UMT5's gated-gelu is supported"
            )));
        }
    }
    if let Some(m) = j.get("model_type").and_then(|v| v.as_str()) {
        if m != "umt5" {
            return Err(WanTpuError::Input(format!(
                "text encoder model_type {m:?}: want umt5 (T5 shares only the first layer's bias)"
            )));
        }
    }
    Ok(c)
}

/// Read every weight of `program` from a `text_encoder/` directory.
pub fn load_weights(dir: &Path, program: &Umt5Program) -> Result<Vec<HostArray>> {
    let st = SafetensorsDir::open(dir)?;
    weight_specs(&program.cfg)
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

/// The embedding table's key: transformers ties `encoder.embed_tokens` to
/// `shared`, and checkpoints store either.
pub fn embed_key(st: &SafetensorsDir) -> &'static str {
    if st.contains("encoder.embed_tokens.weight") {
        "encoder.embed_tokens.weight"
    } else {
        "shared.weight"
    }
}

/// Token ids `[len]` (`len ≤ seq`) embedded and zero-padded: `[seq, d]`.
pub fn embed(st: &SafetensorsDir, cfg: &Umt5Config, ids: &[u32], seq: usize) -> Result<Vec<f32>> {
    if ids.is_empty() || ids.len() > seq {
        return Err(WanTpuError::Input(format!(
            "{} tokens for a {seq}-token encoder",
            ids.len()
        )));
    }
    let mut h = st.rows_f32(embed_key(st), cfg.d_model, ids)?;
    h.resize(seq * cfg.d_model, 0.0);
    Ok(h)
}

/// The data arguments of one encode, for [`export`]-style run directories.
pub fn data_args(program: &Umt5Program, hidden: Vec<f32>, len: usize) -> Vec<HostArray> {
    let c = &program.cfg;
    let s = program.seq;
    let nb = c.relative_attention_num_buckets;
    vec![
        HostArray {
            name: "hidden".into(),
            dims: vec![s, c.d_model],
            data: HostData::F32(hidden),
        },
        HostArray {
            name: "bucket_onehot".into(),
            dims: vec![s * s, nb],
            data: HostData::F32(bucket_onehot(s, nb, c.relative_attention_max_distance)),
        },
        HostArray {
            name: "key_mask".into(),
            dims: vec![s],
            data: HostData::F32(key_mask(len, s)),
        },
    ]
}

/// Zero the rows from `len` on of `[seq, d]` (`WanPipeline`'s padding).
pub fn zero_tail(out: &mut [f32], len: usize, d: usize) {
    for v in &mut out[len * d..] {
        *v = 0.0;
    }
}

/// The UMT5 encoder compiled and resident on one PJRT device; the embedding
/// table stays mapped on the host.
pub struct Umt5Tpu {
    pub program: Umt5Program,
    client: Client,
    device: Device,
    exe: Executable,
    weights: Vec<Buffer>,
    onehot: Buffer,
    table: SafetensorsDir,
    pub compile_s: f64,
}

impl Umt5Tpu {
    /// Compile, upload the weights of `dir` (a `text_encoder/` tree) to the
    /// client's first device, and map its embedding table.
    pub fn new(client: &Client, program: Umt5Program, dir: &Path) -> Result<Self> {
        let device = client
            .devices()?
            .into_iter()
            .next()
            .ok_or_else(|| WanTpuError::Input("the PJRT client has no devices".into()))?;
        let mlir = build(&program).map_err(WanTpuError::Input)?;
        let t0 = std::time::Instant::now();
        let exe = client.compile(&mlir, &compile_options::single_device())?;
        let compile_s = t0.elapsed().as_secs_f64();
        // Upload layer by layer so the host never holds every weight twice.
        let st = SafetensorsDir::open(dir)?;
        let mut weights = Vec::new();
        for WeightSpec { name, dims, matmul } in weight_specs(&program.cfg) {
            let dims_u: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
            weights.push(if matmul && program.weight_elem == Elem::Bf16 {
                client.upload_bf16(&st.bf16(&name, &dims_u)?, &dims, &device)?
            } else {
                client.upload_f32(&st.f32(&name, &dims_u)?, &dims, &device)?
            });
        }
        let c = &program.cfg;
        let (s, nb) = (program.seq, c.relative_attention_num_buckets);
        let onehot = client.upload_f32(
            &bucket_onehot(s, nb, c.relative_attention_max_distance),
            &[(s * s) as i64, nb as i64],
            &device,
        )?;
        Ok(Self {
            program,
            client: client.clone(),
            device,
            exe,
            weights,
            onehot,
            table: st,
            compile_s,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Encode token ids (at most `seq`): `[seq, d_model]` with the rows past
    /// the prompt zeroed, ready for the DiT's text input.
    pub fn encode(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let c = &self.program.cfg;
        let s = self.program.seq;
        let hidden = embed(&self.table, c, ids, s)?;
        let h = self
            .client
            .upload_f32(&hidden, &[s as i64, c.d_model as i64], &self.device)?;
        let m = self
            .client
            .upload_f32(&key_mask(ids.len(), s), &[s as i64], &self.device)?;
        let mut ins: Vec<&Buffer> = vec![&h, &self.onehot, &m];
        ins.extend(self.weights.iter());
        let out = self.exe.execute(&ins)?;
        let mut v = out
            .first()
            .ok_or_else(|| WanTpuError::Input("program returned nothing".into()))?
            .to_host_f32()?;
        zero_tail(&mut v, ids.len(), c.d_model);
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_program_builds() {
        let p = Umt5Program::reference(Umt5Config::tiny(), 12);
        let text = build(&p).unwrap();
        assert!(text.contains("func.func private @umt5_layer"));
        assert_eq!(text.matches("func.call @umt5_layer").count(), 1);
    }

    #[test]
    fn xxl_specs_count_and_size() {
        let c = Umt5Config::xxl();
        let specs = weight_specs(&c);
        assert_eq!(specs.len(), 24 * LAYER_WEIGHTS + 1);
        let n: i64 = specs.iter().map(|s| s.dims.iter().product::<i64>()).sum();
        // 4.63e9 parameters (9.26 GB in bf16) without the 1.05e9 embedding table.
        assert!((4_600_000_000..4_700_000_000).contains(&n), "{n}");
    }

    /// The cudarc path's buckets (f64 log) and HF's f32 log agree for UMT5's
    /// settings at every distance up to Wan's 512 tokens.
    #[test]
    fn buckets_match_the_hf_rule() {
        let b = relative_buckets(512, 32, 128);
        // relative = j − i: keys after the query take the upper half.
        assert_eq!(b[0], 0); // (0, 0)
        assert_eq!(b[1], 16 + 1); // key one after
        assert_eq!(b[512], 1); // key one before
        assert_eq!(b[7], 16 + 7);
        assert_eq!(b[8], 16 + 8); // first log bucket
        assert_eq!(b[16], 16 + 10); // 8 + floor(log(2)/log(16)·8) = 8 + 2
        assert_eq!(b[127], 16 + 15);
        assert_eq!(b[511], 16 + 15);
        assert_eq!(b[511 * 512], 15);
        assert!(b.iter().all(|&x| x < 32));
    }

    #[test]
    fn onehot_rows_sum_to_one() {
        let v = bucket_onehot(9, 8, 16);
        for r in v.chunks(8) {
            assert_eq!(r.iter().sum::<f32>(), 1.0);
        }
    }

    #[test]
    fn config_refuses_t5() {
        let t5 = r#"{"model_type": "t5", "feed_forward_proj": "gated-gelu"}"#;
        assert!(config_from_json(t5).is_err());
        let relu = r#"{"model_type": "umt5", "feed_forward_proj": "relu"}"#;
        assert!(config_from_json(relu).is_err());
        let ok = r#"{"model_type": "umt5", "d_model": 16, "num_layers": 2}"#;
        let c = config_from_json(ok).unwrap();
        assert_eq!((c.d_model, c.num_layers, c.d_ff), (16, 2, 10240));
    }
}
