//! madebyollin's TAEHV decoder for the Wan 2.1 latent space (`taew2_1`) as
//! one StableHLO program: latents in, 8-bit RGB frames out.
//!
//! The network is fastvideo-cudarc's `rt/taehv_ref.rs` transcription of
//! `taehv.py` (`decoder_raw` + `decode`, the Wan trim): `tanh(z / 3) · 3`,
//! a 3×3 conv to 256 channels, three stages of three MemBlocks (each
//! `relu(conv(conv(conv(cat(x, past)))) + x)`, `past` its own input one
//! frame earlier), a nearest ×2 upsample, a TGrow (1×1 conv, channel blocks
//! become frames: ×1, ×2, ×2) and a 3×3 conv down to the next width; then
//! ReLU and a 3×3 conv to RGB. `4T` frames come out of `T` latent frames;
//! the first three are the decoder's priming frames and are dropped.
//!
//! The program walks the clip in chunks of `chunk` latent frames inside a
//! `while` loop, carrying each MemBlock's last input frame into the next
//! chunk (zeros before the first), which is exactly the parallel decode
//! (the reference's sequential path does the same with its `memory[i]`).
//!
//! `main(z [16, T, h, w] f32, weights...)` → `[4T − 3, 8h, 8w, 3]` u8
//! (`round(clamp(x, 0, 1) · 255)`, interleaved RGB for an encoder), or with
//! [`TaeProgram::out_u8`] off `[4T − 3, 3, 8h, 8w]` f32 in `[0, 1]`.
//! Weights are [`weight_specs`] in order; convs run on the weights' element
//! type with f32 accumulation, activations are f32 between them.

use crate::shlo::{module, Body, Elem, Func, Precision, Ty, Val};

/// Latent channels of `taew2_1`.
pub const LATENT_CHANNELS: usize = 16;
/// Decoder widths (`n_f`).
pub const WIDTHS: [usize; 4] = [256, 128, 64, 64];
/// TGrow strides per stage (`decoder_time_upscale = (False, True, True)`).
pub const TIME_UPSCALE: [usize; 3] = [1, 2, 2];
/// Priming frames the decoder emits first (`t_upscale − 1`).
pub const TRIM: usize = 3;

/// Shapes and numerics of one compiled decode.
#[derive(Debug, Clone)]
pub struct TaeProgram {
    /// Latent frames, height, width.
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    /// Latent frames per loop iteration (must divide `frames`).
    pub chunk: usize,
    pub weight_elem: Elem,
    pub precision: Precision,
    /// u8 RGB frames (else f32 `[0, 1]`, channel-major).
    pub out_u8: bool,
}

impl TaeProgram {
    pub fn new(frames: usize, height: usize, width: usize) -> Self {
        Self {
            frames,
            height,
            width,
            chunk: largest_divisor_at_most(frames, 3),
            weight_elem: Elem::Bf16,
            precision: Precision::Default,
            out_u8: true,
        }
    }

    /// Video frames out: `4T − 3`.
    pub fn video_frames(&self) -> usize {
        4 * self.frames - TRIM
    }

    pub fn output_dims(&self) -> Vec<usize> {
        let (t, h, w) = (self.video_frames(), 8 * self.height, 8 * self.width);
        if self.out_u8 {
            vec![t, h, w, 3]
        } else {
            vec![t, 3, h, w]
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.frames == 0 || self.height == 0 || self.width == 0 {
            return Err("empty latent".into());
        }
        if self.chunk == 0 || !self.frames.is_multiple_of(self.chunk) {
            return Err(format!(
                "chunk {} does not divide {} latent frames",
                self.chunk, self.frames
            ));
        }
        Ok(())
    }
}

/// The largest divisor of `n` that is at most `want`.
pub fn largest_divisor_at_most(n: usize, want: usize) -> usize {
    (1..=want.clamp(1, n.max(1)))
        .rev()
        .find(|d| n.is_multiple_of(*d))
        .unwrap_or(1)
}

/// One weight: key, shape, and whether it is a conv kernel (stored in the
/// program's weight type; biases are f32).
#[derive(Debug, Clone, PartialEq)]
pub struct WeightSpec {
    pub name: String,
    pub dims: Vec<usize>,
    pub kernel: bool,
}

fn conv_specs(v: &mut Vec<WeightSpec>, key: &str, o: usize, i: usize, k: usize, bias: bool) {
    v.push(WeightSpec {
        name: format!("{key}.weight"),
        dims: vec![o, i, k, k],
        kernel: true,
    });
    if bias {
        v.push(WeightSpec {
            name: format!("{key}.bias"),
            dims: vec![o],
            kernel: false,
        });
    }
}

/// The decoder's weights in parameter order (`taew2_1.safetensors` keys).
pub fn weight_specs() -> Vec<WeightSpec> {
    let mut v = Vec::new();
    conv_specs(&mut v, "decoder.1", WIDTHS[0], LATENT_CHANNELS, 3, true);
    for s in 0..3 {
        let base = 3 + 6 * s;
        let n = WIDTHS[s];
        for i in base..base + 3 {
            conv_specs(&mut v, &format!("decoder.{i}.conv.0"), n, 2 * n, 3, true);
            conv_specs(&mut v, &format!("decoder.{i}.conv.2"), n, n, 3, true);
            conv_specs(&mut v, &format!("decoder.{i}.conv.4"), n, n, 3, true);
        }
        let t = TIME_UPSCALE[s];
        conv_specs(
            &mut v,
            &format!("decoder.{}.conv", base + 4),
            n * t,
            n,
            1,
            false,
        );
        conv_specs(
            &mut v,
            &format!("decoder.{}", base + 5),
            WIDTHS[s + 1],
            n,
            3,
            false,
        );
    }
    conv_specs(&mut v, "decoder.22", 3, WIDTHS[3], 3, true);
    v
}

struct Conv<'a> {
    elem: Elem,
    precision: Precision,
    w: &'a [Val],
    next: usize,
}

impl Conv<'_> {
    /// The next conv in [`weight_specs`] order on `x [N, C, H, W]` (f32 in
    /// and out), with its bias when it has one.
    fn apply(&mut self, b: &mut Body, x: &Val, bias: bool) -> Val {
        let w = &self.w[self.next];
        self.next += 1;
        let k = w.dims()[2];
        let xin = b.convert(x, self.elem);
        let y = b.conv2d(&xin, w, k / 2, Elem::F32, self.precision);
        if !bias {
            return y;
        }
        let bv = &self.w[self.next];
        self.next += 1;
        let dims = y.dims().to_vec();
        let bb = b.broadcast_in_dim(bv, &dims, &[1]);
        b.add(&y, &bb)
    }
}

fn relu(b: &mut Body, x: &Val) -> Val {
    let z = b.splat(0.0, x.dims());
    b.max(x, &z)
}

/// The module text.
pub fn build(p: &TaeProgram) -> Result<String, String> {
    p.validate()?;
    let (t, h, w, c) = (
        p.frames as i64,
        p.height as i64,
        p.width as i64,
        p.chunk as i64,
    );
    let lc = LATENT_CHANNELS as i64;
    let specs = weight_specs();
    let mut f = Func::new("main", true);
    let z = f.param(Ty::f32(&[lc, t, h, w]));
    let weights: Vec<Val> = specs
        .iter()
        .map(|s| {
            let dims: Vec<i64> = s.dims.iter().map(|&d| d as i64).collect();
            let elem = if s.kernel { p.weight_elem } else { Elem::F32 };
            f.param(Ty::new(elem, &dims))
        })
        .collect();
    let b = &mut f.body;

    // MemBlock carries: one frame of each block's input, per stage size
    let mut carry_dims = Vec::new();
    let (mut sh, mut sw) = (h, w);
    for &c in &WIDTHS[..3] {
        for _ in 0..3 {
            carry_dims.push([1, c as i64, sh, sw]);
        }
        sh *= 2;
        sw *= 2;
    }
    let (oh, ow) = (8 * h, 8 * w);
    let total = 4 * t;
    let out_full = if p.out_u8 {
        b.splat_elem(0.0, Elem::U8, &[total, oh, ow, 3])
    } else {
        b.splat(0.0, &[total, 3, oh, ow])
    };
    let carries: Vec<Val> = carry_dims.iter().map(|d| b.splat(0.0, d)).collect();
    let i0 = b.const_i32(0);
    let n = b.const_i32((t / c) as i32);
    let mut carried: Vec<&Val> = vec![&i0, &out_full, &z, &n];
    carried.extend(carries.iter());
    carried.extend(weights.iter());
    let nw = weights.len();
    let res = b.while_loop(
        &carried,
        |r, a| r.compare_lt(&a[0], &a[3]),
        |r, a| {
            let (i, out, z) = (&a[0], &a[1], &a[2]);
            let carries = &a[4..13];
            let ws = &a[13..13 + nw];
            let mut conv = Conv {
                elem: p.weight_elem,
                precision: p.precision,
                w: ws,
                next: 0,
            };
            let cc = r.const_i32(c as i32);
            let start = r.mul(i, &cc);
            let zero = r.const_i32(0);
            let zc = r.dynamic_slice(z, &[&zero, &start, &zero, &zero], &[lc, c, h, w]);
            let x = r.transpose(&zc, &[1, 0, 2, 3]);
            // Clamp: tanh(x / 3) * 3
            let x = r.scale(&x, 1.0 / 3.0);
            let x = r.tanh(&x);
            let x = r.scale(&x, 3.0);
            let x = conv.apply(r, &x, true);
            let mut x = relu(r, &x);
            let mut new_carries = Vec::new();
            let mut frames = c;
            for s in 0..3 {
                for j in 0..3 {
                    let dims = x.dims().to_vec();
                    let carry = &carries[3 * s + j];
                    let past = if frames > 1 {
                        let head =
                            r.slice(&x, &[0, 0, 0, 0], &[frames - 1, dims[1], dims[2], dims[3]]);
                        r.concatenate(&[carry, &head], 0)
                    } else {
                        carry.clone()
                    };
                    new_carries.push(r.slice(
                        &x,
                        &[frames - 1, 0, 0, 0],
                        &[frames, dims[1], dims[2], dims[3]],
                    ));
                    let cat = r.concatenate(&[&x, &past], 1);
                    let y = conv.apply(r, &cat, true);
                    let y = relu(r, &y);
                    let y = conv.apply(r, &y, true);
                    let y = relu(r, &y);
                    let y = conv.apply(r, &y, true);
                    let y = r.add(&y, &x);
                    x = relu(r, &y);
                }
                // nearest x2 upsample
                let [nn, ch, hh, ww] = [x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]];
                let up = r.broadcast_in_dim(&x, &[nn, ch, hh, 2, ww, 2], &[0, 1, 2, 4]);
                let up = r.reshape(&up, &[nn, ch, 2 * hh, 2 * ww]);
                // TGrow: channel blocks become frames
                let tu = TIME_UPSCALE[s] as i64;
                let g = conv.apply(r, &up, false);
                let g = r.reshape(&g, &[nn, tu, ch, 2 * hh, 2 * ww]);
                frames = nn * tu;
                let g = r.reshape(&g, &[frames, ch, 2 * hh, 2 * ww]);
                x = conv.apply(r, &g, false);
            }
            let x = relu(r, &x);
            let rgb = conv.apply(r, &x, true); // [4c, 3, oh, ow]
            assert_eq!(conv.next, nw, "every weight used once");
            let lo = r.splat(0.0, rgb.dims());
            let hi = r.splat(1.0, rgb.dims());
            let rgb = r.max(&rgb, &lo);
            let rgb = r.min(&rgb, &hi);
            let four = r.const_i32(4);
            let at = r.mul(&start, &four);
            let out = if p.out_u8 {
                let v = r.scale(&rgb, 255.0);
                let v = r.round_even(&v);
                let v = r.transpose(&v, &[0, 2, 3, 1]);
                let v = r.convert(&v, Elem::U8);
                r.dynamic_update_slice(out, &v, &[&at, &zero, &zero, &zero])
            } else {
                r.dynamic_update_slice(out, &rgb, &[&at, &zero, &zero, &zero])
            };
            let one = r.const_i32(1);
            let i1 = r.add(i, &one);
            let mut next = vec![i1, out, z.clone(), a[3].clone()];
            next.extend(new_carries);
            next.extend(ws.iter().cloned());
            next
        },
    );
    let out = &res[1];
    let d = out.dims().to_vec();
    let mut lo = vec![0i64; d.len()];
    lo[0] = TRIM as i64;
    let video = b.slice(out, &lo, &d);
    Ok(module("taehv_decode", &[f.finish(&[&video])]))
}

// ---- device runtime ---------------------------------------------------------

use crate::compile_options;
use crate::pjrt::{Buffer, Client, Device, Executable};
use crate::wan::{HostArray, HostData, WanTpuError};

type TpuResult<T> = crate::wan::Result<T>;
use crate::weights::SafetensorsDir;

/// Frames `[T, 3, H, W]` in `[0, 1]` to RGB `[T, H, W, 3]`, rounded like the
/// program's RGB8 output (× 255, nearest even).
pub fn to_rgb8_hwc(frames: &[f32], t: usize, h: usize, w: usize) -> Vec<u8> {
    let plane = h * w;
    let mut out = Vec::with_capacity(t * plane * 3);
    for k in 0..t {
        let f = &frames[k * 3 * plane..(k + 1) * 3 * plane];
        for i in 0..plane {
            for c in 0..3 {
                let v = (f[c * plane + i].clamp(0.0, 1.0) * 255.0).round_ties_even();
                out.push(v as u8);
            }
        }
    }
    out
}

/// Read the decoder weights from `taew2_1.safetensors` (a file, or a
/// directory holding it), kernels in the program's weight type.
pub fn load_weights(path: &std::path::Path, p: &TaeProgram) -> TpuResult<Vec<HostArray>> {
    let file = if path.is_dir() {
        path.join("taew2_1.safetensors")
    } else {
        path.to_path_buf()
    };
    let st = SafetensorsDir::open(&file)?;
    weight_specs()
        .into_iter()
        .map(|s| {
            let data = if s.kernel && p.weight_elem == Elem::Bf16 {
                HostData::Bf16(st.bf16(&s.name, &s.dims)?)
            } else {
                HostData::F32(st.f32(&s.name, &s.dims)?)
            };
            Ok(HostArray {
                name: s.name,
                dims: s.dims,
                data,
            })
        })
        .collect()
}

/// Write the decode of `z` as a run directory (`scripts/tpu/run_stablehlo.py`).
pub fn export(
    out: &std::path::Path,
    p: &TaeProgram,
    z: &[f32],
    weights: &[HostArray],
) -> TpuResult<()> {
    let mlir = build(p).map_err(WanTpuError::Input)?;
    let mut args = vec![HostArray::f32(
        "z",
        &[LATENT_CHANNELS, p.frames, p.height, p.width],
        z.to_vec(),
    )];
    args.extend(weights.iter().cloned());
    let dims = p.output_dims();
    crate::wan::export_program(out, &mlir, &[("frames", &dims)], &args)
}

/// The decoder compiled and resident on one device.
pub struct TaeTpu {
    pub program: TaeProgram,
    client: Client,
    device: Device,
    exe: Executable,
    weights: Vec<Buffer>,
    pub compile_s: f64,
}

/// Decoded frames.
pub enum Frames {
    /// `[4T − 3, H, W, 3]` RGB.
    Rgb8(Vec<u8>),
    /// `[4T − 3, 3, H, W]` in `[0, 1]`.
    F32(Vec<f32>),
}

impl TaeTpu {
    pub fn new(
        client: &Client,
        device: &Device,
        program: TaeProgram,
        weights: &[HostArray],
    ) -> TpuResult<Self> {
        let mlir = build(&program).map_err(WanTpuError::Input)?;
        let t0 = std::time::Instant::now();
        let exe = client.compile(&mlir, &compile_options::single_device())?;
        let compile_s = t0.elapsed().as_secs_f64();
        let specs = weight_specs();
        if weights.len() != specs.len() {
            return Err(WanTpuError::Input(format!(
                "{} TAEHV weights, the program takes {}",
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
            bufs.push(w.upload(client, device)?);
        }
        Ok(Self {
            program,
            client: client.clone(),
            device: device.clone(),
            exe,
            weights: bufs,
            compile_s,
        })
    }

    /// Decode latents `[16, T, h, w]` (DiT space: no VAE de-normalisation).
    pub fn decode(&self, z: &[f32]) -> TpuResult<Frames> {
        let p = &self.program;
        let dims = [LATENT_CHANNELS, p.frames, p.height, p.width];
        if z.len() != dims.iter().product::<usize>() {
            return Err(WanTpuError::Input(format!(
                "latents of {} values, the decoder takes {dims:?}",
                z.len()
            )));
        }
        let di: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
        let zb = self.client.upload_f32(z, &di, &self.device)?;
        let mut ins: Vec<&Buffer> = vec![&zb];
        ins.extend(self.weights.iter());
        let out = self.exe.execute(&ins)?;
        let f = out
            .first()
            .ok_or_else(|| WanTpuError::Input("program returned nothing".into()))?;
        Ok(if p.out_u8 {
            Frames::Rgb8(f.to_host_u8()?)
        } else {
            Frames::F32(f.to_host_f32()?)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_cover_the_decoder() {
        let s = weight_specs();
        // first conv (w, b) + 9 memblocks x 3 convs x (w, b) + 3 x (tgrow, conv) + last (w, b)
        assert_eq!(s.len(), 2 + 9 * 6 + 3 * 2 + 2);
        assert_eq!(s[0].name, "decoder.1.weight");
        assert_eq!(s.last().unwrap().name, "decoder.22.bias");
        assert!(s
            .iter()
            .any(|w| w.name == "decoder.19.conv.weight" && w.dims == [128, 64, 1, 1]));
        assert!(s
            .iter()
            .any(|w| w.name == "decoder.8.weight" && w.dims == [128, 256, 3, 3]));
    }

    #[test]
    fn program_builds_and_trims() {
        let p = TaeProgram::new(3, 4, 6);
        assert_eq!(p.chunk, 3);
        let text = build(&p).unwrap();
        assert!(text.contains("stablehlo.while"));
        assert!(
            text.contains("tensor<9x32x48x3xui8>"),
            "4·3 − 3 frames of 32x48"
        );
        let mut p = TaeProgram::new(4, 4, 6);
        p.chunk = 3;
        assert!(build(&p).is_err());
        p.chunk = 2;
        p.out_u8 = false;
        assert!(build(&p).unwrap().contains("tensor<13x3x32x48xf32>"));
    }

    #[test]
    fn chunk_defaults_divide() {
        assert_eq!(TaeProgram::new(21, 60, 104).chunk, 3);
        assert_eq!(TaeProgram::new(5, 1, 1).chunk, 1);
        assert_eq!(TaeProgram::new(8, 1, 1).chunk, 2);
    }
}
