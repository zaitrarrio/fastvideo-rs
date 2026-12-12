//! First contact with a device: small programs that exercise every op family
//! the Wan program uses (elementwise, reshape / transpose, dot_general,
//! reductions, a while loop with dynamic slices, a private function call),
//! each compared with host math. The TPU twin of the GPU kernel checks:
//! run it on a new chip before trusting the DiT there.

use crate::compile_options;
use crate::pjrt::{Client, PjrtError};
use crate::shlo::{module, Elem, Func, Precision, Ty};

/// One check's result.
#[derive(Debug, Clone)]
pub struct CheckResult {
    pub name: &'static str,
    pub max_abs: f32,
    pub tol: f32,
}

impl CheckResult {
    pub fn passed(&self) -> bool {
        self.max_abs <= self.tol
    }
}

fn lcg(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

struct Case {
    name: &'static str,
    mlir: String,
    inputs: Vec<(Vec<f32>, Vec<i64>)>,
    want: Vec<f32>,
    tol: f32,
}

fn case_elementwise() -> Case {
    let n = 64;
    let a = lcg(n, 1);
    let b = lcg(n, 2);
    let mut f = Func::new("main", true);
    let pa = f.param(Ty::f32(&[n as i64]));
    let pb = f.param(Ty::f32(&[n as i64]));
    let x = f.body.mul(&pa, &pb);
    let x = f.body.add_scalar(&x, 0.5);
    let e = f.body.exp(&x);
    let t = f.body.tanh(&pb);
    let y = f.body.sub(&e, &t);
    let want = a
        .iter()
        .zip(&b)
        .map(|(a, b)| (a * b + 0.5).exp() - b.tanh())
        .collect();
    Case {
        name: "elementwise (mul, add, exp, tanh)",
        mlir: module("t", &[f.finish(&[&y])]),
        inputs: vec![(a, vec![n as i64]), (b, vec![n as i64])],
        want,
        // TPU v5e's exp / tanh are ~30 f32 ulps off at |y| ≈ 4.5 (max_abs
        // 1.6e-5 on libtpu 0.0.54); XLA CPU is within 1e-6.
        tol: 5e-5,
    }
}

fn case_matmul_transpose() -> Case {
    let (m, k, n) = (16usize, 32usize, 24usize);
    let a = lcg(m * k, 3);
    let w = lcg(n * k, 4);
    let mut f = Func::new("main", true);
    let pa = f.param(Ty::f32(&[m as i64, k as i64]));
    let pw = f.param(Ty::f32(&[n as i64, k as i64]));
    let y = f.body.dot_general(
        &pa,
        &pw,
        &[],
        &[],
        &[1],
        &[1],
        Elem::F32,
        Precision::Highest,
    );
    let yt = f.body.transpose(&y, &[1, 0]);
    let mut want = vec![0f32; n * m];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f64;
            for kk in 0..k {
                s += f64::from(a[i * k + kk]) * f64::from(w[j * k + kk]);
            }
            want[j * m + i] = s as f32;
        }
    }
    Case {
        name: "dot_general x Wᵀ + transpose (HIGHEST)",
        mlir: module("t", &[f.finish(&[&yt])]),
        inputs: vec![(a, vec![m as i64, k as i64]), (w, vec![n as i64, k as i64])],
        want,
        tol: 1e-4,
    }
}

fn case_softmax() -> Case {
    let (r, c) = (8usize, 40usize);
    let x: Vec<f32> = lcg(r * c, 5).iter().map(|v| v * 6.0).collect();
    let mut f = Func::new("main", true);
    let px = f.param(Ty::f32(&[r as i64, c as i64]));
    let b = &mut f.body;
    let m = b.reduce_max(&px, &[1]);
    let m = b.broadcast_in_dim(&m, &[r as i64, c as i64], &[0]);
    let e = b.sub(&px, &m);
    let e = b.exp(&e);
    let z = b.reduce_sum(&e, &[1]);
    let z = b.broadcast_in_dim(&z, &[r as i64, c as i64], &[0]);
    let p = b.div(&e, &z);
    let mut want = vec![0f32; r * c];
    for i in 0..r {
        let row = &x[i * c..(i + 1) * c];
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let s: f64 = row.iter().map(|&v| f64::from((v - mx).exp())).sum();
        for j in 0..c {
            want[i * c + j] = (f64::from((row[j] - mx).exp()) / s) as f32;
        }
    }
    Case {
        name: "reduce max / sum softmax",
        mlir: module("t", &[f.finish(&[&p])]),
        inputs: vec![(x, vec![r as i64, c as i64])],
        want,
        tol: 1e-6,
    }
}

fn case_while_dynamic_slice() -> Case {
    // out[i] = 2 * in[i], chunk by chunk through a while loop.
    let (n, c) = (12i64, 4i64);
    let x = lcg(n as usize, 6);
    let mut f = Func::new("main", true);
    let px = f.param(Ty::f32(&[n]));
    let b = &mut f.body;
    let acc = b.splat(0.0, &[n]);
    let i0 = b.const_i32(0);
    let nn = b.const_i32((n / c) as i32);
    let res = b.while_loop(
        &[&i0, &acc, &px, &nn],
        |r, a| r.compare_lt(&a[0], &a[3]),
        |r, a| {
            let cc = r.const_i32(c as i32);
            let row = r.mul(&a[0], &cc);
            let xi = r.dynamic_slice(&a[2], &[&row], &[c]);
            let yi = r.scale(&xi, 2.0);
            let acc = r.dynamic_update_slice(&a[1], &yi, &[&row]);
            let one = r.const_i32(1);
            let i1 = r.add(&a[0], &one);
            vec![i1, acc, a[2].clone(), a[3].clone()]
        },
    );
    let want = x.iter().map(|v| v * 2.0).collect();
    Case {
        name: "while + dynamic_slice / dynamic_update_slice",
        mlir: module("t", &[f.finish(&[&res[1]])]),
        inputs: vec![(x, vec![n])],
        want,
        tol: 0.0,
    }
}

fn case_call_bf16() -> Case {
    // A private function on bf16 operands with an f32 result, as the Wan
    // program's linears with bf16 weights.
    let (m, k) = (8usize, 16usize);
    let a = lcg(m * k, 7);
    let w = lcg(k, 8);
    let mut g = Func::new("dotrow", false);
    let ga = g.param(Ty::f32(&[m as i64, k as i64]));
    let gw = g.param(Ty::f32(&[k as i64]));
    let ab = g.body.convert(&ga, Elem::Bf16);
    let wb = g.body.convert(&gw, Elem::Bf16);
    let y = g.body.dot_general(
        &ab,
        &wb,
        &[],
        &[],
        &[1],
        &[0],
        Elem::F32,
        Precision::Default,
    );
    let gtext = g.finish(&[&y]);
    let mut f = Func::new("main", true);
    let pa = f.param(Ty::f32(&[m as i64, k as i64]));
    let pw = f.param(Ty::f32(&[k as i64]));
    let y = f.body.call("dotrow", &[&pa, &pw], Ty::f32(&[m as i64]));
    let r = |v: f32| crate::weights::bf16_to_f32(crate::weights::f32_to_bf16(v));
    let want = (0..m)
        .map(|i| {
            (0..k)
                .map(|j| f64::from(r(a[i * k + j])) * f64::from(r(w[j])))
                .sum::<f64>() as f32
        })
        .collect();
    Case {
        name: "func.call + bf16 dot_general → f32",
        mlir: module("t", &[f.finish(&[&y]), gtext]),
        inputs: vec![(a, vec![m as i64, k as i64]), (w, vec![k as i64])],
        want,
        // TPU v5e rounds this matrix-vector bf16 dot's f32 result to about
        // bf16 precision (max_abs 5.0e-3 for |y| ≈ 1 on libtpu 0.0.54; the
        // Wan program's bf16 matmuls match XLA CPU's error, 3.0e-3 rel).
        tol: 1e-2,
    }
}

/// Run every case on the client's first device.
pub fn run(client: &Client) -> Result<Vec<CheckResult>, PjrtError> {
    let device = client
        .devices()?
        .into_iter()
        .next()
        .ok_or_else(|| PjrtError::Usage("no devices".into()))?;
    let opts = compile_options::single_device();
    let mut out = Vec::new();
    for c in [
        case_elementwise(),
        case_matmul_transpose(),
        case_softmax(),
        case_while_dynamic_slice(),
        case_call_bf16(),
    ] {
        let exe = client.compile(&c.mlir, &opts)?;
        let bufs = c
            .inputs
            .iter()
            .map(|(v, d)| client.upload_f32(v, d, &device))
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<&_> = bufs.iter().collect();
        let got = exe.execute(&refs)?[0].to_host_f32()?;
        out.push(CheckResult {
            name: c.name,
            max_abs: max_abs(&got, &c.want),
            tol: c.tol,
        });
    }
    Ok(out)
}

/// The cases' programs and inputs, for running them elsewhere (the Python
/// harness): `(name, mlir, inputs, expected, tol)`.
#[allow(clippy::type_complexity)]
pub fn cases() -> Vec<(
    &'static str,
    String,
    Vec<(Vec<f32>, Vec<i64>)>,
    Vec<f32>,
    f32,
)> {
    [
        case_elementwise(),
        case_matmul_transpose(),
        case_softmax(),
        case_while_dynamic_slice(),
        case_call_bf16(),
    ]
    .into_iter()
    .map(|c| (c.name, c.mlir, c.inputs, c.want, c.tol))
    .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn cases_build() {
        let cs = super::cases();
        assert_eq!(cs.len(), 5);
        for (_, mlir, inputs, want, _) in cs {
            assert!(mlir.starts_with("module @t"));
            assert!(!inputs.is_empty());
            assert!(!want.is_empty());
        }
    }
}
