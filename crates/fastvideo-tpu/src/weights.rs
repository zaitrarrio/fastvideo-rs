//! Read Diffusers safetensors (one file or shards) into f32 or bf16 host
//! vectors for upload.

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum WeightsError {
    #[error("{path}: {msg}")]
    Io { path: String, msg: String },
    #[error("missing tensor {0}")]
    Missing(String),
    #[error("tensor {name}: shape {got:?}, expected {want:?}")]
    Shape {
        name: String,
        got: Vec<usize>,
        want: Vec<usize>,
    },
    #[error("tensor {name}: unsupported dtype {dtype}")]
    Dtype { name: String, dtype: String },
}

/// The safetensors files of one component directory, mmapped.
pub struct SafetensorsDir {
    maps: Vec<(PathBuf, Mmap)>,
    index: HashMap<String, usize>,
}

impl SafetensorsDir {
    /// Every `*.safetensors` file directly in `dir` (or `dir` itself if it is
    /// a file).
    pub fn open(dir: &Path) -> Result<Self, WeightsError> {
        let io = |p: &Path, e: &dyn std::fmt::Display| WeightsError::Io {
            path: p.display().to_string(),
            msg: e.to_string(),
        };
        let mut files = Vec::new();
        if dir.is_file() {
            files.push(dir.to_path_buf());
        } else {
            for e in std::fs::read_dir(dir).map_err(|e| io(dir, &e))? {
                let p = e.map_err(|e| io(dir, &e))?.path();
                if p.extension().is_some_and(|x| x == "safetensors") {
                    files.push(p);
                }
            }
        }
        files.sort();
        if files.is_empty() {
            return Err(io(dir, &"no .safetensors files"));
        }
        let mut maps = Vec::new();
        let mut index = HashMap::new();
        for (i, p) in files.into_iter().enumerate() {
            let f = File::open(&p).map_err(|e| io(&p, &e))?;
            // SAFETY: read-only map of a weights file nobody writes while we
            // run (the usual safetensors loading contract).
            let m = unsafe { Mmap::map(&f) }.map_err(|e| io(&p, &e))?;
            let st = SafeTensors::deserialize(&m).map_err(|e| io(&p, &e))?;
            for name in st.names() {
                index.insert(name.to_string(), i);
            }
            maps.push((p, m));
        }
        Ok(Self { maps, index })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn view(&self, name: &str) -> Result<(Vec<usize>, Dtype, &[u8]), WeightsError> {
        let &i = self
            .index
            .get(name)
            .ok_or_else(|| WeightsError::Missing(name.into()))?;
        let (p, m) = &self.maps[i];
        let st = SafeTensors::deserialize(m).map_err(|e| WeightsError::Io {
            path: p.display().to_string(),
            msg: e.to_string(),
        })?;
        let t = st
            .tensor(name)
            .map_err(|_| WeightsError::Missing(name.into()))?;
        let data = t.data();
        // `data` borrows `m` (through `st`), which lives as long as `self`.
        let start = data.as_ptr() as usize - m.as_ptr() as usize;
        Ok((t.shape().to_vec(), t.dtype(), &m[start..start + data.len()]))
    }

    fn check(name: &str, got: &[usize], want: &[usize]) -> Result<(), WeightsError> {
        if got != want {
            return Err(WeightsError::Shape {
                name: name.into(),
                got: got.to_vec(),
                want: want.to_vec(),
            });
        }
        Ok(())
    }

    /// The tensor as f32 (from F32, BF16 or F16), checked against `want`.
    pub fn f32(&self, name: &str, want: &[usize]) -> Result<Vec<f32>, WeightsError> {
        let (shape, dtype, bytes) = self.view(name)?;
        Self::check(name, &shape, want)?;
        let le16 = |c: &[u8]| u16::from_le_bytes([c[0], c[1]]);
        Ok(match dtype {
            Dtype::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            Dtype::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(le16(c)))
                .collect(),
            Dtype::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(le16(c)))
                .collect(),
            other => {
                return Err(WeightsError::Dtype {
                    name: name.into(),
                    dtype: format!("{other:?}"),
                })
            }
        })
    }

    /// Rows `ids` of a 2-D tensor `[rows, cols]` as f32, `[ids.len(), cols]`:
    /// an embedding lookup that converts only the rows it reads (UMT5's
    /// table is 256k × 4096).
    pub fn rows_f32(&self, name: &str, cols: usize, ids: &[u32]) -> Result<Vec<f32>, WeightsError> {
        let (shape, dtype, bytes) = self.view(name)?;
        if shape.len() != 2 || shape[1] != cols {
            return Err(WeightsError::Shape {
                name: name.into(),
                got: shape,
                want: vec![0, cols],
            });
        }
        let width = match dtype {
            Dtype::F32 => 4,
            Dtype::BF16 | Dtype::F16 => 2,
            other => {
                return Err(WeightsError::Dtype {
                    name: name.into(),
                    dtype: format!("{other:?}"),
                })
            }
        };
        let mut out = Vec::with_capacity(ids.len() * cols);
        for &id in ids {
            let r = id as usize;
            if r >= shape[0] {
                return Err(WeightsError::Shape {
                    name: format!("{name} row {r}"),
                    got: shape.clone(),
                    want: vec![r + 1, cols],
                });
            }
            let row = &bytes[r * cols * width..(r + 1) * cols * width];
            match dtype {
                Dtype::F32 => out.extend(
                    row.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c)),
                ),
                Dtype::BF16 => out.extend(
                    row.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| bf16_to_f32(u16::from_le_bytes(*c))),
                ),
                _ => out.extend(
                    row.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| f16_to_f32(u16::from_le_bytes(*c))),
                ),
            }
        }
        Ok(out)
    }

    /// The tensor as bf16 bit patterns (BF16 as stored; F32 / F16 rounded to
    /// nearest even).
    pub fn bf16(&self, name: &str, want: &[usize]) -> Result<Vec<u16>, WeightsError> {
        let (shape, dtype, bytes) = self.view(name)?;
        Self::check(name, &shape, want)?;
        if dtype == Dtype::BF16 {
            return Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect());
        }
        Ok(self.f32(name, want)?.into_iter().map(f32_to_bf16).collect())
    }
}

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// Round to nearest even (NaN stays NaN).
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    let lsb = (bits >> 16) & 1;
    ((bits + 0x7fff + lsb) >> 16) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_round_trip_and_rounding() {
        for v in [0.0f32, 1.0, -2.5, 3.140625, 2f32.powi(-100), 65536.0] {
            assert_eq!(bf16_to_f32(f32_to_bf16(v)), v, "{v}");
        }
        // 1 + 2^-8 is a tie between 1 and 1 + 2^-7: rounds to even (1).
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0 + 1.0 / 256.0)), 1.0);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }

    #[test]
    fn f16_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    }
}
