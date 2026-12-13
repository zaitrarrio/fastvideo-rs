//! The repository's dump format (`fastvideo-cudarc` `rt/dump.rs`):
//! `<prefix>.f32` (raw little-endian f32) and `<prefix>.shape` (the dims,
//! space-separated). bf16 arrays use `<prefix>.bf16` (raw little-endian bf16
//! bit patterns) with the same `.shape`.

use std::path::{Path, PathBuf};

fn with(prefix: &Path, ext: &str) -> PathBuf {
    let mut p = prefix.as_os_str().to_owned();
    p.push(ext);
    PathBuf::from(p)
}

fn write_shape(prefix: &Path, shape: &[usize]) -> std::io::Result<()> {
    if let Some(parent) = prefix.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
    std::fs::write(with(prefix, ".shape"), dims.join(" "))
}

pub fn write_f32(prefix: &Path, shape: &[usize], data: &[f32]) -> std::io::Result<()> {
    write_shape(prefix, shape)?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(with(prefix, ".f32"), bytes)
}

pub fn write_bf16(prefix: &Path, shape: &[usize], data: &[u16]) -> std::io::Result<()> {
    write_shape(prefix, shape)?;
    let mut bytes = Vec::with_capacity(data.len() * 2);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(with(prefix, ".bf16"), bytes)
}

pub fn write_i32(prefix: &Path, shape: &[usize], data: &[i32]) -> std::io::Result<()> {
    write_shape(prefix, shape)?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(with(prefix, ".i32"), bytes)
}

pub fn read_f32(prefix: &Path) -> std::io::Result<(Vec<usize>, Vec<f32>)> {
    let bad = |m: String| std::io::Error::new(std::io::ErrorKind::InvalidData, m);
    let shape: Vec<usize> = std::fs::read_to_string(with(prefix, ".shape"))?
        .split_whitespace()
        .map(|d| d.parse::<usize>().map_err(|e| bad(e.to_string())))
        .collect::<std::io::Result<_>>()?;
    let bytes = std::fs::read(with(prefix, ".f32"))?;
    if bytes.len() != 4 * shape.iter().product::<usize>() {
        return Err(bad(format!(
            "{}: {} bytes for shape {shape:?}",
            prefix.display(),
            bytes.len()
        )));
    }
    let data = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok((shape, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let dir = std::env::temp_dir().join(format!("fv-tpu-io-{}", std::process::id()));
        let p = dir.join("x");
        write_f32(&p, &[2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
        let (s, d) = read_f32(&p).unwrap();
        assert_eq!(s, vec![2, 3]);
        assert_eq!(d, vec![1., 2., 3., 4., 5., 6.]);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
