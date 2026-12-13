//! `xla.CompileOptionsProto`, hand-encoded (no protobuf dependency).
//!
//! `PJRT_Client_Compile` takes the serialized proto. We set only what a
//! one-device program needs, from `xla/pjrt/proto/compile_options.proto`
//! (openxla/xla `main`, 2026-12-12):
//!
//! ```text
//! CompileOptionsProto { executable_build_options = 3 }
//! ExecutableBuildOptionsProto {
//!   device_ordinal = 1 (int64, -1: any)
//!   num_replicas   = 4 (int64)
//!   num_partitions = 5 (int64)
//! }
//! ```
//!
//! jaxlib's `CompileOptions.ParseFromString` reads these bytes back with
//! `num_replicas = num_partitions = 1`, and its CPU client compiles with them
//! (`scripts/tpu/run_stablehlo.py` uses the same bytes).

fn varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn int_field(field: u32, v: i64, out: &mut Vec<u8>) {
    varint(u64::from(field) << 3, out); // wire type 0
    varint(v as u64, out); // int64: two's complement, 10 bytes when negative
}

/// Serialized options for a program on one device (`num_replicas = 1`,
/// `num_partitions = 1`, `device_ordinal = -1`).
pub fn single_device() -> Vec<u8> {
    let mut build = Vec::new();
    int_field(1, -1, &mut build);
    int_field(4, 1, &mut build);
    int_field(5, 1, &mut build);
    let mut out = Vec::new();
    varint((3 << 3) | 2, &mut out); // field 3, length-delimited
    varint(build.len() as u64, &mut out);
    out.extend_from_slice(&build);
    out
}

/// Hex of [`single_device`], as the Python harness takes it.
pub fn single_device_hex() -> String {
    single_device().iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes jaxlib 0.12.1 parsed back as num_replicas = 1,
    /// num_partitions = 1 and compiled with on its CPU client (2026-12-12).
    #[test]
    fn single_device_bytes() {
        assert_eq!(single_device_hex(), "1a0f08ffffffffffffffffff0120012801");
    }
}
