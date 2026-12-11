//! Shared inputs and Metal reduction reference for the long dot benchmarks.
use std::sync::Arc;

pub const LEN: usize = (1 << 20) + 3;
pub const CHUNK: usize = 16_384;

pub fn inputs(cancellation: bool) -> (Arc<[f32]>, Arc<[f32]>, f64) {
    // Integer multiples of 1/32 with regular cancellation triples. The integer
    // products fit i64 and give an independent, exact answer in units of 1/1024.
    let mut state = 0x41ad_c3d9_u32;
    let mut sample = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 22) as i64) - 512
    };
    let mut a = Vec::with_capacity(LEN);
    let mut b = Vec::with_capacity(LEN);
    let mut sum = 0i64;
    for i in 0..LEN {
        let (x, y) = if cancellation {
            match i % 64 {
                0 => (1 << 29, 32),
                1 => (32, 32),
                2 => (-(1 << 29), 32),
                _ => (sample(), sample()),
            }
        } else {
            // Absolute sum per block is below 2^24 integer units.
            ((i % 17) as i64 - 8, (i % 11) as i64 - 5)
        };
        sum += x * y;
        a.push((x as f32) / 32.0);
        b.push((y as f32) / 32.0);
    }
    (a.into(), b.into(), (sum as f64) / 1024.0)
}

// CPU reconstruction of each Metal reduction tree. This checks every device partial
// before the independently known exact job answer can mask a bad candidate.
#[cfg(target_arch = "aarch64")]
pub fn metal_partial_bits(a: &[f32], b: &[f32], tile: usize) -> i32 {
    let mut sum = 0f32;
    for (a, b) in a.chunks(tile).zip(b.chunks(tile)) {
        let mut lanes = [0f32; 128];
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            lanes[i % 128] += x * y;
        }
        let mut step = 64;
        while step != 0 {
            for i in 0..step {
                lanes[i] += lanes[i + step];
            }
            step /= 2;
        }
        sum += lanes[0];
    }
    sum.to_bits() as i32
}

#[cfg(target_arch = "aarch64")]
pub mod block_reference {
    use super::metal_partial_bits;
    use sha2::{Digest, Sha256};
    use std::ops::Range;
    type Hash = [u8; 32];

    pub struct BlockRef {
        pub indices: Range<usize>,
        pub inputs: [Hash; 2],
        pub cpu: Hash,
        pub gpu: Hash,
    }

    fn input_digest(x: &[f32]) -> Hash {
        let bytes: Vec<_> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        Sha256::digest(bytes).into()
    }

    pub fn reference(a: &[f32], b: &[f32], chunk: usize) -> Vec<BlockRef> {
        a.chunks(chunk)
            .zip(b.chunks(chunk))
            .enumerate()
            .map(|(id, (a, b))| {
                let cpu = a.iter().zip(b).fold(0f32, |sum, (x, y)| sum + x * y);
                let gpu = metal_partial_bits(a, b, chunk);
                BlockRef {
                    indices: id * chunk..id * chunk + a.len(),
                    inputs: [input_digest(a), input_digest(b)],
                    cpu: Sha256::digest(cpu.to_le_bytes()).into(),
                    gpu: Sha256::digest(gpu.to_le_bytes()).into(),
                }
            })
            .collect()
    }
}
