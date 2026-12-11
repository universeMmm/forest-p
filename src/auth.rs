use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};

pub(crate) type Hash = [u8; 32];
type HmacSha256 = Hmac<Sha256>;

pub(crate) fn words(values: &[i32]) -> Hash {
    #[cfg(all(target_os = "macos", target_endian = "little"))]
    if let Some(hash) = macos_hash(bytemuck::cast_slice(values)) {
        return hash;
    }
    hash_words(values, |v| v.to_le_bytes())
}

pub(crate) fn floats(values: &[f32]) -> Hash {
    #[cfg(all(target_os = "macos", target_endian = "little"))]
    if let Some(hash) = macos_hash(bytemuck::cast_slice(values)) {
        return hash;
    }
    portable_floats(values)
}

fn portable_floats(values: &[f32]) -> Hash {
    hash_words(values, |v| v.to_le_bytes())
}

#[cfg(all(target_os = "macos", target_endian = "little"))]
fn macos_hash(bytes: &[u8]) -> Option<Hash> {
    // CommonCrypto is provided by libSystem. Its one-shot API takes a 32-bit
    // byte count. Larger slices use the existing streaming implementation.
    unsafe extern "C" {
        fn CC_SHA256(data: *const std::ffi::c_void, len: u32, digest: *mut u8) -> *mut u8;
    }
    let len = u32::try_from(bytes.len()).ok()?;
    let mut digest = [0; 32];
    // Callers pass initialized little-endian words. Both buffers live through
    // this synchronous CommonCrypto call and cannot overlap.
    let written = unsafe { CC_SHA256(bytes.as_ptr().cast(), len, digest.as_mut_ptr()) };
    (written == digest.as_mut_ptr()).then_some(digest)
}

fn hash_words<T>(values: &[T], encode: impl Fn(&T) -> [u8; 4]) -> Hash {
    let mut hash = Sha256::new();
    // Batch the little-endian conversion to avoid one hasher update per element.
    let mut bytes = [[0; 4]; 256];
    for chunk in values.chunks(bytes.len()) {
        for (dst, value) in bytes.iter_mut().zip(chunk) {
            *dst = encode(value);
        }
        hash.update(bytes[..chunk.len()].as_flattened());
    }
    hash.finalize().into()
}

pub(crate) struct Identity<'a> {
    pub job: &'a str,
    pub task: &'a str,
    pub generation: u64,
    pub executor: &'a str,
    pub operator: &'a str,
}

#[derive(Clone)]
pub(crate) struct Signer(HmacSha256);

impl Signer {
    pub(crate) fn new(key: &[u8]) -> Self {
        Self(HmacSha256::new_from_slice(key).expect("HMAC supports any key length"))
    }

    pub(crate) fn message(&self, id: Identity<'_>, inputs: &[Hash], output: &Hash) -> HmacSha256 {
        fn string(mac: &mut HmacSha256, value: &str) {
            mac.update(
                &u32::try_from(value.len())
                    .expect("validated ID length")
                    .to_be_bytes(),
            );
            mac.update(value.as_bytes());
        }
        let mut mac = self.0.clone();
        mac.update(b"forest-p/result/v1\0");
        string(&mut mac, id.job);
        string(&mut mac, id.task);
        mac.update(&id.generation.to_be_bytes());
        string(&mut mac, id.executor);
        string(&mut mac, id.operator);
        mac.update(&(inputs.len() as u32).to_be_bytes());
        for digest in inputs {
            mac.update(digest);
        }
        mac.update(output);
        mac
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_hash_matches_little_endian_wire_digest() {
        let words: Vec<i32> = [i32::MIN, -1, 0, 127, i32::MAX]
            .into_iter()
            .cycle()
            .take(1025)
            .collect();
        for end in [1, 2, 16, 64, 257, 1025] {
            let part = &words[1..end];
            let canonical: Vec<_> = part.iter().flat_map(|n| n.to_le_bytes()).collect();
            assert_eq!(super::words(part), Hash::from(Sha256::digest(&canonical)));
        }
    }

    #[test]
    fn float_input_hash_preserves_canonical_bits() {
        let patterns = [
            0,
            1 << 31,
            1,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_1234,
            0xffc0_4321,
        ];
        let words: Vec<_> = patterns
            .into_iter()
            .map(f32::from_bits)
            .cycle()
            .take(300)
            .collect();
        for len in [0, 1, 7, 15, 16, 17, 255, 256, 257] {
            // Start one word in to exercise a non-aligned subslice as used by grants.
            let slice = &words[1..len + 1];
            let bytes: Vec<_> = slice
                .iter()
                .flat_map(|word| word.to_bits().to_le_bytes())
                .collect();
            let expected: Hash = Sha256::digest(bytes).into();
            assert_eq!(portable_floats(slice), expected);
            assert_eq!(floats(slice), expected);
            #[cfg(all(target_os = "macos", target_endian = "little"))]
            assert_eq!(macos_hash(bytemuck::cast_slice(slice)), Some(expected));
        }
    }
}
