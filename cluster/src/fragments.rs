//! Bounded, content-addressed staging of signed prepare messages. Staging has no lease authority.
use crate::protocol::{Call, Fallible, Hash};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, time::Duration};
use tokio::time::Instant;
pub(crate) const CHUNK: usize = 1024 * 1024;
pub(crate) const MAX: usize = 384 * 1024 * 1024;
pub(crate) const TTL: Duration = Duration::from_secs(60);
pub(crate) const MISSING_PREFIX: &str = "missing fragment prefix";
pub(crate) const STAGING_CAPACITY: &str = "fragment staging capacity";
pub(crate) const INCOMPLETE_TRANSFER: &str = "incomplete prepare transfer";
struct Upload {
    bytes: Vec<u8>,
    digest: Sha256,
    total: usize,
    last: Instant,
}
#[derive(Default)]
pub(crate) struct Staging {
    entries: HashMap<Hash, Upload>,
}
impl Staging {
    pub fn expire(&mut self) {
        self.entries.retain(|_, v| v.last.elapsed() < TTL);
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn append(
        &mut self,
        id: Hash,
        total: usize,
        offset: usize,
        part: &[u8],
    ) -> Fallible<usize> {
        self.expire();
        let end = offset.checked_add(part.len()).ok_or("fragment overflow")?;
        if total == 0
            || total > MAX
            || end > total
            || part.len() != (total - offset).min(CHUNK)
            || !offset.is_multiple_of(CHUNK)
        {
            return Err("invalid fragment range".into());
        }
        if !self.entries.contains_key(&id) {
            if offset != 0 {
                return Err(MISSING_PREFIX.into());
            }
            let used: usize = self.entries.values().map(|u| u.total).sum();
            if total > MAX - used || self.entries.len() >= 16 {
                return Err(STAGING_CAPACITY.into());
            }
            self.entries.insert(
                id,
                Upload {
                    bytes: Vec::new(),
                    digest: Sha256::new(),
                    total,
                    last: Instant::now(),
                },
            );
        }
        let u = self.entries.get_mut(&id).unwrap();
        if total != u.total {
            return Err("fragment size changed".into());
        }
        if offset == u.bytes.len() {
            if end > u.bytes.capacity() {
                // Allocation grows with the upload, within the length already reserved.
                let target = u.bytes.capacity().saturating_mul(2).max(end).min(u.total);
                u.bytes
                    .try_reserve_exact(target - u.bytes.len())
                    .map_err(|_| "fragment allocation")?;
            }
            u.bytes.extend_from_slice(part);
            u.digest.update(part);
        } else if u.bytes.get(offset..end) != Some(part) {
            return Err("missing or conflicting fragment".into());
        }
        u.last = Instant::now();
        Ok(end)
    }
    pub fn take(&mut self, id: Hash) -> Fallible<Vec<u8>> {
        self.expire();
        if self
            .entries
            .get(&id)
            .is_none_or(|u| u.bytes.len() != u.total)
        {
            return Err(INCOMPLETE_TRANSFER.into());
        }
        let upload = self.entries.remove(&id).unwrap();
        if Hash::from(upload.digest.finalize()) != id {
            return Err("prepare transfer checksum mismatch".into());
        }
        Ok(upload.bytes)
    }
}
pub(crate) fn decode(bytes: &[u8]) -> Fallible<Call> {
    match serde_json::from_slice(bytes).map_err(|e| e.to_string())? {
        c @ Call::Prepare { .. } => Ok(c),
        _ => Err("fragment transfer must encode a prepare".into()),
    }
}
#[test]
fn incomplete_duplicate_and_corrupt_transfers_do_not_prepare() {
    let mut s = Staging::default();
    let bytes = vec![7; CHUNK + 1];
    let id = Sha256::digest(&bytes).into();
    for _ in 0..2 {
        s.append(id, bytes.len(), 0, &bytes[..CHUNK]).unwrap();
    }
    assert!(s.take(id).is_err());
    s.append(id, bytes.len(), CHUNK, &[9]).unwrap();
    assert!(s.take(id).is_err());
    s.append(id, bytes.len(), 0, &bytes[..CHUNK]).unwrap();
    s.append(id, bytes.len(), CHUNK, &[7]).unwrap();
    assert_eq!(s.take(id).unwrap(), bytes);
    assert!(decode(br#""Info""#).is_err());
}

#[test]
fn staged_growth_is_bounded_by_the_declared_reservation() {
    let mut staging = Staging::default();
    let bytes = vec![7; 5 * CHUNK + 3];
    let id = Sha256::digest(&bytes).into();
    let mut capacity = 0;
    for index in 0..5 {
        let start = index * CHUNK;
        let end = start + CHUNK;
        assert_eq!(
            staging
                .append(id, bytes.len(), start, &bytes[start..end])
                .unwrap(),
            end
        );
        let next = staging.entries[&id].bytes.capacity();
        assert!(next >= end && next <= bytes.len());
        if index == 3 {
            assert_eq!(next, capacity);
        }
        capacity = next;
    }
    let start = 5 * CHUNK;
    staging
        .append(id, bytes.len(), start, &bytes[start..])
        .unwrap();
    assert_eq!(staging.take(id).unwrap(), bytes);

    // Capacity admission charges declared sizes even before those bytes arrive.
    staging.append(id, MAX, 0, &bytes[..CHUNK]).unwrap();
    assert!(staging.entries[&id].bytes.capacity() < MAX);
    assert_eq!(
        staging
            .append([0; 32], CHUNK, 0, &bytes[..CHUNK])
            .unwrap_err(),
        "fragment staging capacity"
    );
}
