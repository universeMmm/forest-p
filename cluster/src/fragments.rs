//! Bounded, content-addressed staging of signed prepare messages. Staging has no lease authority.
use crate::protocol::{Call, Fallible, Hash};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};
pub(crate) const CHUNK: usize = 1024 * 1024;
pub(crate) const MAX: usize = 384 * 1024 * 1024;
struct Upload {
    bytes: Vec<u8>,
    total: usize,
    last: Instant,
}
#[derive(Default)]
pub(crate) struct Staging {
    entries: HashMap<Hash, Upload>,
}
impl Staging {
    pub fn append(
        &mut self,
        id: Hash,
        total: usize,
        offset: usize,
        part: &[u8],
    ) -> Fallible<usize> {
        self.entries
            .retain(|_, v| v.last.elapsed() < Duration::from_secs(60));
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
                return Err("missing fragment prefix".into());
            }
            let used: usize = self.entries.values().map(|u| u.total).sum();
            if total > MAX - used || self.entries.len() >= 16 {
                return Err("fragment staging capacity".into());
            }
            self.entries.insert(
                id,
                Upload {
                    bytes: Vec::new(),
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
            u.bytes
                .try_reserve_exact(part.len())
                .map_err(|_| "fragment allocation")?;
            u.bytes.extend_from_slice(part);
        } else if u.bytes.get(offset..end) != Some(part) {
            return Err("missing or conflicting fragment".into());
        }
        u.last = Instant::now();
        Ok(end)
    }
    pub fn take(&mut self, id: Hash) -> Fallible<Vec<u8>> {
        if self
            .entries
            .get(&id)
            .is_none_or(|u| u.bytes.len() != u.total)
        {
            return Err("incomplete prepare transfer".into());
        }
        let bytes = self.entries.remove(&id).unwrap().bytes;
        if Hash::from(Sha256::digest(&bytes)) != id {
            return Err("prepare transfer checksum mismatch".into());
        }
        Ok(bytes)
    }
}
pub(crate) fn decode(bytes: &[u8]) -> Fallible<Call> {
    match serde_json::from_slice(bytes).map_err(|e| e.to_string())? {
        c @ Call::Prepare { .. } => Ok(c),
        _ => Err("fragment transfer must encode a prepare".into()),
    }
}
