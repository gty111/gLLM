//! How the engine core knows media items: by content, in the prefix cache's
//! view of a prompt and as the owners of encoded rows.

/// High-id base of the prefix-cache ids that stand for media items, above
/// any vocabulary id; the low 30 bits come from the item's digest.
pub const MEDIA_ID_BASE: u32 = 1 << 30;

/// The id an item's placeholders take in the prefix-cache key: a flag bit
/// above any vocabulary id, and 30 bits of the item's digest.
pub fn media_id(hash: &[u8]) -> u32 {
    MEDIA_ID_BASE | (u32::from_be_bytes([hash[0], hash[1], hash[2], hash[3]]) & (MEDIA_ID_BASE - 1))
}

/// The engine core's key for the encoded rows of an item with this digest.
pub fn media_key(digest: &[u8]) -> u64 {
    let mut key = 0u64;
    for b in digest.iter().take(8) {
        key = (key << 8) | u64::from(*b);
    }
    key & ((1 << 63) - 1)
}
