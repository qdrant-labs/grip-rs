//! The local disk cache of shard blocks.
//!
//! One preallocated file is cut into slots of one block each. A map says which block sits in
//! which slot. Slots are kept in a list ordered by last use. When the file is full, the slot
//! that was used longest ago is reused: this is the LRU rule. `max_bytes` is the size of the file.
//!
//! A reader first *pins* the slots it will read, so that no insert can reuse them while the read
//! is under way. Reading and writing slot bytes happens outside the lock.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;

use bytes::Bytes;

/// "No slot": the end marker of the LRU list (like `null`). Slot numbers are `u32`, so the
/// largest value can never be a real slot.
const NONE: u32 = u32::MAX;

/// Where a slot is in its life. A slot moves like this:
///
/// ```text
///            reserve()                  write ok
///   Free ───────────────▶ Filling ───────────────────▶ Ready
///    ▲                       │  ▲                        │
///    │      write failed     │  │   eviction: reserve()  │
///    └───────────────────────┘  └────────────────────────┘
///                                 (old block forgotten, same slot reused)
/// ```
///
/// Every slot starts `Free`. It goes back to `Free` only after a failed write. A `Ready`
/// slot is never emptied: it is taken over by a new block (eviction) and becomes
/// `Filling` again.
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// Holds nothing. Its number is in `Inner::free`. Not in the LRU list, not in the map.
    Free,
    /// Reserved by an insert that is still writing the bytes (outside the lock).
    /// Not in the LRU list, not in the map, so readers cannot see it. It has `pins == 1`
    /// as a second guard, so `reserve()` can never hand it out twice.
    Filling,
    /// Holds a full block. Is in the map (block -> slot) and in the LRU list.
    /// Readers may use it; it may be evicted when `pins == 0`.
    Ready,
}

/// Bookkeeping for one 16 KiB cell of the cache file. The bytes are NOT here: they are in
/// the file at offset `slot_number * block_size`. Only the description lives in memory.
struct Slot {
    /// Which block of `shards.bin` is stored here. Only meaningful when `state == Ready`.
    block: u64,
    /// How many bytes are really stored (the last block of the file can be shorter than
    /// `block_size`). Only meaningful when `state == Ready`.
    len: u32,
    /// Neighbour towards the head (more recently used). `NONE` if this slot is the head
    /// or is not in the list.
    prev: u32,
    /// Neighbour towards the tail (less recently used). `NONE` if this slot is the tail
    /// or is not in the list.
    next: u32,
    /// Number of users that need the bytes to stay put right now. A reader adds 1 in
    /// `get_many` and removes it after its read. An insert holds 1 while it writes.
    /// `reserve()` never takes a slot with `pins > 0`.
    pins: u32,
    state: State,
}

/// Everything that needs the lock. It has three views of the same slots; they must always
/// agree (every change below happens while the mutex is held):
///
/// ```text
///   map   block 92 ─▶ slot 2          "where is this block?"       (only Ready slots)
///   free  [7, 5]                      "which slots are empty?"      (only Free slots)
///   list  head ⇄ 4 ⇄ 0 ⇄ 2 ⇄ 1 ⇄ 3 tail    "who was used when?"    (only Ready slots)
///         newest                 oldest
/// ```
///
/// The list is doubly linked through `Slot::prev` / `Slot::next` (slot numbers, not
/// pointers). That makes "move to front" and "remove from the middle" cost O(1).
struct Inner {
    /// Block number -> slot number. Contains exactly the `Ready` slots.
    map: HashMap<u64, u32>,
    /// All slots, indexed by slot number. The length never changes after `create`.
    slots: Vec<Slot>,
    /// Numbers of the `Free` slots (used as a stack).
    free: Vec<u32>,
    /// Most recently used slot.
    head: u32,
    /// Least recently used slot. This is where eviction starts looking.
    tail: u32,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Inner {
    /// Cuts slot `s` out of the LRU list and joins its two neighbours together:
    ///
    /// ```text
    ///   before:  prev ⇄ s ⇄ next        after:  prev ⇄ next        (s: prev = next = NONE)
    /// ```
    /// If `s` was the head (no `prev`), `next` becomes the head. If it was the tail
    /// (no `next`), `prev` becomes the tail.
    fn unlink(&mut self, s: u32) {
        let (prev, next) = (self.slots[s as usize].prev, self.slots[s as usize].next);
        if prev != NONE {
            self.slots[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != NONE {
            self.slots[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.slots[s as usize].prev = NONE;
        self.slots[s as usize].next = NONE;
    }

    /// Puts slot `s` (which must not be in the list now) at the head: "used just now".
    /// "Touch" = `unlink(s)` followed by `push_front(s)`.
    fn push_front(&mut self, s: u32) {
        self.slots[s as usize].prev = NONE;
        self.slots[s as usize].next = self.head;
        if self.head != NONE {
            self.slots[self.head as usize].prev = s;
        }
        self.head = s;
        if self.tail == NONE {
            self.tail = s;
        }
    }

    /// Finds a slot to write into and takes it out of circulation. Two cases:
    ///
    /// 1. A `Free` slot exists: use it.
    /// 2. The cache is full: walk the list from the tail (oldest) towards the head and take
    ///    the first slot that is `Ready` and has `pins == 0`. Its old block is forgotten
    ///    (removed from the list and the map) and that is the eviction. Pinned slots are
    ///    skipped, so a reader never loses its bytes under it.
    ///
    /// Returns `None` if every slot is pinned or being filled; the caller then just does
    /// not cache this block.
    ///
    /// On return the slot is in neither the list, the map, nor `free`. The caller must set
    /// it to `Filling` (while writing) and then to `Ready` or back to `Free`.
    fn reserve(&mut self) -> Option<u32> {
        if let Some(s) = self.free.pop() {
            return Some(s);
        }
        let mut cur = self.tail;
        while cur != NONE {
            let slot = &self.slots[cur as usize];
            if slot.pins == 0 && slot.state == State::Ready {
                let block = slot.block;
                self.unlink(cur);
                self.map.remove(&block);
                self.evictions += 1;
                return Some(cur);
            }
            cur = slot.prev;
        }
        None
    }
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct CacheStats {
    pub capacity_blocks: u64,
    pub used_blocks: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

pub struct BlockCache {
    file: Option<File>,
    block_size: usize,
    inner: Mutex<Inner>,
}

impl BlockCache {
    /// Creates (or empties) the cache file `path`, sized for `max_bytes`. With less than one
    /// block of room the cache holds nothing.
    pub fn create(path: &Path, max_bytes: u64, block_size: usize) -> std::io::Result<Self> {
        let n_slots = (max_bytes / block_size as u64).min(u32::MAX as u64 - 1) as usize;
        let file = if n_slots > 0 {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)?;
            f.set_len(n_slots as u64 * block_size as u64)?;
            Some(f)
        } else {
            None
        };
        let slots = (0..n_slots)
            .map(|_| Slot {
                block: 0,
                len: 0,
                prev: NONE,
                next: NONE,
                pins: 0,
                state: State::Free,
            })
            .collect();
        Ok(Self {
            file,
            block_size,
            inner: Mutex::new(Inner {
                map: HashMap::new(),
                slots,
                free: (0..n_slots as u32).rev().collect(),
                head: NONE,
                tail: NONE,
                hits: 0,
                misses: 0,
                evictions: 0,
            }),
        })
    }

    /// Returns the cached blocks among `blocks`, and the blocks that are not cached.
    /// Cached blocks count as used now.
    ///
    /// Three phases, so the lock is never held during disk reads:
    /// 1. (locked) for each block found `Ready`: pin its slot, move it to the list head,
    ///    count a hit. Otherwise count a miss.
    /// 2. (unlocked) read the bytes of the pinned slots from the file. The pin guarantees
    ///    no `insert` can reuse the slot meanwhile.
    /// 3. (locked) remove the pins.
    pub fn get_many(&self, blocks: &[u64]) -> std::io::Result<(Vec<(u64, Bytes)>, Vec<u64>)> {
        // (block number, slot number, bytes stored in the slot)
        let mut pinned: Vec<(u64, u32, u32)> = Vec::new();
        let mut missing = Vec::new();
        {
            let mut g = self.inner.lock().unwrap();
            for b in blocks {
                match g.map.get(b).copied() {
                    Some(s) if g.slots[s as usize].state == State::Ready => {
                        g.slots[s as usize].pins += 1;
                        let len = g.slots[s as usize].len;
                        g.unlink(s);
                        g.push_front(s);
                        g.hits += 1;
                        pinned.push((*b, s, len));
                    }
                    _ => {
                        g.misses += 1;
                        missing.push(*b);
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(pinned.len());
        let mut result: std::io::Result<()> = Ok(());
        for (b, s, len) in &pinned {
            let mut buf = vec![0u8; *len as usize];
            let r = self
                .file
                .as_ref()
                .expect("a slot exists only if there is a file")
                .read_exact_at(&mut buf, *s as u64 * self.block_size as u64);
            match r {
                Ok(()) => out.push((*b, Bytes::from(buf))),
                Err(e) => result = Err(e),
            }
        }
        {
            let mut g = self.inner.lock().unwrap();
            for (_, s, _) in &pinned {
                g.slots[*s as usize].pins -= 1;
            }
        }
        result.map(|_| (out, missing))
    }

    /// Puts a block in the cache. Does nothing if the block is already there, or if every slot
    /// is in use by a reader.
    ///
    /// Also three phases:
    /// 1. (locked) already cached? Just touch it and stop. Otherwise `reserve()` a slot
    ///    (free, or the evicted oldest one) and mark it `Filling` with one pin.
    /// 2. (unlocked) write the bytes into the file at the slot's offset.
    /// 3. (locked) success: fill in `block`/`len`, mark `Ready`, add to the map and to the
    ///    list head. Failure: mark `Free` and return the slot to the free stack. The old
    ///    block that was evicted in phase 1 stays forgotten, which is fine for a cache.
    ///
    /// Note: two inserts of the same new block at the same moment could both pass phase 1
    /// and fill two slots. The fetcher normally avoids this (one task fetches a given block
    /// at a time), so it is not handled here.
    pub fn insert(&self, block: u64, data: &[u8]) -> std::io::Result<()> {
        let Some(file) = self.file.as_ref() else {
            return Ok(());
        };
        debug_assert!(data.len() <= self.block_size);
        let slot = {
            let mut g = self.inner.lock().unwrap();
            if let Some(s) = g.map.get(&block).copied() {
                g.unlink(s);
                g.push_front(s);
                return Ok(());
            }
            let Some(s) = g.reserve() else {
                return Ok(());
            };
            g.slots[s as usize].state = State::Filling;
            g.slots[s as usize].pins = 1;
            s
        };
        let written = file.write_all_at(data, slot as u64 * self.block_size as u64);
        let mut g = self.inner.lock().unwrap();
        match written {
            Ok(()) => {
                let sl = &mut g.slots[slot as usize];
                sl.block = block;
                sl.len = data.len() as u32;
                sl.state = State::Ready;
                sl.pins = 0;
                g.map.insert(block, slot);
                g.push_front(slot);
                Ok(())
            }
            Err(e) => {
                let sl = &mut g.slots[slot as usize];
                sl.state = State::Free;
                sl.pins = 0;
                g.free.push(slot);
                Err(e)
            }
        }
    }

    pub fn stats(&self) -> CacheStats {
        let g = self.inner.lock().unwrap();
        CacheStats {
            capacity_blocks: g.slots.len() as u64,
            used_blocks: g.map.len() as u64,
            hits: g.hits,
            misses: g.misses,
            evictions: g.evictions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(slots: u64) -> (BlockCache, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let c = BlockCache::create(&dir.path().join("c"), slots * 8, 8).unwrap();
        (c, dir)
    }

    #[test]
    fn evicts_least_recently_used() {
        let (c, _d) = cache(2);
        c.insert(1, &[1; 8]).unwrap();
        c.insert(2, &[2; 8]).unwrap();
        // touch block 1, so block 2 is now the oldest
        let (hits, miss) = c.get_many(&[1]).unwrap();
        assert_eq!(hits[0].1.as_ref(), &[1; 8]);
        assert!(miss.is_empty());
        c.insert(3, &[3; 8]).unwrap();
        let (hits, miss) = c.get_many(&[1, 2, 3]).unwrap();
        assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), vec![1, 3]);
        assert_eq!(miss, vec![2]);
        assert_eq!(c.stats().evictions, 1);
        assert_eq!(c.stats().used_blocks, 2);
    }

    #[test]
    fn short_last_block_and_reinsert() {
        let (c, _d) = cache(2);
        c.insert(9, &[7; 3]).unwrap();
        c.insert(9, &[7; 3]).unwrap();
        let (hits, _) = c.get_many(&[9]).unwrap();
        assert_eq!(hits[0].1.as_ref(), &[7; 3]);
        assert_eq!(c.stats().used_blocks, 1);
    }

    #[test]
    fn zero_capacity_holds_nothing() {
        let (c, _d) = cache(0);
        c.insert(1, &[1; 8]).unwrap();
        let (hits, miss) = c.get_many(&[1]).unwrap();
        assert!(hits.is_empty());
        assert_eq!(miss, vec![1]);
    }

    #[test]
    fn many_blocks_keep_their_bytes() {
        let (c, _d) = cache(16);
        for b in 0..100u64 {
            c.insert(b, &[b as u8; 8]).unwrap();
        }
        let all: Vec<u64> = (0..100).collect();
        let (hits, miss) = c.get_many(&all).unwrap();
        assert_eq!(hits.len(), 16);
        assert_eq!(miss.len(), 84);
        for (b, data) in hits {
            assert_eq!(data.as_ref(), &[b as u8; 8]);
            assert!(b >= 84, "only the 16 newest blocks stay");
        }
    }
}
