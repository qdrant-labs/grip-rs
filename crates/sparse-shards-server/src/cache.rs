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

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Free,
    /// Reserved by an insert that is still writing. Not visible to readers.
    Filling,
    Ready,
}

struct Slot {
    block: u64,
    len: u32,
    prev: u32,
    next: u32,
    pins: u32,
    state: State,
}

struct Inner {
    map: HashMap<u64, u32>,
    slots: Vec<Slot>,
    free: Vec<u32>,
    /// Most recently used slot.
    head: u32,
    /// Least recently used slot.
    tail: u32,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Inner {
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

    /// Finds a slot to write into: a free one, or the least recently used one nobody reads.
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
    pub fn get_many(&self, blocks: &[u64]) -> std::io::Result<(Vec<(u64, Bytes)>, Vec<u64>)> {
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
