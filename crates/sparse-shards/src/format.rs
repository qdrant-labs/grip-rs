//! The packed index: two files that live next to each other on object storage.
//!
//! `headers.bin` is small. A server reads it once at startup and keeps it. It holds the summary
//! of every shard (used to rank shards for a query) and the directory of the shard file.
//! `shards.bin` is big. It holds every shard, one after the other, in the order chosen by the
//! shard ordering. A server reads only the byte ranges of the shards a query needs.
//!
//! All numbers are little endian.
//!
//! ```text
//! headers.bin
//!   magic            8 bytes   "SHRDHDR1"
//!   version          u32
//!   n_docs           u64
//!   vocab_size       u32
//!   n_shards         u32
//!   block_size       u32       bytes, the unit of reads and of the server cache
//!   shard_file_size  u64
//!   directory        n_shards x { offset u64, len u32, n_docs u32 }   (by shard id)
//!   summary offsets  (n_shards + 1) x u64                             (positions in the arrays below)
//!   summary indices  nnz x u32
//!   summary values   nnz x f32
//!
//! shards.bin   (one record per shard, at the offset given by the directory)
//!   n_docs u32, then for each document:
//!     doc_id u32, len u32, len x u32 term ids, len x f32 weights
//! ```

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use grip_rs::SparseVector;

pub const HEADER_MAGIC: &[u8; 8] = b"SHRDHDR1";
pub const FORMAT_VERSION: u32 = 1;
pub const BLOCK_SIZE: u32 = 16384;
pub const HEADERS_FILE: &str = "headers.bin";
pub const SHARDS_FILE: &str = "shards.bin";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardEntry {
    pub offset: u64,
    pub len: u32,
    pub n_docs: u32,
}

#[derive(Debug, Clone)]
pub struct Header {
    pub n_docs: u64,
    pub vocab_size: u32,
    pub block_size: u32,
    pub shard_file_size: u64,
    /// Where each shard sits in the shard file, indexed by shard id.
    pub directory: Vec<ShardEntry>,
    /// The summary of each shard, indexed by shard id.
    pub summaries: Vec<SparseVector>,
}

impl Header {
    pub fn n_shards(&self) -> usize {
        self.directory.len()
    }

    pub fn encode(&self) -> Vec<u8> {
        let nnz: usize = self.summaries.iter().map(|s| s.indices.len()).sum();
        let mut out = Vec::with_capacity(
            48 + self.directory.len() * 16 + (self.summaries.len() + 1) * 8 + nnz * 8,
        );
        out.extend_from_slice(HEADER_MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.n_docs.to_le_bytes());
        out.extend_from_slice(&self.vocab_size.to_le_bytes());
        out.extend_from_slice(&(self.directory.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.block_size.to_le_bytes());
        out.extend_from_slice(&self.shard_file_size.to_le_bytes());
        for e in &self.directory {
            out.extend_from_slice(&e.offset.to_le_bytes());
            out.extend_from_slice(&e.len.to_le_bytes());
            out.extend_from_slice(&e.n_docs.to_le_bytes());
        }
        let mut offset: u64 = 0;
        out.extend_from_slice(&offset.to_le_bytes());
        for s in &self.summaries {
            offset += s.indices.len() as u64;
            out.extend_from_slice(&offset.to_le_bytes());
        }
        for s in &self.summaries {
            for i in &s.indices {
                out.extend_from_slice(&i.to_le_bytes());
            }
        }
        for s in &self.summaries {
            for v in &s.values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Cursor { bytes, pos: 0 };
        if r.take(8)? != HEADER_MAGIC {
            return Err("not a shard header file (bad magic)".into());
        }
        let version = r.u32()?;
        if version != FORMAT_VERSION {
            return Err(format!(
                "unsupported header version {version}, expected {FORMAT_VERSION}"
            ));
        }
        let n_docs = r.u64()?;
        let vocab_size = r.u32()?;
        let n_shards = r.u32()? as usize;
        let block_size = r.u32()?;
        let shard_file_size = r.u64()?;
        if block_size == 0 {
            return Err("block size is zero".into());
        }
        let mut directory = Vec::with_capacity(n_shards);
        for _ in 0..n_shards {
            let offset = r.u64()?;
            let len = r.u32()?;
            let n_docs = r.u32()?;
            if offset + len as u64 > shard_file_size {
                return Err("a shard lies outside the shard file".into());
            }
            directory.push(ShardEntry {
                offset,
                len,
                n_docs,
            });
        }
        let mut offsets = Vec::with_capacity(n_shards + 1);
        for _ in 0..=n_shards {
            offsets.push(r.u64()? as usize);
        }
        let nnz = *offsets.last().unwrap();
        if offsets.windows(2).any(|w| w[0] > w[1]) {
            return Err("summary offsets are not increasing".into());
        }
        let index_bytes = r.take(nnz * 4)?;
        let value_bytes = r.take(nnz * 4)?;
        if r.pos != bytes.len() {
            return Err("extra bytes at the end of the header file".into());
        }
        let mut summaries = Vec::with_capacity(n_shards);
        for w in offsets.windows(2) {
            let (a, b) = (w[0], w[1]);
            let indices: Vec<u32> = index_bytes[a * 4..b * 4]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let values: Vec<f32> = value_bytes[a * 4..b * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            if indices.iter().any(|i| *i >= vocab_size) {
                return Err("a summary has a term id outside the vocabulary".into());
            }
            summaries.push(SparseVector::new(indices, values)?);
        }
        Ok(Self {
            n_docs,
            vocab_size,
            block_size,
            shard_file_size,
            directory,
            summaries,
        })
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("header is too large")?;
        if end > self.bytes.len() {
            return Err("header file is cut short".into());
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Size in bytes of an encoded shard. Matches `compute_shard_bytes` in `shards.rs`.
pub fn shard_encoded_len(members: &[u32], vectors: &[SparseVector]) -> usize {
    4 + members
        .iter()
        .map(|d| 8 + vectors[*d as usize].bytes_size())
        .sum::<usize>()
}

pub fn encode_shard(members: &[u32], vectors: &[SparseVector], out: &mut Vec<u8>) {
    out.extend_from_slice(&(members.len() as u32).to_le_bytes());
    for d in members {
        let v = &vectors[*d as usize];
        out.extend_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&(v.indices.len() as u32).to_le_bytes());
        for i in &v.indices {
            out.extend_from_slice(&i.to_le_bytes());
        }
        for w in &v.values {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
}

/// One document inside an encoded shard. Terms and weights are still bytes: no copy is made.
pub struct EncodedDoc<'a> {
    pub id: u32,
    pub len: usize,
    indices: &'a [u8],
    values: &'a [u8],
}

impl EncodedDoc<'_> {
    /// Dot product with a query. Both term lists must be sorted, as `SparseVector` guarantees.
    pub fn dot(&self, query: &SparseVector) -> f32 {
        let (mut i, mut j) = (0, 0);
        let mut sum = 0.0_f32;
        while i < self.len && j < query.indices.len() {
            let term = u32::from_le_bytes(self.indices[i * 4..i * 4 + 4].try_into().unwrap());
            match term.cmp(&query.indices[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    let w = f32::from_le_bytes(self.values[i * 4..i * 4 + 4].try_into().unwrap());
                    sum += w * query.values[j];
                    i += 1;
                    j += 1;
                }
            }
        }
        sum
    }

    pub fn to_vector(&self) -> SparseVector {
        let indices = self
            .indices
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let values = self
            .values
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        SparseVector { indices, values }
    }
}

/// Calls `f` for every document of an encoded shard.
pub fn for_each_doc(bytes: &[u8], mut f: impl FnMut(EncodedDoc<'_>)) -> Result<(), String> {
    let mut r = Cursor { bytes, pos: 0 };
    let n = r.u32()?;
    for _ in 0..n {
        let id = r.u32()?;
        let len = r.u32()? as usize;
        let indices = r.take(len * 4)?;
        let values = r.take(len * 4)?;
        f(EncodedDoc {
            id,
            len,
            indices,
            values,
        });
    }
    if r.pos != bytes.len() {
        return Err("extra bytes at the end of a shard".into());
    }
    Ok(())
}

/// Writes `headers.bin` and `shards.bin` into `dir`.
///
/// `order` is the order of the shards in the file, `positions[shard]` the offset of each shard
/// (as given by `lay_shards`), and `summaries[shard]` its summary.
pub fn write_index(
    dir: &Path,
    vectors: &[SparseVector],
    members: &[Vec<u32>],
    summaries: &[SparseVector],
    order: &[u32],
    positions: &[usize],
    vocab_size: usize,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let err = |what: &str, e: std::io::Error| format!("{what}: {e}");

    let shards_path = dir.join(SHARDS_FILE);
    let mut w = BufWriter::with_capacity(
        1 << 20,
        File::create(&shards_path).map_err(|e| err("cannot create the shard file", e))?,
    );
    let mut directory = vec![
        ShardEntry {
            offset: 0,
            len: 0,
            n_docs: 0
        };
        members.len()
    ];
    let mut offset: u64 = 0;
    let mut buf: Vec<u8> = Vec::new();
    for shard in order {
        let s = *shard as usize;
        if positions[s] as u64 != offset {
            return Err(format!(
                "shard {s} should start at {} but the layout says {}",
                offset, positions[s]
            ));
        }
        buf.clear();
        encode_shard(&members[s], vectors, &mut buf);
        debug_assert_eq!(buf.len(), shard_encoded_len(&members[s], vectors));
        w.write_all(&buf)
            .map_err(|e| err("cannot write a shard", e))?;
        directory[s] = ShardEntry {
            offset,
            len: buf.len() as u32,
            n_docs: members[s].len() as u32,
        };
        offset += buf.len() as u64;
    }
    w.flush()
        .map_err(|e| err("cannot write the shard file", e))?;

    let header = Header {
        n_docs: vectors.len() as u64,
        vocab_size: vocab_size as u32,
        block_size: BLOCK_SIZE,
        shard_file_size: offset,
        directory,
        summaries: summaries.to_vec(),
    };
    std::fs::write(dir.join(HEADERS_FILE), header.encode())
        .map_err(|e| err("cannot write the header file", e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sv(i: &[u32], v: &[f32]) -> SparseVector {
        SparseVector::new(i.to_vec(), v.to_vec()).unwrap()
    }

    #[test]
    fn header_round_trip() {
        let h = Header {
            n_docs: 7,
            vocab_size: 100,
            block_size: BLOCK_SIZE,
            shard_file_size: 500,
            directory: vec![
                ShardEntry {
                    offset: 0,
                    len: 200,
                    n_docs: 3,
                },
                ShardEntry {
                    offset: 200,
                    len: 300,
                    n_docs: 4,
                },
            ],
            summaries: vec![sv(&[1, 5], &[0.5, 1.0]), sv(&[], &[])],
        };
        let d = Header::decode(&h.encode()).unwrap();
        assert_eq!(d.n_docs, 7);
        assert_eq!(d.directory, h.directory);
        assert_eq!(d.summaries[0].indices, vec![1, 5]);
        assert!(d.summaries[1].indices.is_empty());
        assert!(Header::decode(&h.encode()[..20]).is_err());
    }

    #[test]
    fn shard_round_trip_and_size() {
        let vectors = vec![
            sv(&[1, 4], &[1.0, 2.0]),
            sv(&[2], &[3.0]),
            sv(&[1, 2, 9], &[1.0, 1.0, 1.0]),
        ];
        let members = vec![0u32, 2];
        let mut buf = vec![];
        encode_shard(&members, &vectors, &mut buf);
        assert_eq!(buf.len(), shard_encoded_len(&members, &vectors));
        let q = sv(&[1, 9], &[2.0, 1.0]);
        let mut got = vec![];
        for_each_doc(&buf, |d| got.push((d.id, d.dot(&q), d.to_vector().indices))).unwrap();
        assert_eq!(got, vec![(0, 2.0, vec![1, 4]), (2, 3.0, vec![1, 2, 9])]);
        assert!(for_each_doc(&buf[..buf.len() - 1], |_| {}).is_err());
    }
}
