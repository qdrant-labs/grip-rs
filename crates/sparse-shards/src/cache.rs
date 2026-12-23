//! Saves and loads the result of `assign_shards`, which is slow at large scale.
//!
//! File format (all numbers little endian):
//!
//! ```text
//! magic          8 bytes   "SHRDASGN"
//! version        u32       ASSIGNMENT_VERSION
//! n_docs         u64 \
//! count          u64  |    the settings the assignment was made with
//! replicas       u64  |
//! prune_n        u64  |
//! seed           u64 /
//! fallback       u64       documents placed by the hash fallback
//! n_leaders      u64
//! leaders        n_leaders x u32
//! for each of `count` shards:
//!   len          u32
//!   members      len x u32
//! ```

use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

const MAGIC: &[u8; 8] = b"SHRDASGN";

/// Increase this number when the assignment logic changes, so that old files are not reused.
pub const ASSIGNMENT_VERSION: u32 = 1;

/// The settings that decide the assignment. A cache file is only used if all of them match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssignmentKey {
    pub n_docs: u64,
    pub count: u64,
    pub replicas: u64,
    pub seed: u64,
    pub prune_n: u64,
}

/// The file name of the cached assignment of a document set (`stem` names the document file).
pub fn assignment_file_name(stem: &str, key: AssignmentKey) -> String {
    format!(
        "{stem}-n{}-s{}-r{}-p{}-seed{}.assign",
        key.n_docs, key.count, key.replicas, key.prune_n, key.seed
    )
}

pub struct Assignment {
    pub members: Vec<Vec<u32>>,
    pub leader_points: Vec<u32>,
    pub fallback: usize,
}

pub fn save_assignment(
    path: &Path,
    key: AssignmentKey,
    members: &[Vec<u32>],
    leader_points: &[u32],
    fallback: usize,
) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Write to a temporary file first, so that an interrupted run never leaves a broken file.
    let tmp = path.with_extension("tmp");
    let mut w = BufWriter::new(File::create(&tmp)?);
    w.write_all(MAGIC)?;
    w.write_all(&ASSIGNMENT_VERSION.to_le_bytes())?;
    for n in [
        key.n_docs,
        key.count,
        key.replicas,
        key.prune_n,
        key.seed,
        fallback as u64,
    ] {
        w.write_all(&n.to_le_bytes())?;
    }
    w.write_all(&(leader_points.len() as u64).to_le_bytes())?;
    for l in leader_points {
        w.write_all(&l.to_le_bytes())?;
    }
    for m in members {
        w.write_all(&(m.len() as u32).to_le_bytes())?;
        for d in m {
            w.write_all(&d.to_le_bytes())?;
        }
    }
    w.flush()?;
    drop(w);
    std::fs::rename(tmp, path)
}

/// A reader over the bytes of the file. Every read checks that enough bytes are left.
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|e| *e <= self.bytes.len())
            .ok_or_else(|| "assignment file is truncated".to_string())?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Returns `Ok(None)` if there is no file, or if it was made with other settings.
/// Returns an error if the file exists but is broken.
pub fn load_assignment(path: &Path, key: AssignmentKey) -> Result<Option<Assignment>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let mut bytes = Vec::new();
    BufReader::new(File::open(path).map_err(|e| e.to_string())?)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let mut r = Reader {
        bytes: &bytes,
        pos: 0,
    };

    if r.take(8)? != MAGIC {
        return Err(format!("{} is not an assignment file", path.display()));
    }
    if r.u32()? != ASSIGNMENT_VERSION {
        return Ok(None);
    }
    let found = AssignmentKey {
        n_docs: r.u64()?,
        count: r.u64()?,
        replicas: r.u64()?,
        prune_n: r.u64()?,
        seed: r.u64()?,
    };
    if found != key {
        return Ok(None);
    }
    let fallback = r.u64()? as usize;
    let n_leaders = r.u64()? as usize;
    let mut leader_points = Vec::with_capacity(n_leaders);
    for _ in 0..n_leaders {
        leader_points.push(r.u32()?);
    }
    let mut members = Vec::with_capacity(key.count as usize);
    for _ in 0..key.count {
        let len = r.u32()? as usize;
        let mut m = Vec::with_capacity(len);
        for _ in 0..len {
            m.push(r.u32()?);
        }
        members.push(m);
    }
    Ok(Some(Assignment {
        members,
        leader_points,
        fallback,
    }))
}
