//! Raw 32-byte `Fr` records on disk, the format every scratch file here shares.
//!
//! Conversion goes through a small fixed buffer, so moving a large vector to or
//! from disk does not briefly hold a second full copy of it as bytes.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use halo2curves::bn256::Fr;
use halo2curves::serde::SerdeObject;

/// Serialized width of one `Fr` record (halo2curves raw layout).
pub(crate) const FR_SZ: usize = 32;

/// Records converted per read or write.
const CHUNK: usize = 1 << 13;

/// Read `count` records starting at record `off`.
pub(crate) fn read_at(f: &File, off: usize, count: usize) -> io::Result<Vec<Fr>> {
    let mut out = Vec::with_capacity(count);
    let mut buf = vec![0u8; count.min(CHUNK) * FR_SZ];
    while out.len() < count {
        let bytes = &mut buf[..(count - out.len()).min(CHUNK) * FR_SZ];
        f.read_exact_at(bytes, ((off + out.len()) * FR_SZ) as u64)?;
        out.extend(bytes.chunks_exact(FR_SZ).map(Fr::from_raw_bytes_unchecked));
    }
    Ok(out)
}

/// Write `f(i, vals[i])` for every `i` as consecutive records from record `off`.
pub(crate) fn write_mapped_at(
    file: &File,
    off: usize,
    vals: &[Fr],
    f: impl Fn(usize, Fr) -> Fr,
) -> io::Result<()> {
    let mut buf = vec![0u8; vals.len().min(CHUNK) * FR_SZ];
    for (n, chunk) in vals.chunks(CHUNK).enumerate() {
        let start = n * CHUNK;
        let bytes = &mut buf[..chunk.len() * FR_SZ];
        for (i, (v, rec)) in chunk.iter().zip(bytes.chunks_exact_mut(FR_SZ)).enumerate() {
            rec.copy_from_slice(&f(start + i, *v).to_raw_bytes());
        }
        file.write_all_at(bytes, ((off + start) * FR_SZ) as u64)?;
    }
    Ok(())
}

/// Write `vals` as consecutive records starting at record `off`.
pub(crate) fn write_at(file: &File, off: usize, vals: &[Fr]) -> io::Result<()> {
    write_mapped_at(file, off, vals, |_, v| v)
}

/// Open a new, private scratch file in `dir` that vanishes when it is closed.
///
/// The name is unique (process id plus a counter, and never an existing file), so
/// provers sharing a scratch directory cannot touch each other's data. The file is
/// unlinked as soon as it is open: its space is reclaimed however the process ends,
/// including the OOM kill an out-of-core prover is likeliest to meet.
pub fn scratch_file(dir: &Path) -> io::Result<File> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("ss_scratch_{}_{id}.bin", std::process::id()));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(f) => {
                std::fs::remove_file(&path)?;
                return Ok(f);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
}
