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
        write_back_at(file, bytes, ((off + start) * FR_SZ) as u64)?;
    }
    Ok(())
}

/// Write `vals` as consecutive records starting at record `off`.
pub(crate) fn write_at(file: &File, off: usize, vals: &[Fr]) -> io::Result<()> {
    write_mapped_at(file, off, vals, |_, v| v)
}

/// `write_all_at`, without leaving the data to pile up as dirty pages.
///
/// Those count against a memory cgroup, and unlike clean ones cannot be dropped to make
/// room. A disk slower than the prover lets them fill the limit, and the kernel then
/// kills a process that is itself using next to nothing. So writeback starts at once, and
/// each file waits for its previous few megabytes before going on.
pub fn write_back_at(file: &File, bytes: &[u8], offset: u64) -> io::Result<()> {
    file.write_all_at(bytes, offset)?;
    #[cfg(target_os = "linux")]
    {
        use libc::{
            SYNC_FILE_RANGE_WAIT_AFTER, SYNC_FILE_RANGE_WAIT_BEFORE, SYNC_FILE_RANGE_WRITE,
        };
        const WINDOW: u64 = 4 << 20;
        let end = offset + bytes.len() as u64;
        sync_range(file, offset, end, SYNC_FILE_RANGE_WRITE)?;
        if offset / WINDOW != end / WINDOW {
            let start = (offset / WINDOW).saturating_sub(1) * WINDOW;
            let wait = SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WAIT_AFTER;
            sync_range(file, start, end, wait | SYNC_FILE_RANGE_WRITE)?;
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn sync_range(file: &File, start: u64, end: u64, flags: libc::c_uint) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: a system call on an open descriptor that touches no memory of ours.
    let rc = unsafe {
        libc::sync_file_range(file.as_raw_fd(), start as i64, (end - start) as i64, flags)
    };
    if rc == 0 {
        return Ok(());
    }
    match io::Error::last_os_error() {
        // Not every kernel or filesystem has it, and the data is written either way.
        e if matches!(
            e.raw_os_error(),
            Some(libc::ENOSYS | libc::EINVAL | libc::ESPIPE)
        ) =>
        {
            Ok(())
        }
        e => Err(e),
    }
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
