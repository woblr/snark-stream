//! snark-stream: polynomials an evaluator reads from RAM or from a scratch file.

use std::borrow::Cow;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use group::ff::PrimeField;

use super::{Basis, Polynomial};

/// Values converted per read or write, so that moving a polynomial does not hold a second
/// full copy of it as bytes.
const CHUNK: usize = 1 << 13;

/// The values of a polynomial, in RAM or in a scratch file as `PrimeField::to_repr`
/// records. Cloning one that is on disk shares the file.
#[derive(Clone, Debug)]
pub(crate) enum Column<'a, F: Clone, B: Clone> {
    Resident(Cow<'a, Polynomial<F, B>>),
    Spilled { file: Arc<File>, len: usize },
}

impl<F: Clone, B: Clone> From<Polynomial<F, B>> for Column<'_, F, B> {
    fn from(poly: Polynomial<F, B>) -> Self {
        Column::Resident(Cow::Owned(poly))
    }
}

impl<'a, F: Clone, B: Clone> From<&'a Polynomial<F, B>> for Column<'a, F, B> {
    fn from(poly: &'a Polynomial<F, B>) -> Self {
        Column::Resident(Cow::Borrowed(poly))
    }
}

impl<F: Clone, B: Clone> Column<'_, F, B> {
    /// The same column without copying its values.
    pub(crate) fn borrowed(&self) -> Column<'_, F, B> {
        match self {
            Column::Resident(poly) => Column::Resident(Cow::Borrowed(&**poly)),
            Column::Spilled { file, len } => Column::Spilled {
                file: file.clone(),
                len: *len,
            },
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Column::Resident(poly) => poly.len(),
            Column::Spilled { len, .. } => *len,
        }
    }

    pub(crate) fn is_spilled(&self) -> bool {
        matches!(self, Column::Spilled { .. })
    }
}

impl<F: PrimeField, B: Basis> Column<'_, F, B> {
    /// Keep `poly` in a scratch file in `dir`, or in RAM if there is no `dir`.
    pub(crate) fn store(poly: Polynomial<F, B>, dir: Option<&Path>) -> io::Result<Self> {
        match dir {
            Some(dir) => Self::spill(&poly, dir),
            None => Ok(poly.into()),
        }
    }

    pub(crate) fn spill(poly: &Polynomial<F, B>, dir: &Path) -> io::Result<Self> {
        let file = scratch_file(dir)?;
        let width = F::Repr::default().as_ref().len();
        let mut buf = vec![0u8; poly.len().min(CHUNK) * width];
        for (n, values) in poly.chunks(CHUNK).enumerate() {
            let bytes = &mut buf[..values.len() * width];
            for (value, record) in values.iter().zip(bytes.chunks_exact_mut(width)) {
                record.copy_from_slice(value.to_repr().as_ref());
            }
            write_back_at(&file, bytes, (n * CHUNK * width) as u64)?;
        }
        Ok(Column::Spilled {
            file: Arc::new(file),
            len: poly.len(),
        })
    }
}

/// `count` of the `len` values in `file` from index `start` on, wrapping around at the end.
pub(crate) fn read_window<F: PrimeField>(
    file: &File,
    len: usize,
    start: usize,
    count: usize,
) -> io::Result<Vec<F>> {
    let mut out = Vec::with_capacity(count);
    let mut cur = start % len;
    while out.len() < count {
        let run = (count - out.len()).min(len - cur);
        read_into(file, cur, run, &mut out)?;
        cur = (cur + run) % len;
    }
    Ok(out)
}

/// Append `count` records of `file` from record `start` on.
fn read_into<F: PrimeField>(
    file: &File,
    start: usize,
    count: usize,
    out: &mut Vec<F>,
) -> io::Result<()> {
    let width = F::Repr::default().as_ref().len();
    let mut buf = vec![0u8; count.min(CHUNK) * width];
    let end = start + count;
    for start in (start..end).step_by(CHUNK) {
        let bytes = &mut buf[..(end - start).min(CHUNK) * width];
        file.read_exact_at(bytes, (start * width) as u64)?;
        for record in bytes.chunks_exact(width) {
            let mut repr = F::Repr::default();
            repr.as_mut().copy_from_slice(record);
            let value: Option<F> = F::from_repr(repr).into();
            out.push(value.ok_or(io::ErrorKind::InvalidData)?);
        }
    }
    Ok(())
}

/// Open a new, private scratch file in `dir` that vanishes when it is closed: the
/// name is unique, so provers sharing a directory cannot touch each other's data,
/// and it is unlinked at once, so its space is reclaimed even after an OOM kill.
fn scratch_file(dir: &Path) -> io::Result<File> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("zk_ooc_{}_{}.bin", std::process::id(), id));
        match std::fs::OpenOptions::new()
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

/// `write_all_at`, without leaving the data to pile up as dirty pages: those count
/// against a memory cgroup and cannot be reclaimed until written, so they can get a
/// process killed that is itself using next to nothing. See `write_back_at` in
/// `halo2-stream`, which this copies because it has to build with Rust 1.60.
fn write_back_at(file: &File, bytes: &[u8], offset: u64) -> io::Result<()> {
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
#[allow(unsafe_code)]
fn sync_range(file: &File, start: u64, end: u64, flags: libc::c_uint) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    // SAFETY: a system call on an open descriptor that touches no memory of ours.
    let rc = unsafe {
        libc::sync_file_range(file.as_raw_fd(), start as i64, (end - start) as i64, flags)
    };
    if rc == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    match error.raw_os_error() {
        // Not every kernel or filesystem has it, and the data is written either way.
        Some(libc::ENOSYS) | Some(libc::EINVAL) | Some(libc::ESPIPE) => Ok(()),
        _ => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use group::ff::Field;
    use pasta_curves::pallas;
    use rand_core::OsRng;

    use super::{read_window, Column, CHUNK};
    use crate::poly::EvaluationDomain;

    #[test]
    fn windows_wrap_around() {
        let domain = EvaluationDomain::<pallas::Base>::new(1, 14);
        let mut poly = domain.empty_lagrange();
        for value in poly.iter_mut() {
            *value = pallas::Base::random(OsRng);
        }
        let len = poly.len();
        let file = match Column::spill(&poly, &std::env::temp_dir()).unwrap() {
            Column::Spilled { file, .. } => file,
            Column::Resident(_) => unreachable!(),
        };
        for (start, count) in [
            (0, len),
            (5, 1),
            (3, CHUNK + 7),
            (len - 2, 9),
            (len + 1, len),
        ] {
            let expected: Vec<_> = (0..count).map(|i| poly[(start + i) % len]).collect();
            let window: Vec<pallas::Base> = read_window(&file, len, start, count).unwrap();
            assert_eq!(window, expected);
        }
    }
}
