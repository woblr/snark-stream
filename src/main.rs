//! Demo: out-of-core MSM (and the KZG commitment built on it) against a base set
//! bigger than the memory budget.
//!
//!   gen      <log_n> <dir>           write 2^log_n bases + scalars to <dir>
//!   incore   <log_n> <dir>           load them all, arkworks MSM (OOMs under a tight cgroup)
//!   ooc      <log_n> <dir> [block]   streaming msm_ooc (survives; prints RSS)
//!   kzgincore <log_n> <dir>          in-RAM KZG commit over the same files (OOMs)
//!   kzgooc    <log_n> <dir> [block]  out-of-core KZG commit (survives; prints RSS)
//!
//! The point is to run the in-core and out-of-core forms under the same memory
//! cgroup and watch the in-core one get OOM-killed while the streaming one
//! finishes. The `kzg*` modes treat the base file as a powers-of-tau SRS and the
//! scalar file as polynomial coefficients: the commitment `Sum_i coeff_i * SRS_i`
//! is exactly what arkworks' deployed `KZG10::commit` computes (verified
//! bit-identical in `kzg::tests`), here run with the SRS streamed off disk.

use std::error::Error;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ark_bn254::{Fr, G1Affine, G1Projective};
use ark_ec::{AffineRepr, CurveGroup};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, Compress};

use snark_stream::kzg::{commit_incore, commit_ooc};
use snark_stream::msm::{msm_incore, msm_ooc};

const USAGE: &str = "usage: snark-stream gen|incore|ooc|kzgincore|kzgooc [log_n] [dir] [block]
  log_n  log2 of the MSM size, 0..=40 (default 20)
  dir    where the bases and scalars live (default /var/tmp)
  block  points per streamed block, ooc modes only (default 16384)";

/// Peak resident set in MB, or `None` where the platform does not expose it.
#[cfg(target_os = "linux")]
fn peak_rss_mb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024)
}

#[cfg(target_os = "macos")]
fn peak_rss_mb() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: `usage` is valid for writes, and is only read once getrusage reports
    // success, which means it filled the struct in.
    let usage = unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) != 0 {
            return None;
        }
        usage.assume_init()
    };
    // macOS reports ru_maxrss in bytes.
    Some(usage.ru_maxrss as u64 / (1024 * 1024))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn peak_rss_mb() -> Option<u64> {
    None
}

fn fingerprint(q: &G1Affine) -> String {
    let mut bytes = Vec::new();
    q.serialize_compressed(&mut bytes)
        .expect("serializing into a Vec cannot fail");
    bytes.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

fn base_path(dir: &Path) -> PathBuf {
    dir.join("ss_bases.bin")
}
fn scalar_path(dir: &Path) -> PathBuf {
    dir.join("ss_scalars.bin")
}

// Stream-write the files so generation itself stays O(1) in memory: bases are
// g, 2g, 3g, ... (distinct valid points, one addition each); scalars come from a
// fixed linear generator mod r, so they are full width like a real witness's and
// every window has work to do, yet identical on every run.
// Points are normalized a chunk at a time, sharing one field inversion per chunk.
fn gen(n: usize, dir: &Path) -> Result<(), Box<dyn Error>> {
    const CHUNK: usize = 1 << 12;
    let g = G1Affine::generator();
    let mut acc = G1Projective::from(g);
    let mut bw = BufWriter::new(File::create(base_path(dir))?);
    let mut sw = BufWriter::new(File::create(scalar_path(dir))?);
    let mut chunk = Vec::with_capacity(CHUNK);
    let mut scalar = Fr::from(1u64);
    let (mul, inc) = (-Fr::from(6364136223846793005u64), Fr::from(12345u64));
    let mut done = 0;
    while done < n {
        let this = CHUNK.min(n - done);
        chunk.clear();
        for _ in 0..this {
            chunk.push(acc);
            acc += g;
            scalar = scalar * mul + inc;
            scalar.serialize_uncompressed(&mut sw)?;
        }
        for p in G1Projective::normalize_batch(&chunk) {
            p.serialize_uncompressed(&mut bw)?;
        }
        done += this;
    }
    // Dropping a BufWriter swallows a failed final write (a full disk, say).
    bw.flush()?;
    sw.flush()?;
    println!("gen: wrote {n} bases + scalars to {}", dir.display());
    Ok(())
}

fn read_records<T: CanonicalDeserialize>(
    path: &Path,
    n: usize,
    size: usize,
) -> Result<Vec<T>, Box<dyn Error>> {
    let mut r = BufReader::new(File::open(path)?);
    let mut out = Vec::with_capacity(n);
    let mut buf = vec![0u8; size];
    for _ in 0..n {
        r.read_exact(&mut buf)?;
        out.push(T::deserialize_uncompressed_unchecked(&buf[..])?);
    }
    Ok(out)
}

fn read_inputs(dir: &Path, n: usize) -> Result<(Vec<G1Affine>, Vec<Fr>), Box<dyn Error>> {
    let base_sz = G1Affine::generator().serialized_size(Compress::No);
    let scalar_sz = Fr::from(0u64).serialized_size(Compress::No);
    Ok((
        read_records(&base_path(dir), n, base_sz)?,
        read_records(&scalar_path(dir), n, scalar_sz)?,
    ))
}

#[derive(Clone, Copy)]
enum Mode {
    Gen,
    Incore,
    Ooc,
    KzgIncore,
    KzgOoc,
}

struct Args {
    mode: Mode,
    log_n: u32,
    dir: PathBuf,
    block: usize,
}

/// Absent arguments take their defaults; malformed ones are an error, never
/// silently replaced (a mistyped size would otherwise run a different benchmark).
fn parse_args(args: &[String]) -> Result<Args, String> {
    let mode = match args.first().map(String::as_str) {
        Some("gen") => Mode::Gen,
        Some("incore") => Mode::Incore,
        Some("ooc") => Mode::Ooc,
        Some("kzgincore") => Mode::KzgIncore,
        Some("kzgooc") => Mode::KzgOoc,
        Some(other) => return Err(format!("unknown mode {other:?}")),
        None => return Err("missing mode".into()),
    };
    let log_n = match args.get(1) {
        None => 20,
        Some(s) => s
            .parse()
            .ok()
            .filter(|&k| k <= 40)
            .ok_or_else(|| format!("log_n must be an integer in 0..=40, got {s:?}"))?,
    };
    let dir = args.get(2).map_or("/var/tmp", String::as_str).into();
    let block = match (mode, args.get(3)) {
        (_, None) => 1 << 14,
        (Mode::Ooc | Mode::KzgOoc, Some(s)) => s
            .parse()
            .ok()
            .filter(|&b| b > 0)
            .ok_or_else(|| format!("block must be a positive integer, got {s:?}"))?,
        (_, Some(_)) => return Err("block only applies to ooc and kzgooc".into()),
    };
    if let Some(extra) = args.get(4) {
        return Err(format!("unexpected argument {extra:?}"));
    }
    Ok(Args {
        mode,
        log_n,
        dir,
        block,
    })
}

fn run(args: &Args) -> Result<(), Box<dyn Error>> {
    let (dir, log_n) = (args.dir.as_path(), args.log_n);
    let n = 1usize << log_n;
    let t = Instant::now();
    let ooc = |f: fn(&Path, &Path, usize, usize) -> io::Result<G1Affine>| {
        f(&base_path(dir), &scalar_path(dir), n, args.block)
    };
    let (label, size, out, point) = match args.mode {
        Mode::Gen => return gen(n, dir),
        Mode::Incore => {
            let (bases, scalars) = read_inputs(dir, n)?;
            let q = msm_incore(&bases, &scalars).into_affine();
            ("incore  n", format!("2^{log_n}"), "result", q)
        }
        Mode::Ooc => {
            let q = ooc(|b, s, n, block| Ok(msm_ooc(b, s, n, block)?.into_affine()))?;
            ("ooc     n", format!("2^{log_n}"), "result", q)
        }
        Mode::KzgIncore => {
            let (srs, coeffs) = read_inputs(dir, n)?;
            let c = commit_incore(&srs, &coeffs);
            ("kzgincore  deg", format!("2^{log_n}-1"), "commit", c)
        }
        Mode::KzgOoc => {
            let c = ooc(commit_ooc)?;
            ("kzgooc     deg", format!("2^{log_n}-1"), "commit", c)
        }
    };
    println!(
        "{label}={size}  time={:.2}s  peakRSS={} MB  {out}={}",
        t.elapsed().as_secs_f64(),
        peak_rss_mb().map_or("?".into(), |mb| mb.to_string()),
        fingerprint(&point)
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if matches!(args.first().map(String::as_str), Some("-h" | "--help")) {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let args = match parse_args(&args) {
        Ok(args) => args,
        Err(e) => {
            eprintln!("error: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = run(&args) {
        eprintln!("error: {e} (inputs in {})", args.dir.display());
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Args, String> {
        let args: Vec<String> = line.split_whitespace().map(String::from).collect();
        parse_args(&args)
    }

    #[test]
    fn absent_arguments_take_their_defaults() {
        let args = parse("ooc").unwrap();
        assert!(matches!(args.mode, Mode::Ooc));
        assert_eq!((args.log_n, args.block), (20, 1 << 14));
        assert_eq!(args.dir, Path::new("/var/tmp"));
    }

    #[test]
    fn given_arguments_are_used() {
        let args = parse("kzgooc 12 /data 512").unwrap();
        assert!(matches!(args.mode, Mode::KzgOoc));
        assert_eq!((args.log_n, args.block), (12, 512));
        assert_eq!(args.dir, Path::new("/data"));
    }

    #[test]
    fn malformed_arguments_are_rejected() {
        for line in [
            "",
            "oc",
            "ooc 2x",
            "ooc 41",
            "ooc -1",
            "ooc 12 /data 0",
            "ooc 12 /data many",
            "incore 12 /data 512",
            "ooc 12 /data 512 extra",
        ] {
            assert!(parse(line).is_err(), "accepted {line:?}");
        }
    }
}
