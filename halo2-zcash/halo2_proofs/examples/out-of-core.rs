//! snark-stream: key generation and one proof with the polynomials in RAM or on disk,
//! for comparing their peak RSS. The proofs are the same.
//!
//!   out-of-core params <k> <params file>
//!   out-of-core ram|disk <k> <params file> [scratch dir] [chain|lookup]
//!
//! `chain` is an add/multiply chain with copy constraints; `lookup` also looks up a value
//! in every row, in a table that fills half the rows.
//!
//! The parameters are made once and read back, as that takes far longer than a proof.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    pasta::{EqAffine, Fp},
    plonk::*,
    poly::{commitment::Params, Rotation},
    transcript::{Blake2bRead, Blake2bWrite, Challenge255},
};
use rand_core::{impls, CryptoRng, Error as RandError, RngCore};

/// SplitMix64: the same blinding factors every time, so that proofs can be compared.
struct FixedRng(u64);

impl RngCore for FixedRng {
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        impls::fill_bytes_via_next(self, dest)
    }
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RandError> {
        self.fill_bytes(dest);
        Ok(())
    }
}

impl CryptoRng for FixedRng {}

/// The add/multiply chain with copy constraints of `benches/plonk.rs`, filling `2^k` rows.
#[derive(Clone)]
struct Chain {
    a: Value<Fp>,
    k: u32,
}

/// [`Chain`] and a range check of one more column in every row.
#[derive(Clone)]
struct ChainWithLookup(Chain);

#[derive(Clone)]
struct Config {
    advice: [Column<Advice>; 3],
    /// Selects `a * b = c` where it is one and `a + b = c` where it is zero.
    multiply: Column<Fixed>,
    enabled: Column<Fixed>,
}

impl Circuit<Fp> for Chain {
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Chain {
            a: Value::unknown(),
            k: self.k,
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Config {
        meta.set_minimum_degree(5);
        let config = Config {
            advice: [(); 3].map(|_| meta.advice_column()),
            multiply: meta.fixed_column(),
            enabled: meta.fixed_column(),
        };
        for column in config.advice {
            meta.enable_equality(column);
        }
        meta.create_gate("add or multiply", |meta| {
            let [a, b, c] = config
                .advice
                .map(|column| meta.query_advice(column, Rotation::cur()));
            let multiply = meta.query_fixed(config.multiply);
            let enabled = meta.query_fixed(config.enabled);
            let sum = a.clone() + b.clone();
            let product = a * b;
            vec![enabled * (sum.clone() + multiply * (product - sum) - c)]
        });
        config
    }

    fn synthesize(&self, config: Config, mut layouter: impl Layouter<Fp>) -> Result<(), Error> {
        let square = self.a.map(|a| a.square());
        let sum = self.a + square;
        for _ in 0..(1 << (self.k - 1)) - 4 {
            layouter.assign_region(
                || "square and add",
                |mut region| {
                    let mut cells = vec![];
                    for (row, values) in [[self.a, self.a, square], [self.a, square, sum]]
                        .iter()
                        .enumerate()
                    {
                        for (column, value) in config.advice.iter().zip(values) {
                            let cell = region.assign_advice(|| "", *column, row, || *value)?;
                            cells.push(cell.cell());
                        }
                        let multiply = Value::known(Fp::from(row == 0));
                        region.assign_fixed(|| "", config.multiply, row, || multiply)?;
                        region.assign_fixed(
                            || "",
                            config.enabled,
                            row,
                            || Value::known(Fp::one()),
                        )?;
                    }
                    region.constrain_equal(cells[0], cells[1])?;
                    region.constrain_equal(cells[0], cells[3])?;
                    region.constrain_equal(cells[2], cells[4])
                },
            )?;
        }
        Ok(())
    }
}

impl Circuit<Fp> for ChainWithLookup {
    type Config = (Config, Column<Advice>, TableColumn);
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        ChainWithLookup(self.0.without_witnesses())
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        let chain = Chain::configure(meta);
        let value = meta.advice_column();
        let table = meta.lookup_table_column();
        meta.lookup(|meta| vec![(meta.query_advice(value, Rotation::cur()), table)]);
        (chain, value, table)
    }

    fn synthesize(
        &self,
        (chain, value, table): Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        let range = 1u64 << (self.0.k - 1);
        layouter.assign_table(
            || "range",
            |mut cells| {
                for row in 0..range {
                    let entry = || Value::known(Fp::from(row));
                    cells.assign_cell(|| "", table, row as usize, entry)?;
                }
                Ok(())
            },
        )?;
        layouter.assign_region(
            || "range checks",
            |mut region| {
                for row in 0..2 * range - 8 {
                    // Out of order, and with some values more often than others.
                    let checked = Fp::from(row * row % range);
                    region.assign_advice(
                        || "",
                        value,
                        row as usize,
                        || self.0.a.map(|_| checked),
                    )?;
                }
                Ok(())
            },
        )?;
        self.0.synthesize(chain, layouter)
    }
}

/// `VmHWM`, where there is a `/proc`.
fn peak_rss_mb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM"))?;
    Some(line.split_whitespace().nth(1)?.parse::<u64>().ok()? / 1024)
}

/// Start `VmHWM` over from what is resident now, where Linux allows it.
fn reset_peak_rss() {
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let k = args.get(2).and_then(|k| k.parse().ok());
    let (mode, k, params) = match (args.get(1).map(String::as_str), k, args.get(3)) {
        (Some(mode), Some(k), Some(params))
            if ["params", "ram", "disk"].contains(&mode) && k >= 5 =>
        {
            (mode, k, params)
        }
        _ => {
            eprintln!("usage: out-of-core params|ram|disk <k >= 5> <params file> [scratch dir] [chain|lookup]");
            std::process::exit(2);
        }
    };
    if mode == "params" {
        let mut file = BufWriter::new(File::create(params).expect("create the params file"));
        Params::<EqAffine>::new(k)
            .write(&mut file)
            .and_then(|_| file.flush())
            .expect("write the params file");
        return;
    }
    let dir = args.get(4).map_or("/var/tmp", String::as_str);
    let chain = Chain {
        a: Value::known(Fp::from(7)),
        k,
    };
    match args.get(5).map_or("chain", String::as_str) {
        "lookup" => run(ChainWithLookup(chain), "lookup", mode, k, params, dir),
        "chain" => run(chain, "chain", mode, k, params, dir),
        other => {
            eprintln!("no circuit called {}: it is chain or lookup", other);
            std::process::exit(2);
        }
    }
}

fn run<ConcreteCircuit: Circuit<Fp>>(
    circuit: ConcreteCircuit,
    name: &str,
    mode: &str,
    k: u32,
    params: &str,
    dir: &str,
) {
    let mut file = BufReader::new(File::open(params).expect("open the params file"));
    let params: Params<EqAffine> = if mode == "disk" {
        Params::read_to_disk(&mut file, Path::new(dir))
    } else {
        Params::read(&mut file)
    }
    .expect("read the params file");
    drop(file);
    let empty = circuit.without_witnesses();
    let start = Instant::now();
    let vk = keygen_vk(&params, &empty).expect("keygen_vk");
    let pk = if mode == "disk" {
        keygen_pk_to_disk(&params, vk, &empty, Path::new(dir))
    } else {
        keygen_pk(&params, vk, &empty)
    }
    .expect("keygen_pk");
    let keygen = start.elapsed().as_secs_f64();
    let keygen_peak = peak_rss_mb();
    reset_peak_rss();

    let start = Instant::now();
    let mut transcript = Blake2bWrite::<_, _, Challenge255<_>>::init(vec![]);
    create_proof(
        &params,
        &pk,
        &[circuit],
        &[&[]],
        FixedRng(1),
        &mut transcript,
    )
    .expect("create_proof");
    let proof = transcript.finalize();
    let proving = start.elapsed().as_secs_f64();
    let proving_peak = peak_rss_mb();
    let show = |peak: Option<u64>| peak.map_or("?".into(), |mb| mb.to_string());

    let strategy = SingleVerifier::new(&params);
    let mut transcript = Blake2bRead::<_, _, Challenge255<_>>::init(&proof[..]);
    let ok = verify_proof(&params, pk.get_vk(), strategy, &[&[]], &mut transcript).is_ok();
    let hash = blake2b_simd::blake2b(&proof).to_hex();
    println!(
        "{:<4} {:<6} k=2^{}  keygen={:.2}s {} MB  prove={:.2}s {} MB  peakRSS={} MB  verify={}  proof={}",
        mode,
        name,
        k,
        keygen,
        show(keygen_peak),
        proving,
        show(proving_peak),
        show(keygen_peak.max(proving_peak)),
        if ok { "OK" } else { "FAIL" },
        &hash[..32]
    );
}
