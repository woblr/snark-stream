# snark-stream

![snark-stream banner](docs/banner-light-horizontal.jpg)

**Out-of-core SNARK proving.** Compute the multi-scalar multiplications and KZG
commitments a SNARK prover is built on against a base set far larger than RAM, in
a fixed small memory budget, by streaming the bases through fast storage.

> A research artifact, and the sibling of [stark-stream](https://github.com/woblr/stark-stream) (the STARK
> side). Same thesis — a prover's RAM is a dial, not a wall — carried into the
> pairing world. The scope limits are spelled out below; nothing here is a new
> proof system.

![A terminal recording: under a 512 MB cgroup the in-core KZG commitment is OOM-killed at degree 2^26, while the out-of-core one streams the same 4 GB SRS and produces the identical commitment in a fraction of that](docs/msm.gif)

## Why

Every SNARK — Groth16, KZG-PLONK, Halo2, folding schemes — leans on the same two
heavy primitives: a multi-scalar multiplication over a fixed set of curve points,
and FFTs over the scalar field. The curve points are the SRS, or the proving key:
`O(N)` group elements, and for a circuit of `2^26..2^28` constraints over BN254
that is 4–25 GB of bases sitting in RAM. That is the prover's memory wall, and it
is exactly the part that does not need to be resident.

Pippenger's bucket method splits each scalar into `W` windows and routes each base
into one bucket per window. The buckets — `W · 2^(c-1)` points, a few tens of MB,
independent of `N` — are the only thing that has to stay hot. The bases pass
through once. Group addition is abelian, so the order they pass in doesn't change
the result: the streamed point is *bit-for-bit* the in-core one.

```mermaid
flowchart LR
    subgraph DISK["NVMe — SRS far larger than RAM (GBs)"]
        B["bases g, τg, τ²g, …<br/>streamed in fixed blocks"]
    end
    subgraph BUDGET["fixed RAM budget"]
        K["W · 2^(c-1) buckets<br/>~tens of MB, independent of N"]
    end
    B ==>|read one block| K
    K ==>|running-sum reduction| R["commitment"]
```

![Architecture: NVMe SRS streaming through fixed RAM bucket array to produce KZG commitment](docs/architecture.jpg)

## What this proves

A streaming Pippenger MSM over BN254, verified bit-for-bit against arkworks'
`VariableBaseMSM`, in-core and streamed. Under an **enforced memory cgroup**
(swap off, spill to NVMe):

| MSM size | budget | in-core peak RSS | out-of-core peak RSS | same point? |
|----------|-------:|-----------------:|---------------------:|:-----------:|
| 2^22 | 256 MB | 1038 MB → **OOM-killed** | **45 MB** | ✓ (fp `a1a1…15d0`) |
| 2^26 | 512 MB | 15106 MB → **OOM-killed** | **46 MB** | ✓ (fp `1a7b…2379`) |

A **67-million-point MSM over ~4 GB of bases, computed in 46 MB** — the same
group element the in-core prover would have produced, verified by running the
in-core path without a cgroup and matching the fingerprint. The resident set
tracks the bucket array, not `N`.

The table is from GitHub's 4-core `ubuntu-latest` runners; reproduce it with
`scripts/memory-budget.sh 26 512M` or the *Memory budget* workflow, which also makes the
recordings here. CI repeats the 2^22 case under 128 MB on every pull request.

The bucket fill is parallelized across windows (each window owns a disjoint slice
of the bucket array, so no locks and the result stays bit-identical). It scales to
a handful of threads and then flattens: the scatter is bound by memory bandwidth,
not cores — so the pool is capped rather than grabbing the whole machine.
Out-of-core is a **memory lever, not a speed one**: streaming is never
meant to beat RAM, only to run where RAM runs out.

## Out-of-core KZG commitment

A KZG commitment to a polynomial is `Σ aᵢ · [τⁱ]g` — the MSM of the coefficients
against the powers-of-tau SRS. arkworks' `KZG10::commit` with no hiding term *is*
that MSM. So streaming the SRS gives a streaming commitment with nothing new to
invent, and `commit_ooc` is checked bit-for-bit against arkworks' own
`KZG10::commit` (real trusted setup, degrees 1…255, chunk-wrapping). The 2^26 demo
above is exactly this: commit to a degree-2^26 polynomial whose SRS does not fit
in the budget.

## Into a deployed prover: Halo2

The interesting question is whether this survives contact with a prover people
actually run. It does. `halo2-stream/` carries a surgical patch to PSE halo2's
`ParamsKZG`: every prover-time MSM over the SRS (the column commitments *and* the
SHPLONK opening) funnels through `commit` / `commit_lagrange`, so those two methods
stream from disk when the bases are disk-backed, and the rest of halo2 — keygen, the
prover, SHPLONK, the verifier — is untouched.

Measured on a real Halo2 KZG/SHPLONK proof (a PLONK add/mul chain filling `2^k`
rows), proving with the SRS in RAM versus streamed from disk:

| k | SRS in RAM | SRS on disk | Δ | proof |
|---|-----------:|------------:|--:|-------|
| 2^20 | 2762 MB | 2627 MB | −135 MB | identical, both verify |
| 2^22 | 10980 MB | 10378 MB | −602 MB | identical, both verify |

The proof is **byte-for-byte identical** to stock halo2 and verifies against the
stock verifier — streaming the SRS changes nothing the protocol can see. The
saving is exactly the SRS (`g` + `g_lagrange`), and it scales with `2^k`.

But it is only ~5 % of the prover's peak. The honest finding, which the numbers
make plain: on a deployed Halo2 prover the SRS is *not* the binding wall — the
proving key (1.7 GB at k=20, 6.8 GB at k=22 — fixed columns in extended-coset
form, the Lagrange selector polynomials, permutation cosets) and the
extended-domain quotient are. Out-of-core MSM removes the SRS wall, bit-identically
and without touching the proof; the other buffers have to leave RAM too.

### The proving key, out of core

Most of the key is its extended cosets, and only the quotient reads them, a window
at a time once it is tiled (next section). The rest, the fixed and permutation columns
themselves, is needed a column at a time. `ProvingKey::read_spilled` sends all of it
straight from the key file to scratch files. The opening matters as much: stock SHPLONK
clones every polynomial it opens before combining them, so here it adds them up in place
instead, reading the ones on disk in chunks. And a witness cell now takes one field
element rather than a 72-byte fraction plus a copy of its denominator.

The quotient polynomial never exists in RAM either: the extended domain is a union of
cosets of the `2^k` domain, so it is evaluated, divided and split into its pieces with FFTs
the size of one column. And the prover's own polynomials, the witness included, go to disk
as soon as they are committed. So a proof that takes 5.4 GB now fits in 512 MB:

![A terminal recording: under a 512 MB cgroup the stock Halo2 prover is OOM-killed at 2^21 rows, while the one with everything on disk finishes and gives the identical proof](docs/prover.gif)

On the same circuit, on GitHub's 4-core runners:

![Bar chart of peak RAM for a whole Halo2 proof: 2,746 MB against 153 MB at 2^20 rows, 5,458 MB against 240 MB at 2^21, 10,912 MB against 455 MB at 2^22](docs/prover-memory.svg)

| k | all in RAM | SRS on disk | everything on disk | same, under a limit | proof |
|---|-----------:|------------:|-------------------:|--------------------:|-------|
| 2^20 | 2746 MB, 23 s | 2646 MB, 21 s | **153 MB**, 27 s | 256 MB: 34 s | identical, all verify |
| 2^21 | 5458 MB, 74 s | 5227 MB, 72 s | **240 MB**, 81 s | 384 MB: 88 s | identical, all verify |
| 2^22 | 10912 MB, 114 s | 10403 MB, 115 s | **455 MB**, 143 s | 768 MB: 180 s | identical, all verify |

That is about 1/20 of the RAM for the whole prover, for 10 to 25% more time in these single
runs. RSS leaves out the page cache of the scratch files, which a memory limit counts, so
the last runs repeat the proof under a cgroup with swap off. It fits, taking 20 to 60%
longer than stock does with all the RAM it wants: scratch data is written out as it is
produced, since unwritten pages cannot be reclaimed and would get the prover killed. CI
proves `2^18` rows under 128 MB on every pull request.

The peak is now the witness while the circuit assigns it: this
circuit's three advice columns, plus the layouter's bookkeeping. The later phases hold at
most 3.5 columns here (a lookup or shuffle also loads the ones its expressions query). A
column is still `O(2^k)`, so the prover is far smaller but not bounded. Details and reproduction in
[`halo2-stream/integration`](halo2-stream/integration).

## The quotient's buffers, out of core

The quotient is evaluated over the blown-up extended domain — that, and the
proving key it reads, are the buffers above. The primitives to stream them are
built and checked bit-for-bit against the real Halo2 oracle:

- a four-step (Bailey) FFT over `bn256::Fr` whose working set is one tile, not the
  whole transform — byte-for-byte `halo2curves::best_fft`;
- `coeff_to_extended` (the transform Halo2 runs on every advice / permutation /
  lookup polynomial) with the extended result left **on disk**, byte-for-byte
  `EvaluationDomain::coeff_to_extended`;
- the windowed tiling the evaluator reads through — a tile needs only a small halo
  around itself because the rotations are bounded — proven equal to direct access
  including the wrap at the domain boundary.

And the integration turns out *not* to be a rewrite of Halo2's evaluator. It reads
each coset at `(idx + rot·rot_scale) mod size`, so feeding it a window plus a
tile-local index — with `size` set to the window length, making the modulo a no-op
— reuses the existing constraint evaluation unchanged. `evaluate_h_ooc` does exactly
that: it evaluates the quotient over the extended domain in tiles, building each
tile's coset windows and calling Halo2's own gate evaluator on them — and folds in
the permutation, lookup, and shuffle arguments the same way (their `z(ωX)`, `±1`,
and last-row reads set the halo). On real Halo2 KZG/SHPLONK proofs — a custom-gate
circuit, an add/mul chain with copy constraints, a lookup circuit, and a shuffle
circuit — the out-of-core quotient is **byte-for-byte the in-core one** across tile
sizes down to a single row, and the proof verifies — checked inside the prover via
`SS_CHECK_OOC_H`. So a bounded-RAM Halo2 prover is not an open problem: the SRS
streams end to end on a real prover, and the quotient — now covering *every* Halo2
constraint term — is computed tile-by-tile, bit-identically, reusing Halo2's
evaluator unchanged.

`evaluate_h_ooc_disk` then sources those windows from disk: it spills each fresh
extended coset (advice, instance, the permutation / lookup / shuffle product
polynomials) to a scratch file one at a time and reads back a window per tile, and
streams the output accumulator to disk a tile at a time — so where in-core
`evaluate_h` holds every fresh coset *and* the whole accumulator resident at once,
this holds at most one column plus an `O(tile)` window. It is checked byte-for-byte
identical inside the prover (`SS_CHECK_OOC_DISK`), down to a one-row tile, on all
four constraint kinds. Measured *in isolation* (the quotient alone, under an
enforced cgroup, swap off, spilling to NVMe — a wide custom-gate circuit at
`k = 18` with 96 advice columns):

| quotient | budget | peak RSS | same `h`? |
|----------|-------:|---------:|:---------:|
| in-core  | 1536 MB | 2458 MB → **OOM-killed** | ✓ (fp `23dd…fe87`) |
| disk     | 1536 MB | **939 MB** | ✓ (fp `23dd…fe87`) |

Same quotient, identical to the last byte; the in-core path is killed at the budget
the disk path completes in. (Inside Halo2's *full* prover, this alone doesn't move
the process peak while the proving key is resident; with the key's cosets on disk as
well, it does — see the table above.)

## On upstream zcash/halo2

Everything above is the PSE KZG/SHPLONK fork. The same idea holds on the original
`zcash/halo2` (IPA, no trusted setup), whose prover computes the quotient with a
*different* engine: a chunked `poly::Ast` evaluator rather than a per-row one. It copied
every extended coset into that evaluator, those of the proving key included, and held them
all until the quotient was done.

`keygen_pk_to_disk` puts every polynomial of the key in a scratch file as it computes it,
and the prover then does the same with its own. The quotient never exists over the whole
extended domain: the prover evaluates, divides and interpolates it on one coset of size
`2^k` at a time, and gets its pieces from those results with a small linear system. What
does stay in RAM is borrowed instead of copied, which helps the stock mode too. Key
generation and one proof of an add/multiply chain, in one process:

| rows | upstream | now, in RAM | now, on disk | on disk, under a limit |
|---|---|---|---|---|
| 2^17 | 547 MB, 18 s | 335 MB, 12 s | 31 MB, 13 s | 40 MB: 13 s |
| 2^18 | 1093 MB, 26 s | 665 MB, 21 s | 47 MB, 23 s | 56 MB: 25 s |
| 2^19 | 2182 MB, 49 s | 1330 MB, 66 s | 84 MB, 76 s | 96 MB: 75 s |
| 2^20 | not measured | 2546 MB, 108 s | 180 MB, 122 s | 200 MB: 127 s |

Peak RSS and time of single runs on GitHub's Linux runners, whose speed varies: only times
in the same row are from the same machine, and the upstream column is from an earlier run
on others. Making the IPA parameters is not included. `Params::read_to_disk` leaves the
generators on disk as well, for commitments to read a chunk at a time. With one more
column that is looked up in a table, 2^19 rows take 1794 MB in RAM and 96 MB on disk.

What still grows with the circuit is key generation, which has the fixed columns and the
copy constraints (8 bytes for each cell that can have one) in RAM while the circuit fills
them in, and the proof, which has the witness there. For 2^19 rows of the chain they peak
at 84 and 77 MB, and with the lookup at 96 and 84 MB.

The proofs are identical, also for a circuit with custom gates, copy constraints and
lookups, which the test suite proves both ways. The fork is vendored at `halo2-zcash/`;
patch and steps in [`halo2-stream/integration`](halo2-stream/integration).

## Scope — what this is and isn't

- **A systems contribution, not a new algorithm.** The streamed result is
  bit-identical to the in-core one; the lever is *where the bases live*, not how
  the math works. arkworks' `gemini` (a space-efficient SNARK) and bellperson's
  disk-backed MSM are prior art for the idea; the angle here is making the
  *deployed* univariate provers out-of-core without changing protocol, proof, or
  verifier.
- **A memory lever, not speed.** Streaming is at best about as fast as RAM. It matters
  only when RAM is the thing you don't have — client-side and mobile proving, or
  circuits too big for the machine.
- **The demonstrable artifact is server-side** (big instance, bounded RAM, NVMe,
  cgroup). Mobile flash-spill is the motivation, not something tested here.

## Layout

- `src/` — the BN254 (arkworks) core: streaming Pippenger MSM, out-of-core KZG
  commitment, and the `gen`/`incore`/`ooc` demo behind the GIF.
- `halo2-stream/` — the same MSM over halo2curves `bn256` (generic over the curve),
  the four-step `coeff_to_extended` and the windowed/disk coset primitives the tiled
  quotient reads through, and (`integration/`) the Halo2 patch, measurement demo,
  and results.
- `halo2-fork/` — a vendored PSE-halo2 fork (commit `198e9ae`) with the patch
  applied, so the measurement demo builds with `cargo build -p ooc-demo` and no
  separate checkout. Stock except `halo2_backend` and the `ooc-demo` crate; the
  diff is `halo2-stream/integration/halo2-params-streaming.patch`.
- `halo2-zcash/` — a vendored upstream `zcash/halo2` fork (commit `261faac`,
  trimmed to `halo2_proofs`) with `keygen_pk_to_disk`, which keeps the polynomials of
  the key and of the prover on disk; its `poly::Ast` evaluator reads them back by the chunk.
  The diff is `halo2-stream/integration/halo2-zcash-quotient-ooc.patch`.

Every out-of-core path is checked bit-for-bit against an in-core oracle
(arkworks, or halo2curves `msm_best`) before it counts, and every memory figure is
measured under an enforced cgroup with swap off. `/var/tmp` is real NVMe.

## Try it

```sh
cargo test --workspace                          # every path against its in-core oracle
cargo build --release
./target/release/snark-stream gen 20 /var/tmp   # 2^20 bases + scalars, ~100 MB
./target/release/snark-stream incore 20 /var/tmp
./target/release/snark-stream ooc 20 /var/tmp   # same result, a fraction of the RAM
```

Scratch files are private to each run and unlinked as soon as they are opened, so
provers can share a scratch directory and an OOM-killed one leaves nothing behind.

## License

MIT OR Apache-2.0.
