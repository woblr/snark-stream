#!/usr/bin/env bash
# The runs in the README's recordings. Nothing is staged: both provers run under the
# same memory cgroup with swap off, their RSS is read from /proc while they do, and the
# result they must reproduce comes from an in-RAM run without the limit. Only the waiting
# is sped up in the GIFs.
#
#   docs/demo.sh prepare msm|prover <dir>    write the inputs and the reference result
#   docs/demo.sh show    msm|prover <dir>    the part that is recorded
#
# `gh workflow run memory.yml -f record=true` records both on a GitHub runner.
# Linux with systemd; uses sudo for the cgroup.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
step=${1:?prepare or show} demo=${2:?msm or prover} dir=${3:?directory}
limit=512M

case $demo in
  msm)
    bin=target/release/snark-stream
    gen=(gen 26 "$dir") stock=(kzgincore 26 "$dir") disk=(kzgooc 26 "$dir")
    title="A KZG commitment whose SRS does not fit in RAM: BN254, 2^26 points, 4 GB on disk"
    stock_is="the usual way: the whole SRS in RAM"
    disk_is="snark-stream: the SRS streamed from disk"
    ;;
  prover)
    bin=halo2-fork/target/release/ooc-demo
    gen=(gen 21 "$dir") stock=(prove stock "$dir") disk=(prove disk "$dir")
    title="A whole Halo2 KZG proof, 2^21 rows"
    stock_is="stock: everything in RAM"
    disk_is="snark-stream: SRS, proving key and the prover's polynomials on disk"
    ;;
  *) echo "unknown demo $demo" >&2; exit 2 ;;
esac

result() { grep -oE '(commit|proof)=.*' "$1"; }
fail() { echo "$*" >&2; exit 1; }

if [ "$step" = prepare ]; then
  "$bin" "${gen[@]}" && "$bin" "${stock[@]}" | tee "$dir/no-limit.txt"
  result "$dir/no-limit.txt" >/dev/null || fail "no reference result"
  exit
fi

# Run "$@" under the limit, showing its RSS. Output goes to $out, exit code to $rc.
capped() {
  local pid rss name=${bin##*/}
  out=$(mktemp)
  # The inner shell's stderr hides the notice bash prints when the job is killed.
  (exec 2>/dev/null
   sudo systemd-run --scope -q -p MemoryMax=$limit -p MemorySwapMax=0 -- "$bin" "$@" >"$out" 2>&1) &
  local job=$! start=$SECONDS
  while kill -0 $job 2>/dev/null; do
    pid=$(pgrep -n -x "$name")
    rss=$(awk '/VmRSS/{printf "%d", $2 / 1024}' "/proc/$pid/status" 2>/dev/null)
    [ -n "$rss" ] && printf '\r    RSS %5s MB   %3d s \033[K' "$rss" $((SECONDS - start))
    sleep 0.5
  done
  wait $job; rc=$?
  printf '\r\033[K'
}

echo "# $title"
echo "# Limit: $limit of RAM, no swap"
echo
sleep 1.5
echo "\$ ${bin##*/} ${stock[*]::2}    # $stock_is"
capped "${stock[@]}"
[ $rc -eq 137 ] || fail "expected the in-RAM run to be OOM-killed, got $rc: $(cat "$out")"
echo "  Killed: out of memory at $limit"
echo
sleep 1.5
echo "\$ ${bin##*/} ${disk[*]::2}    # $disk_is"
capped "${disk[@]}"
[ $rc -eq 0 ] || fail "the run on disk failed with $rc: $(cat "$out")"
sed -E 's/  proofLen=[0-9]+//; s/  +/  /g; s/^/  /' "$out"
echo
sleep 1
[ "$(result "$out")" = "$(result "$dir/no-limit.txt")" ] || fail "results differ"
echo "# The same result as in RAM without a limit, which took"
echo "# $(grep -oE 'peakRSS=[0-9]+ MB' "$dir/no-limit.txt" | cut -d= -f2):"
echo "#   $(result "$dir/no-limit.txt")"
sleep 1
