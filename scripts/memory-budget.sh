#!/usr/bin/env bash
# Check the headline claim: under a memory cgroup with swap off, the in-core MSM is
# OOM-killed while the streamed one finishes with the result the in-core MSM gives
# when it has all the RAM it wants. Linux with systemd; uses sudo for the cgroup.
#
#   scripts/memory-budget.sh <log_n> <budget> [dir]     e.g. 22 128M
set -euo pipefail
log_n=${1:?log_n} budget=${2:?budget}
work=$(mktemp -d -p "${3:-/var/tmp}")
trap 'rm -rf "$work"' EXIT
cd "$(dirname "$0")/.."
cargo build --release --locked
bin=$PWD/target/release/snark-stream

capped() {
  sudo systemd-run --scope -q -p MemoryMax="$budget" -p MemorySwapMax=0 -- "$bin" "$@"
}
fingerprint() { sed -n 's/.*result=//p' <<<"$1"; }

"$bin" gen "$log_n" "$work"
free=$("$bin" incore "$log_n" "$work")
echo "no limit:  $free"

rc=0
capped incore "$log_n" "$work" || rc=$?
echo "$budget:  incore exit $rc"
if [ "$rc" -ne 137 ]; then
  echo "expected the in-core MSM to be OOM-killed (137)" >&2
  exit 1
fi

streamed=$(capped ooc "$log_n" "$work")
echo "$budget:  $streamed"
if [ -z "$(fingerprint "$free")" ] || [ "$(fingerprint "$free")" != "$(fingerprint "$streamed")" ]; then
  echo "streamed and in-core results differ" >&2
  exit 1
fi
