#!/usr/bin/env bash
# Regenerate halo2-zcash-quotient-ooc.patch, the diff of halo2-zcash/ against upstream,
# after changing the fork. Upstream is recovered from a commit of this repo whose patch
# is known to match its fork.
set -euo pipefail
known=887bae5
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
patch=halo2-stream/integration/halo2-zcash-quotient-ooc.patch
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

git -C "$root" archive "$known" halo2-zcash "$patch" | tar -x -C "$work"
cd "$work/halo2-zcash"
patch -s -R -p1 < "../$patch"
git init -q .
git add -A
git -c user.name=x -c user.email=x@example.com commit -qm upstream

rm -rf halo2_proofs Cargo.lock
git -C "$root" ls-files -z halo2-zcash/halo2_proofs halo2-zcash/Cargo.lock |
    (cd "$root" && xargs -0 tar -c) | tar -x -C "$work"
git add -A
git diff --cached > "$root/$patch"

# It has to turn upstream into the fork.
git reset -q --hard
git apply --index "$root/$patch"
diff -r halo2_proofs "$root/halo2-zcash/halo2_proofs"
diff Cargo.lock "$root/halo2-zcash/Cargo.lock"
echo "$patch matches halo2-zcash/"
