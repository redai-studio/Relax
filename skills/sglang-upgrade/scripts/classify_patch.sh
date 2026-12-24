#!/usr/bin/env bash
# Compare the previous Relax SGLang patch with a candidate for the target release.
# Ignore hunk offsets. Check upstream behavior before dropping any old changes.
#
# Usage: classify_patch.sh <old.patch> <candidate.patch>

set -euo pipefail

OLD="${1:?usage: classify_patch.sh <old.patch> <candidate.patch>}"
CANDIDATE="${2:?usage: classify_patch.sh <old.patch> <candidate.patch>}"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/old" "$work/candidate"

# Escape the separator so paths containing double underscores survive the round trip.
split_patch() {
  awk -v dir="$2" '
    # Some older patches mix Git and plain unified diff headers.
    /^diff --git / || /^--- a\// || /^\+\+\+ b\// {
        f=$0
        sub(/^(diff --git|---|\+\+\+) [ab]\//,"",f)
        sub(/ b\/.*/,"",f)
        gsub("%","%25",f)
        gsub("/","%2F",f)
        cur=dir"/"f
        next
    }
    cur { print > cur }
  ' "$1"
}
decode_path() { sed 's|%2F|/|g; s|%25|%|g'; }

split_patch "$OLD" "$work/old"
split_patch "$CANDIDATE" "$work/candidate"

# Keep only real change lines (drop +++/---/@@/diff/index headers).
norm() { grep -E '^[+-]' "$1" | grep -vE '^(\+\+\+|---)' || true; }

cd "$work"
old_files=$(ls old 2>/dev/null | sort || true)
candidate_files=$(ls candidate 2>/dev/null | sort || true)

echo "Old patch files: $(echo "$old_files" | grep -c . || true) | candidate files: $(echo "$candidate_files" | grep -c . || true)"
echo

echo "### A. shared files with identical change lines ###"
a=0
for f in $(comm -12 <(echo "$old_files") <(echo "$candidate_files")); do
  if diff -q <(norm "old/$f") <(norm "candidate/$f") >/dev/null 2>&1; then
    a=$((a+1))
  fi
done
echo "count: $a"
echo

echo "### B. shared files with different changes ###"
for f in $(comm -12 <(echo "$old_files") <(echo "$candidate_files")); do
  if ! diff -q <(norm "old/$f") <(norm "candidate/$f") >/dev/null 2>&1; then
    n=$(diff <(norm "old/$f") <(norm "candidate/$f") | grep -cE '^[<>]' || true)
    printf '  %s  (~%s real diff lines)\n' "$(echo "$f" | decode_path)" "$n"
  fi
done | sort -t'~' -k2 -rn
echo

echo "### C. files only in the old patch (check for upstream changes or renames) ###"
comm -23 <(echo "$old_files") <(echo "$candidate_files") | decode_path | sed 's/^/  /'
