#!/usr/bin/env bash
# Stage the native Totality executable and notices for the release packagers.
# No runtime network request or Rust toolchain is needed in an installed app.
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
revision=28fe75a2bd4774c01f3ea0bc10b35c3aa0d22c78
host="$(rustc --print host-tuple)"
triple="${1:-$host}"
case "$triple" in
  x86_64-unknown-linux-gnu|aarch64-unknown-linux-gnu|x86_64-apple-darwin|aarch64-apple-darwin) suffix='' ;;
  x86_64-pc-windows-msvc) suffix='.exe' ;;
  *) echo "Unsupported Totality release target: $triple" >&2; exit 1 ;;
esac

# The Rust cache can restore a partial checkout alongside build artifacts.
# Keep CI source fresh without changing the local checkout or build cache.
if [[ -z "${TOTALITY_SOURCE:-}" && "${GITHUB_ACTIONS:-}" == true ]]; then
  source="$(mktemp -d)"
  trap 'rm -rf -- "$source"' EXIT
else
  source="${TOTALITY_SOURCE:-$repo/target/totality-source}"
fi
if [[ ! -e "$source/.git" ]]; then
  if [[ -n "${TOTALITY_SOURCE:-}" ]]; then
    echo "TOTALITY_SOURCE must be a checkout of the pinned Totality revision." >&2
    exit 1
  fi
  git init --quiet "$source"
fi
if [[ -z "${TOTALITY_SOURCE:-}" ]] && ! git -C "$source" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$source" fetch --quiet --depth=1 https://github.com/GotinhaAzul/Totality.git "$revision"
  git -C "$source" checkout --quiet --detach FETCH_HEAD
fi

# Upstream stored some test batch files as CRLF while declaring eol=crlf.
# Git can report them dirty after a fresh checkout; allow only CR at EOL on
# these non-build fixtures, not other changes or untracked source files.
fixtures='tests/fixtures/hooks/*.cmd'
if [[ "$(git -C "$source" rev-parse HEAD)" != "$revision" || -n "$(git -C "$source" ls-files --others --exclude-standard)" ]] ||
  ! git -C "$source" diff --quiet HEAD -- . ":(exclude,glob)$fixtures" ||
  ! git -C "$source" diff --quiet --ignore-cr-at-eol HEAD -- ":(glob)$fixtures"; then
  echo "Totality source must be clean at $revision: $source" >&2
  exit 1
fi

build="$repo/target/totality-build"
cargo build --manifest-path "$source/Cargo.toml" --target-dir "$build" \
  --release --locked --target "$triple" --bin tot

stage="$repo/binaries"
mkdir -p "$stage"
cp "$build/$triple/release/tot$suffix" "$stage/flagtune-totality-$triple$suffix"
cp "$source/LICENSE-MIT" "$stage/Totality-LICENSE-MIT"
cp "$source/LICENSE-APACHE" "$stage/Totality-LICENSE-APACHE"
printf '%s\n' "Totality source: https://github.com/GotinhaAzul/Totality/tree/$revision" > "$stage/Totality-SOURCE.txt"

if [[ "$triple" == "$host" ]]; then
  "$stage/flagtune-totality-$triple$suffix" --version
fi
