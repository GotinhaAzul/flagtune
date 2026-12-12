#!/usr/bin/env bash
# Materialize the pinned llama.cpp Android module and assemble the Flagtune UI.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
build="${FLAGTUNE_ANDROID_WORKDIR:-$here/.work}"
base=aa16847d7c49c1094d076dc8e1cdd2413b485a98
mkdir -p "$build"
build="$(cd "$build" && pwd)"
checkout="$build/llama.cpp"
if [ ! -d "$checkout/.git" ]; then
  git init -q "$checkout"
  git -C "$checkout" remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C "$checkout" fetch --filter=blob:none --depth=1 origin "$base"
  git -C "$checkout" checkout --detach -q FETCH_HEAD
fi
test "$(git -C "$checkout" rev-parse HEAD)" = "$base" || {
  echo "Wrong llama.cpp revision. Use a new FLAGTUNE_ANDROID_WORKDIR." >&2; exit 1;
}
example="$checkout/examples/llama.android"
assets="$example/app/src/main/assets"
cp -R "$here/overlay/." "$example/"
read -r expected_ui < "$here/ui-base.sha256"
if command -v sha256sum >/dev/null 2>&1; then
  actual_ui="$(sha256sum "$root/web/ui.html" | cut -d ' ' -f 1)"
else
  actual_ui="$(shasum -a 256 "$root/web/ui.html" | cut -d ' ' -f 1)"
fi
test "$actual_ui" = "$expected_ui" || {
  echo "The upstream UI changed. Update the Android UI overlay before building." >&2; exit 1;
}
mkdir -p "$assets"
tmp="$(mktemp "$assets/flagtune.XXXXXX")"
trap 'rm -f "$tmp"' EXIT
cp "$root/web/ui.html" "$tmp"
if ! patch --batch --forward --fuzz=0 --silent "$tmp" < "$here/ui-android.patch"; then
  echo "The upstream UI changed. Update android/ui-android.patch before building." >&2; exit 1
fi
mv "$tmp" "$assets/flagtune.html"
python3 "$here/stage-work.py" "$root" "$assets"
if [[ "${1:-}" == "--stage-only" ]]; then
  printf 'Android project: %s\n' "$example"
  exit
fi
if [[ "${1:-}" == "--release-unsigned" ]]; then
  shift
  (cd "$example" && bash ./gradlew :app:assembleRelease "$@")
  cp "$example/app/build/outputs/apk/release/app-release-unsigned.apk" "${FLAGTUNE_ANDROID_APK:-$here/flagtune-android-unsigned.apk}"
else
  (cd "$example" && bash ./gradlew :app:assembleDebug "$@")
  cp "$example/app/build/outputs/apk/debug/app-debug.apk" "${FLAGTUNE_ANDROID_APK:-$here/flagtune-android.apk}"
fi
