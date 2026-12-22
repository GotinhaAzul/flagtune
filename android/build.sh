#!/usr/bin/env bash
# Build the Android app: android/build.sh [debug|release] [arm64-v8a|x86_64]
#
# Needs JDK 17-21, Gradle 9, the Android SDK with NDK 28 (ANDROID_HOME) and the
# Rust target. llama.cpp's own release has no x86_64 build for Android, so the
# emulator needs one you built: LLAMA_ANDROID_DIR=<folder with llama-server>.
set -euo pipefail
cd "$(dirname "$0")/.."
kind=${1:-debug} abi=${2:-arm64-v8a}
case $abi in
  arm64-v8a) target=aarch64-linux-android ;;
  x86_64) target=x86_64-linux-android ;;
  *) echo "unknown ABI: $abi" >&2; exit 2 ;;
esac
: "${ANDROID_HOME:?set ANDROID_HOME to the Android SDK}"
ndk=$(sed -n "s/.*ndkVersion = '\(.*\)'.*/\1/p" android/app/build.gradle)
host=$(uname -s | tr '[:upper:]' '[:lower:]')-x86_64
bin=$ANDROID_HOME/ndk/$ndk/toolchains/llvm/prebuilt/$host/bin
[ -x "$bin/llvm-strip" ] || { echo "NDK $ndk is missing: sdkmanager 'ndk;$ndk'" >&2; exit 1; }

# --- llama.cpp: the pinned release, checked against android/llama.sha256
work=target/android
mkdir -p "$work"
llama=${LLAMA_ANDROID_DIR:-}
if [ -z "$llama" ]; then
  [ "$abi" = arm64-v8a ] || { echo "set LLAMA_ANDROID_DIR to a llama.cpp built for $abi" >&2; exit 1; }
  read -r _ archive < android/llama.sha256
  tag=$(sed 's/^llama-\(b[0-9]*\)-.*/\1/' <<<"$archive")
  grep -q "PINNED_TAG: &str = \"$tag\"" src/llama.rs || { echo "android/llama.sha256 and PINNED_TAG in src/llama.rs differ" >&2; exit 1; }
  [ -f "$work/$archive" ] || { curl -fL --retry 3 -o "$work/$archive.part" "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$archive"; mv "$work/$archive.part" "$work/$archive"; }
  (cd "$work" && sha256sum -c ../../android/llama.sha256)
  tar -xzf "$work/$archive" -C "$work"
  llama=$work/llama-$tag
fi

# --- flagtune itself
var=${target//-/_} upper=$(tr '[:lower:]-' '[:upper:]_' <<<"$target")
export "CC_$var=$bin/${target}29-clang" "AR_$var=$bin/llvm-ar" "CARGO_TARGET_${upper}_LINKER=$bin/${target}29-clang"
cargo build --locked --release --no-default-features --target "$target"

# --- programs have to be called lib*.so to be unpacked where they may run
out=android/app/src/main/jniLibs
rm -rf "$out"
mkdir -p "$out/$abi"
cp "target/$target/release/flagtune" "$out/$abi/libflagtune.so"
for program in llama-server llama-bench; do cp "$llama/$program" "$out/$abi/lib$program.so"; done
for lib in "$llama"/lib{llama,mtmd,ggml,llama-common,llama-server-impl,llama-bench-impl,ggml-base}.so "$llama"/libggml-cpu*.so; do
  [ ! -e "$lib" ] || cp -L "$lib" "$out/$abi/"
done
chmod -R u+w "$out"
"$bin/llvm-strip" "$out/$abi"/*.so
# llama-server looks for the build made for this processor by listing its folder.
ls "$out/$abi" | grep -q libggml-cpu || { echo "no CPU backend in $llama" >&2; exit 1; }

# --- the APK
gradle=${GRADLE:-gradle}
"$gradle" -p android --console=plain "assemble${kind^}" "lint${kind^}"
find android/app/build/outputs/apk -name '*.apk' -exec ls -lh {} +
