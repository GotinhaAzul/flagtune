# Flagtune for Android (experimental)

The Android app reuses Flagtune's actual `web/ui.html`, with a small platform
adapter in `ui-android.patch`. It is a separate build; the existing desktop
commands, release workflow and catalog are unchanged.

## Main flow

- **Setup:** measure available phone RAM and disk, recommend one pinned GGUF and
  show the download size. Only the selected file set downloads; resume and
  SHA-256 verification stay in the Android native layer. Upgrades look for the
  verified LFM3 file from the proof APK and reuse it without a network request.
- **Library:** start, stop, retune, remove, copy a local GGUF into app storage,
  import a verified public Hugging Face GGUF (including complete splits), and
  export weights, profile and ordinary llama.cpp launcher files via Android's
  system picker. Imports are copies; Android never deletes the original.
- **Profiles:** Speed, Balanced and Quality trade context on the fixed catalog
  weights, not precision or files. For each profile the app measures a small
  set of CPU thread counts locally, confirms finalists, and requires an actual
  response before replacing a saved profile. A tune runs in the foreground.
- **Chat:** the same interface streams text from embedded llama.cpp, with
  conversation history, cancellation and system/temperature controls. Prompt
  text does not go through a web server. The Android WebView's native bridge
  handles the original local UI API and does not load remote pages into itself.

The mobile catalog has one recommendation for most eligible devices: **LFM3
1.7B QAD Q4_0** (1.05 GB), previously proven in airplane mode on a Galaxy S25
FE with the first APK. **LFM3 1.7B Q3_K_M** (847 MB) is a more compact fallback;
**Gemma 4 E2B QAT Q4_0** (3.35 GB) is an optional text-only model. These two
variants, Android RAM thresholds and the performance of this full port have
not yet been measured on the S25 FE. Catalog entries carry exact revisions,
digests and model license links. No model file is bundled in the app.

## Platform boundaries

This build targets Android 13+ on 64-bit ARM. It has no Pi shell/agent, desktop
llama.cpp installer, or external OpenAI-compatible listening port. The same
settings and Connect screen distinguish the platform limits rather than claim
those desktop capabilities. Audio and image inputs, GPU/NPU acceleration and
iOS are not part of this Android build. Avoid using it for background inference:
the model runs while the app is open.

## Build

Install JDK 17, Android SDK 36, NDK 29.0.13113456, CMake 3.31.6 and `patch`.
Set `ANDROID_HOME`. Then run `./android/build.sh` from this checkout.
`--stage-only` materializes the Android Studio project without building.
`FLAGTUNE_ANDROID_WORKDIR` and `FLAGTUNE_ANDROID_APK` can change the work and
output locations. The build pins llama.cpp and is separate from desktop CI.
For UI changes, keep the upstream interface in `web/ui.html` and regenerate
`android/ui-android.patch` against it. Keep the external upstream license
notices.

## Sign an Android pre-release

The GitHub release for Android uses a separate tag such as
`android-v0.2.0-beta.1`. It does not trigger the desktop release workflow.

Use `./android/build.sh --release-unsigned` to produce the release-mode APK.
Sign on a machine you control. If this is the first public build, create a
dedicated release keystore and keep an encrypted backup. Enter the password
at the prompt; do not put it in chat, in Git or in a command line.

```sh
keytool -genkeypair -keystore /secure/flagtune-android.p12 -storetype PKCS12 \
  -alias flagtune -keyalg RSA -keysize 4096 -validity 10000
# Run with Android SDK Build Tools on PATH.
zipalign -P 16 -f 4 android/flagtune-android-unsigned.apk flagtune-aligned.apk
apksigner sign --ks /secure/flagtune-android.p12 --ks-key-alias flagtune \
  --out Flagtune-Android-arm64.apk flagtune-aligned.apk
apksigner verify --verbose --print-certs Flagtune-Android-arm64.apk
sha256sum Flagtune-Android-arm64.apk > Flagtune-Android-arm64.apk.sha256
```

Before publishing, install the exact signed APK on a phone, finish a download
and confirm chat in airplane mode. Upload the signed APK and its SHA-256.
Do not publish the unsigned or debug build. Android uses the same signing
certificate to authorize future updates. The first release-key install
replaces early debug builds only after uninstalling them; uninstalling removes
their local app data.

## Verify on a phone

Install the APK. On the prior proof installation it should detect the cached
LFM3; otherwise approve the one download on Wi-Fi. Open the recommended
profile, let the tune complete, and check the model sheet's saved profile.
Force close or reopen the app in airplane mode with Wi-Fi disabled and
send two short messages, where the second depends on the first. Check that
Stop/Start, then tune again, do not download the model again.

## v0.5 Work preview

The Work tab uses the desktop v0.5 Work modules and their locked offline
assets. Install Node/npm and Python 3, then run
`npm ci --prefix web/work --ignore-scripts` before the Android build. The
debug APK uses a separate preview package so it installs beside the public
Android beta without replacing its models, data or signing identity.

1. Open **Work**, then choose a folder using Android's system picker. Work
   lists supported files without opening them until you pick one.
2. Open a PDF, XLSX, DOCX, or `.design.svg`; create new sheets, documents and
   designs from the folder home. Save exports through Android's **Save as**
   picker. Imported originals are never written by Work on Android; unsaved
   drafts live only while the Work page is open.
3. Start a model in the main app before using Work chat or writing help.
   Native llama.cpp still owns inference; the Work panel shares that running
   model. Choose a short passage or request if the mobile context is small.

The preview does not establish real phone performance or release signing.
The native Android storage picker, offline inference, thermal behavior and
upgrade path still need a test on physical hardware.

For the separately installable public Work preview, use
`./android/build.sh --release-unsigned -PflagtuneAndroidPreview=true`.
Its identity is separate from both the earlier beta and the private debug
preview. The launcher icon uses adaptive Android layers with a monochrome
variant for themed icons.

### Work follow-up

Work remembers the last folder on Android when the system provider grants
persistable read access. It reopens it when you return to Work; if permission
was revoked or the provider is unavailable, choose a folder again. Choosing a
different persistent folder releases the previous Work grant. This does not
mean unsaved drafts survive Android killing the app.

Tap **New design → Title slide → AI text**, then enter a brief and tap
**Fill the text**. It fills text roles in one editable slide; it does not
generate a slide deck. **Image** opens Android's document picker. The
mobile text editor does not run background autocomplete unless enabled.

The mobile UI tests use the staged assets, a phone-width Chromium viewport
and simulated Android file-picker and inference callbacks:
`python3 android/test-work-qol.py /path/to/app/src/main/assets /tmp/work-qol-shots`.
Validate actual folder grants, image selection, local inference and background
or restart behavior on a phone separately.
