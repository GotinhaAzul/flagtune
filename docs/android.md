# The Android app

A real app that runs the model on the phone: chat, tools and documents work in
airplane mode once a model is downloaded. It is the same flagtune as on a
computer, with the same pages, wrapped for the phone.

**Needs** Android 10 or later on a 64-bit ARM phone with at least 6 GB of RAM,
and 1 to 3 GB of free space for the model. With less memory, use
[your computer's model from the phone's browser](web-ui.md#on-your-phone).

| RAM the phone is sold with | Model it suggests | Download |
|---|---|---|
| 6 GB | LFM3-1.7B Q4_K_M | 1.1 GB |
| 8 GB or more | Gemma 4 E2B Q4_K_M | 3.1 GB |

These are arithmetic (weights, context and 3 GB kept for Android), not
measurements on each phone. The context is 4K, 8K or 16K tokens for Speed,
Balanced and Quality, shorter than on a computer, because a phone shares its
memory with every other app and reads long texts slowly. The first tune takes two
to three minutes and skips the speculative-decoding stage.

## What the app adds to the page

- **Works in the background.** Downloads, tuning and answers go on with the
  screen off, with a notification that shows the progress.
- **Share to flagtune.** Send text, a photo, a PDF or a Word file from any app's
  share menu, or select text and choose **Ask flagtune**. It arrives as a draft;
  nothing is sent until you send it.
- **Files and camera.** Attach a file or take a photo. Documents and chats you
  save go to **Downloads**.
- **Read aloud** with the voices installed on the phone.
- **Back** closes a menu first, then goes back a page.

Agent mode, sharing with other devices and the OpenAI-compatible address for
other apps stay on the computer.

## Privacy

Chats and models live in the app's private storage, are left out of Android
backups, and are deleted with the app. The app goes online to list and download
models (Hugging Face) and for a **Web search** you turn on yourself. It has no
access to your files, only to what you pick or share.

## Building it

You need JDK 17 to 21, Gradle 9, the Android SDK with platform 36 and NDK
28.2.13676358, Node (for Work's files) and the Rust target:

```sh
rustup target add aarch64-linux-android
npm ci --prefix web/work --ignore-scripts --omit=optional
export ANDROID_HOME=~/Android/Sdk
android/build.sh debug            # android/app/build/outputs/apk/debug/app-debug.apk
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
```

The script downloads the official llama.cpp build for Android that matches
`PINNED_TAG`, checks it against `android/llama.sha256`, and compiles flagtune.
When the pinned version changes, change that file too.

`android/build.sh release` makes a smaller APK, signed when `FLAGTUNE_KEYSTORE`,
`FLAGTUNE_KEYSTORE_PASSWORD` and `FLAGTUNE_KEY_ALIAS` are set. Keep one key
for good: Android only updates an app signed with the same one. The release
workflow attaches the APK when the repository has the secrets
`ANDROID_KEYSTORE_BASE64`, `ANDROID_KEYSTORE_PASSWORD` and `ANDROID_KEY_ALIAS`.

An emulator on a PC is x86_64, which llama.cpp does not release for Android.
Build it with the NDK (`-DANDROID_ABI=x86_64 -DGGML_BACKEND_DL=ON
-DGGML_CPU_ALL_VARIANTS=ON -DBUILD_SHARED_LIBS=ON`) and pass the folder:

```sh
LLAMA_ANDROID_DIR=.../build/bin android/build.sh debug x86_64
node tests/android_smoke.mjs
```

## How it fits together

| Piece | What it does |
|---|---|
| `libflagtune.so` | the flagtune program itself, started as `flagtune ui` |
| `libllama-server.so`, `libllama-bench.so` | llama.cpp's programs |
| `Engine.java` | starts flagtune, reads where the page is and when work begins or ends |
| `MainActivity.java` | the WebView, back button, file picker, share menu |
| `WorkService.java` | keeps the app alive while it works |
| `Bridge.java`, `web/app/phone-app.js` | saving files, reading aloud, bar colors |

Android refuses to run anything an app downloads, but runs what was installed
with it, and only unpacks files named `lib*.so`. That is why the programs are
named like libraries, and why llama.cpp comes inside the APK and updates with it.

Any app on a phone can open `127.0.0.1`. The shell makes a secret at every start,
hands it to flagtune (`FLAGTUNE_APP_SECRET`) and to its own WebView as a cookie;
flagtune answers nothing without it, and llama-server has a key of its own.

## Limits

- The processor does all the work; the phone's GPU and NPU are not used yet.
- Android can stop the app when another one needs the memory. Chats are saved;
  the model loads again when you come back.
- Long use warms the phone and drains the battery, as any local model does.
- There is no iPhone app: iOS does not let an app start other programs, so
  llama.cpp would have to be linked in, and building needs a Mac. iPhones use
  [the computer's model in the browser](web-ui.md#on-your-phone).
