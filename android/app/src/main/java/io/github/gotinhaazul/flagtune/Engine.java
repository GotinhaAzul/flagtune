package io.github.gotinhaazul.flagtune;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.security.SecureRandom;
import java.util.Map;

/**
 * The flagtune program, running next to the page as a child process.
 *
 * It is the same binary as on a computer. It prints one "flagtune-app {json}"
 * line when it is ready and whenever work starts, moves or ends, and it exits
 * when this process goes away (its stdin closes).
 */
final class Engine {
    interface Listener {
        void ready(String url);
        void failed(String why);
        /** Something long began, such as a download. */
        void longWork();
    }

    private static final String TAG = "flagtune";
    private static final String MARK = "flagtune-app ";

    /** Every app on the phone can reach 127.0.0.1; only ours knows this. */
    final String secret = random();
    private final String backendKey = random();
    private final Context context;
    private final Handler main = new Handler(Looper.getMainLooper());
    private Listener listener;
    private Process process;
    private String url;
    private String failure;
    private long started;

    Engine(Context context) {
        this.context = context;
    }

    private static String random() {
        byte[] bytes = new byte[24];
        new SecureRandom().nextBytes(bytes);
        StringBuilder hex = new StringBuilder();
        for (byte b : bytes) hex.append(String.format("%02x", b));
        return hex.toString();
    }

    /** Main thread. Reports the current state at once, then every change. */
    void listen(Listener l) {
        listener = l;
        if (l == null) return;
        if (url != null) l.ready(url);
        else if (failure != null) l.failed(failure);
        else if (process == null) start();
    }

    void start() {
        failure = null;
        started = System.currentTimeMillis();
        endStrays();
        String libs = context.getApplicationInfo().nativeLibraryDir;
        File home = context.getNoBackupFilesDir();
        ProcessBuilder b = new ProcessBuilder(libs + "/libflagtune.so", "ui", "--llama-bin", libs, "--max-seconds", "120");
        b.directory(home).redirectErrorStream(true);
        Map<String, String> env = b.environment();
        env.put("HOME", home.getPath());
        env.put("TMPDIR", context.getCacheDir().getPath());
        env.put("FLAGTUNE_STATE", home.getPath() + "/flagtune");
        env.put("LD_LIBRARY_PATH", libs);
        env.put("FLAGTUNE_APP_SECRET", secret);
        env.put("LLAMA_API_KEY", backendKey);
        try {
            process = b.start();
        } catch (IOException e) {
            fail(e.getMessage());
            return;
        }
        Process p = process;
        new Thread(() -> read(p), "flagtune-out").start();
    }

    /**
     * An engine that was killed could not stop its llama-server or tune, and a
     * second model would not fit in memory. /proc only shows this app's processes.
     */
    private static void endStrays() {
        File[] all = new File("/proc").listFiles();
        if (all == null) return;
        for (File dir : all) {
            if (!dir.getName().matches("[0-9]+")) continue;
            try (BufferedReader in = new BufferedReader(new FileReader(new File(dir, "cmdline")))) {
                String line = in.readLine();
                if (line == null) continue;
                String program = line.split("\0", 2)[0];
                if (program.matches(".*/lib(flagtune|llama-server|llama-bench)\\.so")) {
                    android.os.Process.killProcess(Integer.parseInt(dir.getName()));
                }
            } catch (IOException e) {
                // it ended while we were looking, or is not ours
            }
        }
    }

    private void read(Process p) {
        String last = "";
        try (BufferedReader out = new BufferedReader(new InputStreamReader(p.getInputStream()))) {
            for (String line; (line = out.readLine()) != null; ) {
                if (line.startsWith(MARK)) {
                    JSONObject event = new JSONObject(line.substring(MARK.length()));
                    main.post(() -> { if (p == process) handle(event); });
                } else if (!line.trim().isEmpty()) {
                    last = line;
                    Log.i(TAG, line);
                }
            }
        } catch (IOException | JSONException e) {
            last = String.valueOf(e.getMessage());
        }
        String why = last;
        main.post(() -> { if (p == process) ended(why); });
    }

    private void handle(JSONObject event) {
        String name = event.optString("event");
        if (name.equals("ready")) {
            url = event.optString("url");
            if (listener != null) listener.ready(url);
        } else {
            boolean busy = name.equals("busy");
            if (busy && listener != null && !event.optString("kind").equals("reply")) listener.longWork();
            WorkService.update(context, busy ? event : null);
        }
    }

    /** Android may stop a child on its own when memory runs out: start over, unless it never lived. */
    private void ended(String why) {
        process = null;
        url = null;
        WorkService.update(context, null);
        if (System.currentTimeMillis() - started > 15000) start();
        else fail(why);
    }

    private void fail(String why) {
        process = null;
        failure = why == null ? "" : why;
        Log.e(TAG, "engine: " + failure);
        if (listener != null) listener.failed(failure);
    }
}
