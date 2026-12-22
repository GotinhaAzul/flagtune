package io.github.gotinhaazul.flagtune;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.net.Uri;
import android.os.Environment;
import android.provider.MediaStore;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.util.Base64;
import android.webkit.JavascriptInterface;

import java.io.IOException;
import java.io.OutputStream;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/** `FlagtuneApp` in the page (web/app/phone-app.js). Called on a WebView thread. */
final class Bridge {
    private static final class Saving {
        final String name;
        final Uri uri;
        final OutputStream out;

        Saving(String name, Uri uri, OutputStream out) {
            this.name = name;
            this.uri = uri;
            this.out = out;
        }
    }

    private final MainActivity activity;
    private final ContentResolver files;
    private final Map<String, Saving> saving = new HashMap<>();
    private TextToSpeech voice;
    private boolean voiceReady;
    private String[] waiting;

    Bridge(MainActivity activity) {
        this.activity = activity;
        this.files = activity.getContentResolver();
    }

    /** Opens a file in Downloads; an id for the next calls, or "" when it cannot. */
    @JavascriptInterface
    public synchronized String saveStart(String name, String type) {
        ContentValues values = new ContentValues();
        String clean = name.replaceAll("[\\\\/:*?\"<>|\\p{Cntrl}]+", " ").trim();
        values.put(MediaStore.Downloads.DISPLAY_NAME, clean.isEmpty() ? "file" : clean);
        values.put(MediaStore.Downloads.MIME_TYPE, type.isEmpty() ? "application/octet-stream" : type);
        values.put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS);
        values.put(MediaStore.Downloads.IS_PENDING, 1);
        Uri uri = null;
        try {
            uri = files.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
            OutputStream out = uri == null ? null : files.openOutputStream(uri);
            if (out == null) return "";
            String id = uri.toString();
            saving.put(id, new Saving(clean, uri, out));
            return id;
        } catch (IOException | RuntimeException e) {
            if (uri != null) files.delete(uri, null, null);
            return "";
        }
    }

    @JavascriptInterface
    public synchronized boolean savePart(String id, String base64) {
        Saving s = saving.get(id);
        if (s == null) return false;
        try {
            s.out.write(Base64.decode(base64, Base64.DEFAULT));
            return true;
        } catch (IOException e) {
            finish(id, false);
            return false;
        }
    }

    /** Publishes the file, or removes what was written of it. */
    @JavascriptInterface
    public synchronized void saveEnd(String id, boolean ok) {
        finish(id, ok);
    }

    private void finish(String id, boolean ok) {
        Saving s = saving.remove(id);
        if (s != null) {
            try {
                s.out.close();
            } catch (IOException e) {
                ok = false;
            }
            // Android remembers names of files deleted behind its back, and then
            // refuses this one: take another.
            ok = ok && (publish(s.uri, null) || publish(s.uri, another(s.name)));
            if (!ok) files.delete(s.uri, null, null);
        }
        activity.say(s != null && ok ? activity.getString(R.string.saved, s.name) : activity.getString(R.string.not_saved));
    }

    private boolean publish(Uri uri, String name) {
        ContentValues values = new ContentValues();
        values.put(MediaStore.Downloads.IS_PENDING, 0);
        if (name != null) values.put(MediaStore.Downloads.DISPLAY_NAME, name);
        try {
            return files.update(uri, values, null, null) > 0;
        } catch (RuntimeException e) {
            return false;
        }
    }

    private static String another(String name) {
        int dot = name.lastIndexOf('.');
        String stamp = " " + System.currentTimeMillis() / 1000;
        return dot > 0 ? name.substring(0, dot) + stamp + name.substring(dot) : name + stamp;
    }

    /** What another app shared, once: {text} or {name, type, data}. */
    @JavascriptInterface
    public String shared() {
        return activity.takeShared();
    }

    /** The page's background, for the system bars. */
    @JavascriptInterface
    public void bars(String color) {
        activity.runOnUiThread(() -> activity.paintBars(color));
    }

    /** Reads aloud on the phone; empty text stops. */
    @JavascriptInterface
    public void speak(String text, String lang) {
        activity.runOnUiThread(() -> {
            if (voice != null) voice.stop();
            waiting = null;
            if (text.isEmpty()) return;
            waiting = new String[] {text, lang};
            if (voice == null) {
                voice = new TextToSpeech(activity.getApplicationContext(), status -> activity.runOnUiThread(() -> {
                    voiceReady = status == TextToSpeech.SUCCESS;
                    if (voiceReady) speakNow(); else { spoken(false); quiet(); }
                }));
            } else if (voiceReady) {
                speakNow();
            }
        });
    }

    private void speakNow() {
        if (waiting == null || voice == null) return;
        String text = waiting[0], lang = waiting[1];
        waiting = null;
        voice.setOnUtteranceProgressListener(new UtteranceProgressListener() {
            @Override public void onStart(String id) {}
            @Override public void onDone(String id) { if (id.equals("last")) spoken(true); }
            @Override public void onError(String id) { spoken(false); }
        });
        if (!lang.isEmpty()) voice.setLanguage(Locale.forLanguageTag(lang));
        int max = TextToSpeech.getMaxSpeechInputLength() - 1;
        for (int at = 0; at < text.length(); ) {
            int end = Math.min(text.length(), at + max);
            int space = end < text.length() ? text.lastIndexOf(' ', end) : -1;
            if (space > at) end = space;
            voice.speak(text.substring(at, end), TextToSpeech.QUEUE_ADD, null, end == text.length() ? "last" : "part");
            at = end;
        }
    }

    private void spoken(boolean ok) {
        activity.run("window.flagtuneSpoken?.(" + ok + ")");
    }

    void quiet() {
        if (voice != null) voice.shutdown();
        voice = null;
        voiceReady = false;
    }
}
