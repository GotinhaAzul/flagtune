package io.github.gotinhaazul.flagtune;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.ClipData;
import android.content.ContentValues;
import android.content.Intent;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.graphics.Color;
import android.graphics.Insets;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.MediaStore;
import android.provider.OpenableColumns;
import android.util.Base64;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.webkit.CookieManager;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.Arrays;

/** One WebView on the server inside this app, and what a page cannot do alone. */
public final class MainActivity extends Activity implements Engine.Listener {
    private static final int PICK = 1, NOTIFY = 2;
    private static final int MAX_SHARED = 25 * 1024 * 1024;

    private Engine engine;
    private Bridge bridge;
    private FrameLayout root;
    private WebView web;
    private View trouble;
    private String home;
    private String shared;
    private ValueCallback<Uri[]> picking;
    private Uri photo;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        engine = ((App) getApplication()).engine;
        bridge = new Bridge(this);
        root = new FrameLayout(this);
        root.setBackgroundColor(getColor(R.color.bg));
        // The page gets the room between the bars, above the keyboard.
        root.setOnApplyWindowInsetsListener((view, insets) -> {
            pad(insets);
            return consumed(insets);
        });
        setContentView(root);
        paintBars("");
        if (Build.VERSION.SDK_INT >= 33) {
            getOnBackInvokedDispatcher().registerOnBackInvokedCallback(0, this::back);
        }
        if (state == null) takeIntent(getIntent());
        engine.listen(this);
    }

    @SuppressWarnings("deprecation")
    private void pad(WindowInsets insets) {
        if (Build.VERSION.SDK_INT >= 30) {
            Insets i = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
            root.setPadding(i.left, i.top, i.right, i.bottom);
        } else {
            root.setPadding(insets.getSystemWindowInsetLeft(), insets.getSystemWindowInsetTop(), insets.getSystemWindowInsetRight(), insets.getSystemWindowInsetBottom());
        }
    }

    @SuppressWarnings("deprecation")
    private static WindowInsets consumed(WindowInsets insets) {
        return Build.VERSION.SDK_INT >= 30 ? WindowInsets.CONSUMED : insets.consumeSystemWindowInsets();
    }

    // ---------------------------------------------------------------- the page

    @Override
    public void ready(String url) {
        home = url;
        if (trouble != null) root.removeView(trouble);
        trouble = null;
        if (web == null) {
            web = page();
            root.addView(web);
        }
        CookieManager cookies = CookieManager.getInstance();
        cookies.setAcceptCookie(true);
        cookies.setCookie(url, "flagtune_app=" + engine.secret + "; Path=/; HttpOnly; SameSite=Strict", ok -> { if (web != null) web.loadUrl(url + "/"); });
    }

    @Override
    public void failed(String why) {
        if (web != null) {
            root.removeView(web);
            web.destroy();
            web = null;
        }
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setGravity(Gravity.CENTER);
        int pad = Math.round(24 * getResources().getDisplayMetrics().density);
        box.setPadding(pad, pad, pad, pad);
        TextView text = new TextView(this);
        text.setTextColor(getColor(R.color.ink));
        text.setGravity(Gravity.CENTER);
        text.setText(getString(R.string.no_start) + "\n\n" + why);
        Button retry = new Button(this);
        retry.setText(R.string.retry);
        retry.setOnClickListener(v -> {
            root.removeView(box);
            trouble = null;
            engine.start();
        });
        box.addView(text);
        box.addView(retry, new LinearLayout.LayoutParams(-2, -2));
        if (trouble != null) root.removeView(trouble);
        trouble = box;
        root.addView(box);
    }

    private WebView page() {
        WebView view = new WebView(this);
        view.setBackgroundColor(getColor(R.color.bg));
        WebSettings s = view.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        s.setMediaPlaybackRequiresUserGesture(false);
        // The page has its own text size, on top of the phone's.
        s.setTextZoom(Math.round(100 * Math.min(1.3f, getResources().getConfiguration().fontScale)));
        WebView.setWebContentsDebuggingEnabled((getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) != 0);
        view.addJavascriptInterface(bridge, "FlagtuneApp");
        view.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest request) {
                Uri to = request.getUrl();
                if (ours(to)) return false;
                if (request.isForMainFrame() && Arrays.asList("http", "https", "mailto", "tel").contains(String.valueOf(to.getScheme()))) {
                    try {
                        startActivity(new Intent(Intent.ACTION_VIEW, to));
                    } catch (ActivityNotFoundException e) {
                        say(getString(R.string.cannot_open));
                    }
                }
                return true;
            }

            @Override
            public boolean onRenderProcessGone(WebView v, RenderProcessGoneDetail detail) {
                // Out of memory, usually: a fresh page beats a crash.
                root.removeView(v);
                v.destroy();
                web = null;
                if (home != null) ready(home);
                return true;
            }
        });
        view.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView v, ValueCallback<Uri[]> done, FileChooserParams params) {
                return pick(done, params);
            }
        });
        return view;
    }

    private boolean ours(Uri to) {
        return home != null && (to.getScheme() + "://" + to.getEncodedAuthority()).equals(home);
    }

    void run(String script) {
        runOnUiThread(() -> { if (web != null) web.evaluateJavascript(script, null); });
    }

    void say(String text) {
        runOnUiThread(() -> Toast.makeText(this, text, Toast.LENGTH_LONG).show());
    }

    void paintBars(String color) {
        int c;
        try {
            c = Color.parseColor(color);
        } catch (IllegalArgumentException | StringIndexOutOfBoundsException e) {
            c = getColor(R.color.bg);
        }
        root.setBackgroundColor(c);
        light(Color.luminance(c) > 0.4f);
    }

    @SuppressWarnings("deprecation")
    private void light(boolean light) {
        if (Build.VERSION.SDK_INT >= 30) {
            int mask = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
            WindowInsetsController bars = getWindow().getInsetsController();
            if (bars != null) bars.setSystemBarsAppearance(light ? mask : 0, mask);
        } else {
            int mask = View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR | View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR;
            View decor = getWindow().getDecorView();
            decor.setSystemUiVisibility(light ? decor.getSystemUiVisibility() | mask : decor.getSystemUiVisibility() & ~mask);
        }
        if (Build.VERSION.SDK_INT < 35) {
            getWindow().setStatusBarColor(((android.graphics.drawable.ColorDrawable) root.getBackground()).getColor());
            getWindow().setNavigationBarColor(((android.graphics.drawable.ColorDrawable) root.getBackground()).getColor());
        }
    }

    // ---------------------------------------------------------------- back

    /** Closes a menu in the page, then goes back a page, then leaves the app running. */
    private void back() {
        if (web == null) {
            moveTaskToBack(true);
            return;
        }
        web.evaluateJavascript("window.flagtuneBack?.()", done -> {
            if ("true".equals(done)) return;
            if (web != null && web.canGoBack() && !"\"leave\"".equals(done)) web.goBack(); else moveTaskToBack(true);
        });
    }

    /** Before Android 13; later ones use the callback above. */
    @Override
    @SuppressWarnings("deprecation")
    @SuppressLint("GestureBackNavigation")
    public void onBackPressed() {
        back();
    }

    // ---------------------------------------------------------------- files

    private boolean pick(ValueCallback<Uri[]> done, WebChromeClient.FileChooserParams params) {
        if (picking != null) picking.onReceiveValue(null);
        picking = done;
        String[] accept = params.getAcceptTypes();
        boolean photos = accept.length > 0 && Arrays.stream(accept).anyMatch(a -> a.contains("image/"));
        boolean onlyPhotos = photos && Arrays.stream(accept).allMatch(a -> a.contains("image/") && !a.contains(","));
        Intent files = new Intent(Intent.ACTION_GET_CONTENT).addCategory(Intent.CATEGORY_OPENABLE)
                .setType(onlyPhotos ? "image/*" : "*/*")
                .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, params.getMode() == WebChromeClient.FileChooserParams.MODE_OPEN_MULTIPLE);
        Intent chooser = Intent.createChooser(files, getString(R.string.choose));
        if (photos) {
            // The camera writes to a gallery entry made for it.
            ContentValues values = new ContentValues();
            values.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
            try {
                photo = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
            } catch (RuntimeException e) {
                photo = null;
            }
            if (photo != null) {
                Intent camera = new Intent(MediaStore.ACTION_IMAGE_CAPTURE).putExtra(MediaStore.EXTRA_OUTPUT, photo)
                        .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION | Intent.FLAG_GRANT_READ_URI_PERMISSION);
                camera.setClipData(ClipData.newRawUri("", photo));
                chooser.putExtra(Intent.EXTRA_INITIAL_INTENTS, new Intent[] {camera});
            }
        }
        try {
            startActivityForResult(chooser, PICK);
        } catch (ActivityNotFoundException e) {
            picked(null);
            say(getString(R.string.cannot_open));
        }
        return true;
    }

    private void picked(Uri[] files) {
        if (picking != null) picking.onReceiveValue(files);
        picking = null;
        photo = null;
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != PICK) return;
        Uri[] files = null;
        if (result == RESULT_OK) {
            ClipData many = data == null ? null : data.getClipData();
            if (data != null && data.getData() != null) files = new Uri[] {data.getData()};
            else if (many != null && many.getItemCount() > 0 && !many.getItemAt(0).getUri().equals(photo)) {
                files = new Uri[many.getItemCount()];
                for (int i = 0; i < files.length; i++) files[i] = many.getItemAt(i).getUri();
            } else if (photo != null && size(photo) > 0) files = new Uri[] {photo};
        }
        // No photo was taken: leave no empty entry in the gallery.
        if (photo != null && (files == null || !files[0].equals(photo))) getContentResolver().delete(photo, null, null);
        picked(files);
    }

    private long size(Uri file) {
        try (InputStream in = getContentResolver().openInputStream(file)) {
            return in == null || in.read() < 0 ? 0 : 1;
        } catch (IOException | RuntimeException e) {
            return 0;
        }
    }

    // ---------------------------------------------------------------- shared from other apps

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        takeIntent(intent);
    }

    private void takeIntent(Intent intent) {
        String action = intent == null ? null : intent.getAction();
        if (Intent.ACTION_PROCESS_TEXT.equals(action)) {
            offer(text(intent.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT)));
        } else if (Intent.ACTION_SEND.equals(action)) {
            @SuppressWarnings("deprecation") Uri file = intent.getParcelableExtra(Intent.EXTRA_STREAM);
            if (file != null) new Thread(() -> { JSONObject o = file(file, intent.getType()); runOnUiThread(() -> offer(o)); }, "flagtune-share").start();
            else offer(text(intent.getCharSequenceExtra(Intent.EXTRA_TEXT)));
        }
    }

    private static JSONObject text(CharSequence text) {
        try {
            return text == null ? null : new JSONObject().put("text", text.toString());
        } catch (JSONException e) {
            return null;
        }
    }

    private JSONObject file(Uri file, String type) {
        // Only what another app hands over, never a path into this one.
        if (!"content".equals(file.getScheme())) return null;
        String name = "file";
        try (Cursor c = getContentResolver().query(file, new String[] {OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst() && c.getString(0) != null) name = c.getString(0);
        } catch (RuntimeException ignored) {
            // A provider without names.
        }
        try (InputStream in = getContentResolver().openInputStream(file)) {
            if (in == null) return null;
            ByteArrayOutputStream all = new ByteArrayOutputStream();
            byte[] part = new byte[65536];
            for (int n; (n = in.read(part)) > 0; ) {
                all.write(part, 0, n);
                if (all.size() > MAX_SHARED) {
                    say(getString(R.string.too_big));
                    return null;
                }
            }
            String real = getContentResolver().getType(file);
            return new JSONObject().put("name", name).put("type", real != null ? real : type == null ? "" : type)
                    .put("data", Base64.encodeToString(all.toByteArray(), Base64.NO_WRAP));
        } catch (IOException | RuntimeException | JSONException e) {
            say(getString(R.string.cannot_open));
            return null;
        }
    }

    private void offer(JSONObject what) {
        if (what == null) return;
        synchronized (this) {
            shared = what.toString();
        }
        // Work has no composer: come back to the chat, which asks for it.
        if (web != null && web.getUrl() != null && web.getUrl().startsWith(home + "/work")) web.loadUrl(home + "/#/chat");
        else run("window.flagtuneShared?.()");
    }

    synchronized String takeShared() {
        String s = shared;
        shared = null;
        return s == null ? "" : s;
    }

    // ---------------------------------------------------------------- life

    /** Downloads show their progress in a notification: asked once, when the first one starts. */
    @Override
    public void longWork() {
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
                && !getPreferences(MODE_PRIVATE).getBoolean("asked", false)) {
            getPreferences(MODE_PRIVATE).edit().putBoolean("asked", true).apply();
            requestPermissions(new String[] {Manifest.permission.POST_NOTIFICATIONS}, NOTIFY);
        }
    }

    @Override
    protected void onDestroy() {
        engine.listen(null);
        bridge.quiet();
        if (web != null) {
            root.removeView(web);
            web.destroy();
            web = null;
        }
        super.onDestroy();
    }
}
