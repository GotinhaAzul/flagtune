package com.example.llama

import android.annotation.SuppressLint
import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowManager
import android.webkit.ConsoleMessage
import android.webkit.JavascriptInterface
import android.webkit.PermissionRequest
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.util.Locale

class MainActivity : AppCompatActivity(), MobileUI {
    private lateinit var web: WebView
    private lateinit var app: MobileApp
    private lateinit var work: MobileWork
    private val workPrefs by lazy { getSharedPreferences("work_folder", MODE_PRIVATE) }
    private var choosingWork = false
    private val workRead = Intent.FLAG_GRANT_READ_URI_PERMISSION
    private var workExport: MobileWork.Export? = null

    private val chooseWork = registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        lifecycleScope.launch {
            try {
                val folder = if (uri == null) null else withContext(Dispatchers.IO) {
                    val result = work.list(uri)
                    val remembered = runCatching {
                        contentResolver.takePersistableUriPermission(uri, workRead)
                        val old = workPrefs.getString("tree", null)
                        workPrefs.edit().putString("tree", uri.toString()).apply()
                        if (old != null && old != uri.toString()) runCatching {
                            contentResolver.releasePersistableUriPermission(Uri.parse(old), workRead)
                        }
                    }.isSuccess
                    if (!remembered) {
                        val old = workPrefs.getString("tree", null)
                        workPrefs.edit().remove("tree").apply()
                        if (old != null) runCatching {
                            contentResolver.releasePersistableUriPermission(Uri.parse(old), workRead)
                        }
                    }
                    result.put("remembered", remembered)
                }
                workReply("picked", folder)
            } catch (e: CancellationException) { throw e }
            catch (e: Exception) { workReply("picked", json("error" to (e.localizedMessage ?: "Could not open the folder."))) }
            finally { choosingWork = false }
        }
    }
    private val pickWorkImage = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        lifecycleScope.launch {
            try {
                val image = if (uri == null) null else withContext(Dispatchers.IO) { work.selectImage(uri) }
                workReply("imagePicked", image)
            } catch (e: CancellationException) { throw e }
            catch (e: Exception) { workReply("imagePicked", json("error" to (e.localizedMessage ?: "Could not open the image."))) }
        }
    }

    private val saveWork = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        val pending = workExport ?: return@registerForActivityResult
        val uri = result.data?.data.takeIf { result.resultCode == RESULT_OK }
        lifecycleScope.launch {
            try {
                if (uri != null) withContext(Dispatchers.IO) {
                    val out = contentResolver.openOutputStream(uri, "wt") ?: error("Could not open the destination.")
                    out.use { pending.file.inputStream().use { source -> source.copyTo(it) } }
                }
                workReply("saved", if (uri == null) null else json("ok" to true))
            } catch (e: CancellationException) { throw e }
            catch (e: Exception) { workReply("saved", json("error" to (e.localizedMessage ?: "Could not save the copy."))) }
            finally { work.finish(pending.id, cancelReady = true); workExport = null }
        }
    }
    private var exportNext: Pair<MobileLibrary.Entry,String>? = null

    private val picker=registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            val info=runCatching {
                contentResolver.query(uri,arrayOf(OpenableColumns.DISPLAY_NAME,OpenableColumns.SIZE),null,null,null)?.use { cur->
                    if (!cur.moveToFirst() || cur.isNull(0) || cur.isNull(1)) null
                    else Pair(cur.getString(0),cur.getLong(1))
                }
            }.getOrNull()
            if(info==null || info.second<=0) imported(json("error" to "Android did not report the file size. Copy the GGUF to Downloads and try again."))
            else app.importPicked(info.first,info.second) { contentResolver.openInputStream(uri) }
        }
    }
    private val save=registerForActivityResult(ActivityResultContracts.CreateDocument("application/octet-stream")) { uri ->
        val next=exportNext
        exportNext=null
        if(next!=null && uri!=null) lifecycleScope.launch {
            try {
                keepScreenOn(true)
                app.export(next.first,next.second) { contentResolver.openOutputStream(uri,"wt") }
                Toast.makeText(this@MainActivity,"Export saved",Toast.LENGTH_SHORT).show()
            } catch(e:CancellationException) { throw e }
            catch(e:Exception) {
                Toast.makeText(this@MainActivity,e.localizedMessage ?: "Export failed",Toast.LENGTH_LONG).show()
            } finally { keepScreenOn(false) }
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(state:Bundle?) {
        super.onCreate(state)
        val root=FrameLayout(this).apply {
            setBackgroundColor(Color.rgb(15,13,29))
            setOnApplyWindowInsetsListener { view,insets ->
                val bars=insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout() or WindowInsets.Type.ime())
                view.setPadding(bars.left,bars.top,bars.right,bars.bottom)
                insets
            }
        }
        app=MobileApp(applicationContext,lifecycleScope,this)
        work=MobileWork(contentResolver, cacheDir)
        web=WebView(this).apply {
            setBackgroundColor(Color.rgb(15,13,29))
            settings.javaScriptEnabled=true
            settings.domStorageEnabled=true
            settings.allowFileAccess=false
            settings.allowContentAccess=false
            settings.javaScriptCanOpenWindowsAutomatically=false
            settings.setSupportMultipleWindows(false)
            settings.mixedContentMode=WebSettings.MIXED_CONTENT_NEVER_ALLOW
            settings.mediaPlaybackRequiresUserGesture=true
            addJavascriptInterface(Bridge(),"FlagtuneNative")
            webViewClient=object:WebViewClient() {
                override fun shouldInterceptRequest(view:WebView,req:WebResourceRequest):WebResourceResponse {
                    val url=req.url
                    if(req.method=="GET" && sameOrigin(url) && url.query==null) {
                        val path = url.path.orEmpty()
                        if (path.matches(Regex("/work-file/[a-f0-9-]{36}")) && !req.isForMainFrame) {
                            val file = runCatching { work.open(path.substringAfterLast('/')) }.getOrNull()
                            if (file != null) return response("application/octet-stream", null, file)
                        }
                        val name=when(path) {
                            "/mobile/" -> "flagtune.html"
                            "/mobile/flagtune.html" -> "flagtune.html"
                            "/mobile/android-bridge.js" -> "android-bridge.js"
                            "/mobile/lively/sprites.js" -> "lively/sprites.js"
                            "/mobile/lively/kit.js" -> "lively/kit.js"
                            "/mobile/lively/kit.css" -> "lively/kit.css"
                            "/lively/kit.css", "/lively/sprites.js",
                            "/lively/fonts/geist.woff2", "/lively/fonts/geist-mono.woff2" -> path.drop(1)
                            "/work", "/work/" -> "work/index.html"
                            "/work/android-bridge.js" -> "android-bridge.js"
                            "/work/work-android.js" -> "work-android.js"
                            else -> path.takeIf { it.matches(Regex("/work/(?:vendor/(?:[A-Za-z0-9_-]+/)?|)[A-Za-z0-9_.-]+")) &&
                                !it.split('/').contains("..") }?.drop(1)

                        }
                        if(name!=null) {
                            val mime = when (name.substringAfterLast('.')) {
                                "html" -> "text/html"
                                "css" -> "text/css"
                                "js", "mjs" -> "text/javascript"
                                "svg" -> "image/svg+xml"
                                "wasm" -> "application/wasm"
                                "woff2" -> "font/woff2"
                                "txt" -> "text/plain"
                                else -> "application/octet-stream"
                            }
                            val stream = runCatching { assets.open(name) }.getOrNull()
                            if (stream != null) return response(mime, if (mime.startsWith("text/")) "UTF-8" else null, stream)
                        }
                    }
                    return WebResourceResponse("text/plain","UTF-8",403,"Blocked",emptyMap(),
                        ByteArrayInputStream("This app has no web network access.".toByteArray()))
                }
                override fun shouldOverrideUrlLoading(view:WebView,req:WebResourceRequest):Boolean {
                    val url=req.url
                    if(sameOrigin(url) && url.path in setOf("/mobile/", "/mobile/flagtune.html", "/work", "/work/", "/work/index.html")) return false
                    if(req.isForMainFrame && req.hasGesture() && url.scheme=="https" &&
                        url.host in setOf("huggingface.co","github.com","pi.dev"))
                        runCatching { startActivity(Intent(Intent.ACTION_VIEW,url)) }
                    return true
                }
            }
            webChromeClient=object:WebChromeClient() {
                override fun onPermissionRequest(request:PermissionRequest) = request.deny()
                override fun onConsoleMessage(m:ConsoleMessage):Boolean = true
            }
            setDownloadListener { url,_,_,_,_-> requestExport(url) }
        }
        root.addView(web,FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,ViewGroup.LayoutParams.MATCH_PARENT))
        setContentView(root)
        onBackPressedDispatcher.addCallback(this,object:OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if(web.canGoBack()) web.goBack() else finish()
            }
        })
        web.loadUrl("$ORIGIN/mobile/flagtune.html")
        app.launch()
    }
    override fun onDestroy() {
        if(::web.isInitialized) {
            web.removeJavascriptInterface("FlagtuneNative")
            (web.parent as? ViewGroup)?.removeView(web)
            web.destroy()
        }
        if (::work.isInitialized) work.close()
        super.onDestroy()
    }

    private fun response(mime: String, encoding: String?, body: java.io.InputStream) =
        WebResourceResponse(mime, encoding, 200, "OK", mapOf(
            "Content-Security-Policy" to "default-src 'none'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; worker-src 'self' blob:; object-src 'none'; frame-src 'none'; form-action 'none'; base-uri 'none'",
            "Cache-Control" to "no-store", "X-Content-Type-Options" to "nosniff"
        ), body)

    private fun workReply(method: String, data: JSONObject?) {
        if (!isDestroyed) web.evaluateJavascript(
            "window.FlagtuneWork && window.FlagtuneWork.$method(${data?.toString() ?: "null"})", null)
    }

    private fun sameOrigin(uri:Uri):Boolean = uri.scheme=="https" && uri.host==HOST && uri.port==-1 && uri.userInfo==null
    private fun dispatch(method:String,vararg args:String) {
        if(isDestroyed || !::web.isInitialized) return
        // Parameter tokens are serialized as JSON or JSON strings, never executable UI input.
        web.evaluateJavascript("window.FlagtuneAndroid && window.FlagtuneAndroid.$method(${args.joinToString(",")})",null)
    }
    override fun result(id:String,status:Int,body:JSONObject)=dispatch("result",JSONObject.quote(id),status.toString(),body.toString())
    override fun event(path:String,name:String,body:JSONObject)=dispatch("event",JSONObject.quote(path),JSONObject.quote(name),body.toString())
    override fun chunk(id:String,body:JSONObject?)=dispatch("chunk",JSONObject.quote(id),body?.toString()?:"null")
    override fun imported(body:JSONObject)=dispatch("imported",body.toString())
    override fun keepScreenOn(keep:Boolean) {
        if (isDestroyed) return
        if(keep) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }
    private fun requestExport(address:String) {
        if(exportNext!=null) return
        val absolute=Uri.parse(address)
        if(absolute.isAbsolute && !sameOrigin(absolute)) return
        try {
            val parsed=app.exportAllowed(absolute.encodedPath?:address) ?: error("This export is not available.")
            exportNext=parsed
            save.launch(if(parsed.second=="tar") parsed.first.id.lowercase(Locale.ROOT)+".tar" else parsed.second)
        } catch(e:Exception) { exportNext=null; Toast.makeText(this,e.localizedMessage ?: "Export failed",Toast.LENGTH_LONG).show() }
    }
    inner class Bridge {
        @JavascriptInterface fun restoreWorkFolder() {
            runOnUiThread {
                if (isDestroyed || choosingWork) return@runOnUiThread
                choosingWork = true
                lifecycleScope.launch {
                    try {
                        val saved = workPrefs.getString("tree", null)
                        val result = if (saved == null) null else withContext(Dispatchers.IO) {
                            val uri = Uri.parse(saved)
                            if (contentResolver.persistedUriPermissions.none { it.uri == uri && it.isReadPermission }) {
                                workPrefs.edit().remove("tree").apply()
                                error("Access to the previous folder ended. Choose a work folder again.")
                            }
                            work.list(uri).put("remembered", true)
                        }
                        workReply("picked", result)
                    } catch (e: CancellationException) { throw e }
                    catch (e: Exception) {
                        workReply("picked", json("error" to (e.localizedMessage ?: "Choose a work folder again.")))
                    } finally { choosingWork = false }
                }
            }
        }
        @JavascriptInterface fun chooseWorkFolder() {
            runOnUiThread {
                if (isDestroyed || choosingWork) return@runOnUiThread
                try { choosingWork = true; chooseWork.launch(null) }
                catch (e: Exception) { choosingWork = false; workReply("picked", json("error" to "The Android folder picker is not available.")) }
            }
        }
        @JavascriptInterface fun chooseWorkImage() {
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                runCatching { pickWorkImage.launch(MobileWork.imageTypes.toTypedArray()) }.onFailure {
                    workReply("imagePicked", json("error" to "The Android image picker is not available."))
                }
            }
        }
        @JavascriptInterface fun beginWorkExport(size: Int): String = runCatching { work.begin(size) }.getOrDefault("")
        @JavascriptInterface fun appendWorkExport(id: String, data: String): Boolean =
            runCatching { work.append(id, data) }.getOrDefault(false)
        @JavascriptInterface fun cancelWorkExport(id: String) { work.finish(id) }
        @JavascriptInterface fun finishWorkExport(id: String, name: String, mime: String) {
            runOnUiThread {
                val expected = MobileWork.mimeTypes[name.substringAfterLast('.').lowercase()]
                if (isDestroyed || workExport != null || expected == null || mime != expected ||
                    name.length !in 1..255 || name.any { it.isISOControl() || it == '/' || it == '\\' }) {
                    workReply("saved", json("error" to "Invalid export request.")); return@runOnUiThread
                }
                val pending = work.ready(id) ?: run {
                    workReply("saved", json("error" to "The export is incomplete.")); return@runOnUiThread
                }
                workExport = pending
                try {
                    saveWork.launch(Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                        .setType(expected).putExtra(Intent.EXTRA_TITLE, name))
                } catch (e: Exception) {
                    work.finish(id, cancelReady = true); workExport = null
                    workReply("saved", json("error" to "The Android save picker is not available."))
                }
            }
        }
        @JavascriptInterface fun request(id:String,path:String,method:String,body:String) {
            runOnUiThread { if(!isDestroyed) app.request(id,path,method,body) }
        }
        @JavascriptInterface fun abort(id:String) { runOnUiThread { if(!isDestroyed) app.abort(id) } }
        @JavascriptInterface fun pickFile() { runOnUiThread { if(!isDestroyed) picker.launch(arrayOf("application/octet-stream","*/*")) } }
        @JavascriptInterface fun save(path:String) { runOnUiThread { if(!isDestroyed) requestExport(path) } }
    }
    companion object {
        private const val HOST="appassets.androidplatform.net"
        private const val ORIGIN="https://appassets.androidplatform.net"
    }
}
