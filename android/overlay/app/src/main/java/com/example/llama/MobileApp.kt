package com.example.llama

import android.app.ActivityManager
import android.content.Context
import android.net.Uri
import android.os.Build
import com.arm.aichat.AiChat
import com.arm.aichat.InferenceEngine
import com.arm.aichat.MobileChatMessage
import com.arm.aichat.MobileTuneConfig
import com.arm.aichat.MobileTuneMeasurement
import com.arm.aichat.MobileTuneResult
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.net.URL
import java.security.MessageDigest
import java.util.Locale
import java.util.UUID
import kotlin.math.roundToInt

internal class ApiError(val http: Int, message: String, val extra: JSONObject = json()) : RuntimeException(message)
internal interface MobileUI {
    fun result(id: String, status: Int, body: JSONObject)
    fun event(path: String, name: String, body: JSONObject)
    fun chunk(id: String, body: JSONObject?)
    fun imported(body: JSONObject)
    fun keepScreenOn(keep: Boolean)
}

/** Drives the existing web UI inside the app. All mutable state is confined to the main scope. */
internal class MobileApp(private val context: Context, private val scope: CoroutineScope, private val ui: MobileUI) {
    private val lib = MobileLibrary(File(context.noBackupFilesDir, "mobile-models"))
    private val catalog = MobileCatalog.load(context.assets.open("mobile-catalog.json").bufferedReader().use { it.readText() })
    private val prefs = context.getSharedPreferences("flagtune-android", Context.MODE_PRIVATE)
    private val jobs = LinkedHashMap<String, JSONObject>()
    private val selections = LinkedHashMap<String, HfSelection>()
    private var active: Job? = null
    private var activeId: String? = null
    private var chatting: Job? = null
    private var chatRequest: String? = null
    private var engine: InferenceEngine? = null
    private var running = json("state" to "stopped")
    private var loaded: Pair<String, MobileTuneConfig>? = null

    private data class Budget(val total: Long, val avail: Long, val free: Long)
    private fun budget(): Budget {
        val m = ActivityManager.MemoryInfo()
        (context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(m)
        return Budget(m.totalMem, m.availMem, lib.root.usableSpace)
    }
    private val installed: Set<String> get() = lib.all().filter { lib.complete(it) }.map { it.id }.toSet()
    private fun partials() = lib.all().associate { it.id to lib.bytesDone(it) }
    private fun entry(m: MobileModel) = MobileLibrary.Entry(m.id, m.name, m.id, m.quant, m.repo,
        listOf(MobileLibrary.Part(m.file.substringAfterLast('/'), m.bytes, m.sha256, m.downloadUrl)), m.contextTokens)

    /** Reuse the verified download from the proof APK, even if this app is first launched offline. */
    fun launch() {
        if (active?.isActive == true) return
        scope.launch {
            try {
                val legacy = File(context.noBackupFilesDir, "LFM3-1.7B-QAD-Q4_0.gguf")
                val candidate = catalog.models.firstOrNull { m ->
                    m.file == legacy.name && m.bytes == legacy.length() && legacy.isFile && lib.read(m.id) == null
                }
                if (candidate != null) {
                    val ok = withContext(Dispatchers.IO) { checksum(legacy) == candidate.sha256 }
                    if (ok) {
                        val e = entry(candidate)
                        lib.store(e)
                        check(legacy.renameTo(lib.path(e))) { "Could not reuse the existing download." }
                        ui.event("/api/state", "refresh", json())
                    }
                }
                if (prefs.getBoolean("autoload", true)) {
                    val last = prefs.getString("last_model", null)?.let { lib.read(it) }
                    if (last != null && lib.complete(last) && active?.isActive != true && running.optString("state") == "stopped")
                        start(last)
                }
            } catch (e: CancellationException) { throw e }
            catch (_: Exception) { /* Manual retry remains available. */ }
        }
    }

    fun request(id: String, address: String, method: String, body: String) {
        if (!id.matches(Regex("[A-Za-z0-9._:-]{1,90}"))) return
        scope.launch {
            try {
                if (address.length > 4096 || body.length > 256_000 || !address.startsWith("/api/") ||
                    address.startsWith("//") || method !in setOf("GET", "POST"))
                    throw ApiError(400, "Invalid request.")
                val uri = Uri.parse(address)
                val path = uri.path ?: throw ApiError(400, "Invalid route.")
                val args = if (body.isBlank()) json() else JSONObject(body)
                if (path == "/api/chat/completions" && method == "POST") {
                    chat(id, args)
                } else {
                    val value = if (method == "GET") get(path, uri) else post(path, args)
                    ui.result(id, 200, value)
                }
            } catch (e: CancellationException) { throw e }
            catch (e: ApiError) { ui.result(id, e.http, e.extra.put("error", e.message)) }
            catch (e: Exception) { ui.result(id, 400, json("error" to (e.localizedMessage ?: "The operation failed."))) }
        }
    }

    private suspend fun get(path: String, uri: Uri): JSONObject = when (path) {
        "/api/state" -> state()
        "/api/models", "/api/tiers" -> models()
        "/api/status" -> running.copyObject().apply {
            if (optString("state") == "running") {
                put("ok", true)
                put("model", optString("served_name"))
            }
        }
        "/api/scan" -> json("roots" to array(listOf("Android file picker")), "found" to array())
        "/api/hf" -> openHf(uri.getQueryParameter("repo") ?: throw ApiError(400, "Enter owner/repository."))
        "/api/settings" -> settings()
        "/api/llama" -> json("ok" to true, "can_install" to false, "backend" to "CPU", "embedded" to true)
        "/api/agent" -> json("available" to false, "can_install" to false, "reason" to "Pi uses desktop tools and is not included on Android.")
        "/api/connect" -> json("error" to "This Android app runs on the phone and does not expose a network endpoint.")
        else -> {
            val job = Regex("^/api/jobs/([A-Za-z0-9_-]+)$").matchEntire(path)
            val exp = Regex("^/api/models/([A-Za-z0-9._-]+)/export$").matchEntire(path)
            if (job != null) jobs[job.groupValues[1]]?.copyObject() ?: throw ApiError(404, "Job not found.")
            else if (exp != null) {
                val e = find(exp.groupValues[1])
                if (!lib.complete(e)) throw ApiError(409, "Download first.")
                json("command" to lib.exportCommand(e), "profile" to lib.profile(e))
            } else throw ApiError(404, "That desktop route is not available on Android.")
        }
    }

    private suspend fun post(path: String, args: JSONObject): JSONObject {
        when (path) {
            "/api/install" -> {
                val b = budget()
                val m = args.optString("model").takeIf { it.isNotBlank() }?.let { catalog.find(it) ?: throw ApiError(404, "Model not found.") }
                    ?: catalog.recommend(b.total,b.avail,b.free,installed,partials()).model
                    ?: throw ApiError(409, "No recommended model fits the available memory and storage.")
                val verdict = catalog.assess(m,b.total,b.avail,b.free,installed,partials())
                if (!verdict.eligible) throw ApiError(409, verdict.reason)
                return install(entry(m), "install", args)
            }
            "/api/import/hf" -> {
                val repo = args.optString("repo")
                val source = selections[repo] ?: throw ApiError(409, "Read the repository again to refresh verified downloads.")
                val input = args.optJSONArray("files") ?: JSONArray()
                val selected = List(input.length()) { n -> input.optString(n) }
                val bundle = source.groups.firstOrNull { g -> g.files.map { it.path } == selected }
                    ?: throw ApiError(400, "Select one complete GGUF from the repository listing.")
                val files = bundle.files.map { MobileLibrary.Part(it.path.substringAfterLast('/'),it.bytes,it.sha256,it.url) }
                val candidate = MobileLibrary.Entry(MobileLibrary.customId(repo + source.revision + selected.joinToString(",")),
                    repo.substringAfter('/') + " / " + bundle.label, null, quantName(files.first().name), repo, files, 2048)
                val b = budget()
                if (!safeImport(candidate.bytes, b) && !lib.complete(candidate)) throw ApiError(409,
                    "The available memory or storage is too low for this GGUF. No download started.")
                return install(candidate,"hf",args)
            }
            "/api/import/local" -> throw ApiError(400, "Use Android's file picker to import a local GGUF.")
            "/api/stop" -> { stop(); return json("ok" to true) }
            "/api/settings" -> {
                if (args.has("autoload")) prefs.edit().putBoolean("autoload",args.optBoolean("autoload")).apply()
                return settings()
            }
            "/api/chat/reset" -> {
                if (chatting?.isActive == true) throw ApiError(409,"Stop the current response first.")
                engine?.takeIf { it.state.value is InferenceEngine.State.ModelReady }?.resetChat()
                return json("ok" to true)
            }
            "/api/llama/install", "/api/agent/install", "/api/agent/sessions", "/api/agent/stop" ->
                throw ApiError(400, "Desktop runtime downloads and the Pi shell are not available in this Android build.")
        }
        val stop = Regex("^/api/jobs/([A-Za-z0-9_-]+)/cancel$").matchEntire(path)
        if (stop != null) {
            if (stop.groupValues[1] != activeId || active?.isActive != true) throw ApiError(404, "That job is no longer active.")
            active?.cancel()
            return json("ok" to true)
        }
        val m = Regex("^/api/models/([a-z0-9._-]+)/(tune|start|uninstall|export)$").matchEntire(path)
            ?: throw ApiError(404, "That desktop route is not available on Android.")
        val e = find(m.groupValues[1])
        return when (m.groupValues[2]) {
            "tune" -> {
                if (!lib.complete(e)) throw ApiError(409, "Download or import this model first.")
                install(e, "tune", args)
            }
            "start" -> { start(e); json("ok" to true) }
            "uninstall" -> {
                ensureIdle()
                if (loaded?.first == e.id) stop()
                val freed = withContext(Dispatchers.IO) { lib.remove(e) }
                if (prefs.getString("last_model",null) == e.id) prefs.edit().remove("last_model").apply()
                json("ok" to true, "linked" to false, "freed_bytes" to freed)
            }
            else -> json("command" to lib.exportCommand(e), "profile" to lib.profile(e))
        }
    }

    private fun settings() = json("settings" to json("autoload" to prefs.getBoolean("autoload",true)),
        "llama" to json("ok" to true, "can_install" to false), "agent" to json("available" to false, "can_install" to false))
    private fun status(state: String, m: MobileLibrary.Entry? = null, conf: MobileTuneConfig? = null,
        error: String? = null): JSONObject = json("state" to state, "model_id" to m?.id, "name" to m?.name,
            "served_name" to m?.id, "context" to (conf?.contextTokens ?: m?.context), "error" to error,
            "hint" to (if (error != null) "Try the lighter option or a shorter context." else ""),
            "backend" to "Android CPU")
    private fun find(id: String): MobileLibrary.Entry = lib.read(id) ?: throw ApiError(404, "Model not found.")

    private fun contexts(n: Int): JSONObject = json("fastest" to minOf(n,768), "balanced" to minOf(n,1536),
        "quality" to n)
    private fun state(): JSONObject {
        val b=budget()
        val rec=catalog.recommend(b.total,b.avail,b.free,installed,partials())
        val last = rec.model?.let { m ->
            val e = lib.read(m.id)
            json("id" to m.id, "name" to m.name, "repo" to m.repo, "quant" to m.quant, "context" to m.contextTokens,
                "download_gb" to m.bytes/1_000_000_000.0, "fits" to true, "fit_label" to "On-device CPU",
                "fit_text" to rec.reason, "reason" to rec.reason, "notes" to m.notes,
                "native_ctx" to m.contextTokens, "practical_ctx" to m.contextTokens, "license" to m.license, "license_url" to m.licenseUrl,
                "preset_contexts" to contexts(m.contextTokens), "modalities" to array(listOf("text")), "installed" to e?.let { installedEntry(it) })
        } ?: json("error" to rec.reason)
        return json("hardware" to json("has_gpu" to false, "backend" to "ARM64 CPU", "backends" to array(listOf("CPU")),
            "summary" to "${Build.MANUFACTURER} ${Build.MODEL}", "ram_total_mib" to b.total/1048576, "ram_free_mib" to b.avail/1048576,
            "disk_free_gib" to b.free/1073741824.0, "vram_total_mib" to 0, "vram_free_mib" to 0),
            "recommendation" to last, "installed" to array(lib.all().map { installedEntry(it,b) }), "running" to running,
            "llama" to json("ok" to true, "can_install" to false, "from_cli" to true, "embedded" to true),
            "agent" to json("available" to false, "can_install" to false, "sandboxed" to true), "desktop" to false, "platform" to "android",
            "jobs" to array(jobs.values.filter { it.optString("stage") !in terminal }), "models_dir" to "App storage",
            "api" to json("key_required" to false,"autoload" to prefs.getBoolean("autoload",true)), "version" to "0.2.0-android")
    }
    private fun models(): JSONObject {
        val b=budget()
        val selected=catalog.recommend(b.total,b.avail,b.free,installed,partials()).model?.id
        val list=catalog.models.map { m ->
            val verdict=catalog.assess(m,b.total,b.avail,b.free,installed,partials())
            val grade=if(verdict.eligible) "ok" else "no"
            val fit=json("quant" to m.quant, "grade" to grade, "download_gb" to m.bytes/1_000_000_000.0,
                "fit_text" to verdict.reason, "fit_label" to "On-device CPU", "context" to m.contextTokens,
                "status" to if(verdict.eligible) "cpu" else "no", "reason" to verdict.reason)
            json("id" to m.id, "name" to m.name, "repo" to m.repo, "recommended" to (m.id==selected),
                "quant" to m.quant,"default_quant" to m.quant,"quants" to array(listOf(fit)),"grade" to grade,
                "badges" to array(if(m.id==selected) listOf("recommended") else if(!verdict.eligible) listOf("nofit") else emptyList()),
                "notes" to m.notes,"license" to m.license,"license_url" to m.licenseUrl,"native_ctx" to m.contextTokens,
                "practical_ctx" to m.contextTokens,"context" to m.contextTokens,"preset_contexts" to contexts(m.contextTokens),
                "modalities" to array(listOf("text")),"installed" to lib.read(m.id)?.let { installedEntry(it,b) })
        }
        return json("models" to array(list),"budget" to json("ram_mib" to b.total/1048576,"vram_mib" to 0,"unified" to true))
    }
    private fun installedEntry(e: MobileLibrary.Entry, b: Budget = budget()): JSONObject {
        val p=lib.profile(e)
        val ok=e.catalogId?.let { catalog.find(it) }?.let { catalog.assess(it,b.total,b.avail,b.free,installed,partials()).eligible }
            ?: safeImport(e.bytes,b,true)
        return json("id" to e.id, "catalog_id" to e.catalogId, "name" to e.name, "quant" to e.quant, "context" to (p?.optInt("context") ?: e.context),
            "preset" to p?.optString("preset"), "flags" to p?.optJSONObject("flags"), "complete" to lib.complete(e),
            "tuned" to (p?.optBoolean("verified") == true), "decode_tok_s" to (p?.optDouble("decode_tok_s",0.0) ?: 0.0),
            "prefill_tok_s" to 0, "first_token_ms" to p?.optLong("first_token_ms"),
            "bytes_total" to e.bytes, "bytes_done" to lib.bytesDone(e), "source" to if(e.repo != null) "hf" else "local",
            "linked" to false, "custom" to (e.catalogId==null), "fit_status" to if(ok) "cpu" else "no", "grade" to if(ok) "ok" else "no",
            "paths" to array(e.parts.map { it.name }), "model_path" to e.parts.first().name, "preset_contexts" to contexts(e.context))
    }

    private suspend fun openHf(repo: String): JSONObject {
        val selection=withContext(Dispatchers.IO) { MobileHfImport.resolve(repo) }
        if (selections.size >= 8) selections.remove(selections.keys.first())
        selections[selection.repo]=selection
        val b=budget()
        return json("repo" to selection.repo, "revision" to selection.revision, "mmproj" to array(),
            "groups" to array(selection.groups.map { g ->
                val size=g.files.sumOf { it.bytes }
                val expected=MobileLibrary.customId(selection.repo+selection.revision+g.files.joinToString(",") { it.path })
                val exists=lib.read(expected)?.let { lib.complete(it) } == true
                val safe=safeImport(size,b,exists)
                json("key" to g.label, "label" to g.label, "quant" to quantName(g.files.first().path), "size" to size,
                    "files" to array(g.files.map { it.path }), "complete" to true, "shards" to g.files.size,
                    "fit" to if(safe) "cpu" else "no", "fit_label" to if(safe) "On-device CPU" else "Insufficient memory or storage",
                    "installed" to exists)
            }))
    }

    private fun safeImport(size: Long, b: Budget, cached: Boolean = false): Boolean =
        size in 1..(8L*1024*1024*1024) && b.total > size + 1400L*1024*1024 &&
        b.avail > size + 768L*1024*1024 && (cached || b.free > size + 128L*1024*1024)

    private fun ensureIdle() {
        if (active?.isActive == true) throw ApiError(409, "Another job is running.", json("job_id" to activeId))
        if (chatting?.isActive == true) throw ApiError(409, "Stop the current response first.")
    }

    private suspend fun runtime(): InferenceEngine {
        val e=engine ?: withContext(Dispatchers.Default) { AiChat.getInferenceEngine(context) }.also { engine=it }
        val current=e.state.first { it is InferenceEngine.State.Initialized || it is InferenceEngine.State.ModelReady || it is InferenceEngine.State.Error }
        if (current is InferenceEngine.State.Error) {
            withContext(Dispatchers.IO) { e.cleanUp() }
            loaded=null
        }
        return e
    }
    private suspend fun load(e: MobileLibrary.Entry, config: MobileTuneConfig) {
        val rt=runtime()
        if (loaded!=Pair(e.id,config) || rt.state.value !is InferenceEngine.State.ModelReady) {
            if (rt.state.value is InferenceEngine.State.ModelReady) withContext(Dispatchers.IO) { rt.cleanUp() }
            loaded=null
            rt.loadModel(lib.path(e).absolutePath,config)
            loaded=Pair(e.id,config)
        }
    }
    private fun safeConfig(e: MobileLibrary.Entry): MobileTuneConfig {
        val p=lib.profile(e)
        return MobileTuneConfig((p?.optInt("context",e.context)?:e.context).coerceIn(512,e.context),(p?.optInt("threads",4)?:4).coerceIn(1,8))
    }
    private fun start(e: MobileLibrary.Entry) {
        ensureIdle()
        if (!lib.complete(e)) throw ApiError(409,"Download this model first.")
        running=status("starting",e)
        val id=newJob("start",e,json("start" to true))
        beginJob(id) {
            update(id,"starting","Opening the local model…")
            val config=safeConfig(e)
            load(e,config)
            running=status("running",e,config)
            prefs.edit().putString("last_model",e.id).apply()
            update(id,"done","Model ready.")
        }
    }
    private suspend fun stop() {
        ensureIdle()
        val rt=engine
        if (rt?.state?.value?.let { it is InferenceEngine.State.ModelReady || it is InferenceEngine.State.Error }==true) {
            withContext(Dispatchers.IO) { rt.cleanUp() }
        }
        loaded=null
        running=status("stopped")
        prefs.edit().remove("last_model").apply()
    }

    private fun newJob(kind: String, e: MobileLibrary.Entry, opts: JSONObject): String {
        val id="job-"+UUID.randomUUID().toString().substring(0,12)
        if(jobs.size>=20) jobs.remove(jobs.keys.first())
        jobs[id]=json("id" to id,"kind" to kind,"target" to e.id,"stage" to "queued","message" to "Queued",
            "files" to array(e.parts.map { json("path" to it.name,"size" to it.size,"state" to "queued") }),
            "model" to json("id" to (e.catalogId ?: e.id),"name" to e.name,"repo" to e.repo,"quant" to e.quant,"context" to e.context),
            "start" to opts.optBoolean("start",true),"dry_run" to opts.optBoolean("dry_run"),"options" to opts,
            "bytes_done" to lib.bytesDone(e),"bytes_total" to e.bytes,"file_count" to e.parts.size,"percent" to 0,
            "log_tail" to array())
        return id
    }
    private fun beginJob(id:String, action:suspend()->Unit) {
        activeId=id
        ui.keepScreenOn(true)
        active=scope.launch {
            try { action() }
            catch(e:CancellationException) {
                if(running.optString("state")=="starting") running=status("stopped")
                update(id,"cancelled","Stopped. Any partial download was kept.")
                throw e
            } catch(e:Exception) {
                val detail=e.localizedMessage ?: "The operation failed."
                if(running.optString("state")=="starting") running=status("error",error=detail)
                update(id,"error","The job could not finish.", "error" to detail)
            } finally {
                if(activeId==id) activeId=null
                ui.keepScreenOn(chatting?.isActive==true)
                ui.event("/api/state","refresh",json())
            }
        }
    }

    private fun update(id:String, stage:String, message:String,vararg more:Pair<String,Any?>) {
        val job=jobs[id] ?: return
        if(job.optString("stage") in terminal) return
        job.put("stage",stage).put("message",message)
        more.forEach { (k,v)->job.put(k,v ?: JSONObject.NULL) }
        val total=job.optLong("bytes_total")
        if(total>0) job.put("percent",(100.0*job.optLong("bytes_done")/total).coerceIn(0.0,100.0))
        ui.event("/api/jobs/$id/events","progress",job.copyObject())
        if(stage in terminal) ui.event("/api/jobs/$id/events","end",json())
    }

    private fun install(e: MobileLibrary.Entry, kind: String, args: JSONObject): JSONObject {
        ensureIdle()
        val opts=args.copyObject().put("start",args.optBoolean("start",true))
        val id=newJob(kind,e,opts)
        if(opts.optBoolean("dry_run")) {
            update(id,"done","One download; no weights were changed.", "tune_command" to array(listOf("Android embedded llama.cpp")),
                "dest" to "App storage")
            return json("job_id" to id)
        }
        beginJob(id) {
            if(!lib.complete(e)) download(id,e)
            val current=lib.read(e.id) ?: e
            if(!opts.optBoolean("no_tune")) tune(id,current,opts)
            else if (opts.optBoolean("start")) {
                running=status("starting",current)
                val conf=safeConfig(current)
                load(current,conf)
                running=status("running",current,conf)
                prefs.edit().putString("last_model",current.id).apply()
            }
            update(id,"done",if(opts.optBoolean("start")) "Ready: the model runs on this phone." else "Model is in the library.",
                "bytes_done" to current.bytes)
        }
        return json("job_id" to id)
    }

    private suspend fun download(id:String,e: MobileLibrary.Entry) {
        lib.store(e)
        var committed=0L
        e.parts.forEachIndexed { n,p ->
            val ready=committed
            val snapshot={i:Int,st:String->array(e.parts.mapIndexed { k,f->json("path" to f.name,"size" to f.size,
                "state" to if(k<i) "done" else if(k==i) st else "queued") })}
            update(id,"downloading","Downloading the selected model…","file" to p.name,"file_index" to n+1,
                "files" to snapshot(n,"downloading"),"bytes_done" to committed)
            withContext(Dispatchers.IO) {
                val target=lib.path(e,p)
                ModelInstaller.install(URL(requireNotNull(p.url)),target,p.size,requireNotNull(p.sha256),
                    { ensureActive() },
                    { bytes,checking -> scope.launch {
                        val stage=jobs[id]?.optString("stage")
                        if(stage=="downloading" || stage=="verifying")
                            update(id,if(checking) "verifying" else "downloading",if(checking) "Verifying the download…" else "Downloading the selected model…",
                                "bytes_done" to ready+bytes)
                    } })
            }
            committed+=p.size
            update(id,"downloading","File verified.","bytes_done" to committed, "files" to snapshot(n,"done"))
        }
    }

    private fun tuneState(phase:String, seen:List<String>, contextTokens:Int, done:Int,total:Int,rows:List<MobileTuneMeasurement> = emptyList(),
        winner:MobileTuneMeasurement?=null,verified:Boolean=false):JSONObject =
        json("phase" to phase,"seen" to array(seen),"context" to contextTokens,"step" to done,"total" to total,
            "rows" to array(rows.map { measure(it,if(winner?.threads==it.threads) "confirm" else "screen") }),
            "probes" to array(),"validated" to verified,"winner" to winner?.let { measure(it,"confirm") })

    private fun measure(m:MobileTuneMeasurement,phase:String) = json("candidate" to "${m.threads} threads", "label" to "${m.threads} threads",
        "threads" to m.threads,"phase" to phase,"stage" to phase,"ok" to true,"tg" to m.tokensPerSecond,
        "decode_tok_s" to m.tokensPerSecond,"pp" to 0,"first_token_ms" to m.firstTokenMs,"tokens" to m.generatedTokens,
        "elapsed_ms" to m.elapsedMs,"flags" to json("t" to m.threads))

    private suspend fun tune(id:String,e:MobileLibrary.Entry,opts:JSONObject) {
        val preset=opts.optString("preset","balanced").takeIf { it in setOf("fastest","balanced","quality") } ?: "balanced"
        val maxCtx=contexts(e.context).getInt(preset)
        val c=opts.optInt("context",maxCtx).takeIf { it>=512 }?.coerceAtMost(maxCtx) ?: maxCtx
        val rt=runtime()
        val old=loaded
        running=status("stopped")
        loaded=null
        update(id,"tuning","Measuring on your phone…","tune" to tuneState("screen",listOf("screen"),c,0,1))
        val trace=linkedSetOf("screen")
        val result:MobileTuneResult
        try {
            result=rt.tune(lib.path(e).absolutePath,c) { p ->
                scope.launch {
                    if(jobs[id]?.optString("stage")=="tuning") {
                        val phase=when(p.phase) { "confirm","confirming"->"confirm"; "validate","proof","verify","verifying"->"validate"; else->"screen" }
                        trace.add(phase)
                        update(id,"tuning","Measuring on your phone…","tune" to tuneState(phase,trace.toList(),c,p.completed,p.total))
                    }
                }
            }
            check(result.verified) { "The measured profile did not pass the response check. Existing profiles were kept." }
        } catch(e0:CancellationException) { throw e0 }
        catch(e0:Exception) {
            // Never replace the old saved profile on an error. It can still be started from the library.
            if(old!=null) running=status("stopped")
            throw e0
        }
        loaded=Pair(e.id,result.config)
        val profile=json("preset" to preset,"context" to result.config.contextTokens,"threads" to result.config.threads,
            "decode_tok_s" to result.measurement.tokensPerSecond,"first_token_ms" to result.measurement.firstTokenMs,
            "elapsed_ms" to result.elapsedMs,"verified" to result.verified,"backend" to "android-cpu",
            "flags" to json("t" to result.config.threads, "ctk" to "default"),
            "candidates" to array(result.candidates.map { measure(it,"screen") }))
        lib.storeProfile(e,profile)
        update(id,"tuning","The chosen profile produced a response.","tune" to tuneState("validate",listOf("screen","confirm","validate"),
            result.config.contextTokens,1,1,result.candidates,result.measurement,true))
        if(opts.optBoolean("start")) {
            running=status("running",e,result.config)
            prefs.edit().putString("last_model",e.id).apply()
        } else {
            withContext(Dispatchers.IO) { rt.cleanUp() }
            running=status("stopped")
            loaded=null
        }
    }

    fun importPicked(displayName:String, bytes:Long, open:()->InputStream?) {
        try {
            ensureIdle()
            check(safeImport(bytes,budget())) { "This GGUF does not fit the current memory and storage budget." }
            val name=displayName.replace(Regex("[^A-Za-z0-9._ -]"),"_").trim().trimStart('.', '-', '_').take(180)
            check(name.endsWith(".gguf",true)) { "Choose a single .gguf model file." }
            check(!name.matches(Regex(".*-\\d{5}-of-\\d{5}\\.gguf",RegexOption.IGNORE_CASE))) { "For a split GGUF use the Hugging Face importer." }
            val candidate=MobileLibrary.Entry(MobileLibrary.customId("local:"+UUID.randomUUID()),name.substringBeforeLast('.'),null,
                quantName(name),null,listOf(MobileLibrary.Part(name,bytes,null)),2048)
            val id=newJob("import",candidate,json("start" to false))
            beginJob(id) {
                lib.store(candidate)
                update(id,"downloading","Copying the selected file…")
                try {
                    withContext(Dispatchers.IO) {
                        lib.copyGguf(candidate,open() ?: error("Could not open the selected file."),{ensureActive()}) { count->
                            scope.launch { update(id,"downloading","Copying the selected file…","bytes_done" to count) }
                        }
                    }
                } catch(e:Exception) { lib.remove(candidate); throw e }
                update(id,"done","Model copied. No original file was changed.","bytes_done" to bytes)
            }
            ui.imported(json("job_id" to id))
        } catch(e:Exception) { ui.imported(json("error" to (e.localizedMessage ?: "Could not import the file."))) }
    }
    fun exportAllowed(address:String): Pair<MobileLibrary.Entry,String>? {
        val path=Uri.parse(address).path ?: return null
        Regex("^/api/models/([a-z0-9._-]+)/export/(run\\.sh|Modelfile|profile\\.json)$").matchEntire(path)?.let {
            return lib.read(it.groupValues[1])?.let { e->Pair(e,it.groupValues[2]) }
        }
        Regex("^/api/models/([a-z0-9._-]+)\\.tar$").matchEntire(path)?.let {
            return lib.read(it.groupValues[1])?.let { e->Pair(e,"tar") }
        }
        return null
    }
    suspend fun export(e:MobileLibrary.Entry,extra:String,open:()->java.io.OutputStream?) =
        withContext(Dispatchers.IO) {
            (open() ?: error("Could not open the destination.")).use { out->lib.export(e,extra,out) { ensureActive() } }
        }

    private suspend fun chat(id:String, args:JSONObject) {
        if (running.optString("state")!="running") throw ApiError(409,"Start a model first.")
        if (active?.isActive==true || chatting?.isActive==true) throw ApiError(409,"Wait for the previous task.")
        val rt=engine ?: throw ApiError(409,"Start a model first.")
        val input=args.optJSONArray("messages") ?: throw ApiError(400,"No messages.")
        if(input.length()==0 || input.length()>256) throw ApiError(400,"Start a shorter conversation.")
        val prepared=List(input.length()) { i ->
            val o=input.getJSONObject(i)
            MobileChatMessage(o.optString("role"),o.optString("content").take(7000))
        }.filter { it.role in listOf("system","user","assistant") && it.content.isNotBlank() }
        val first=prepared.firstOrNull { it.role=="system" }
        val last=prepared.lastOrNull()?.takeIf { it.role=="user" } ?: throw ApiError(400,"No user message.")
        if (input.getJSONObject(input.length()-1).optString("content").length > 7000)
            throw ApiError(400,"This message is too long for the Android chat. Try a smaller piece.")
        // Error/abort can leave an unanswered user message in the desktop UI's log.
        // Only pass completed pairs to the JNI so it neither repeats nor rejects a turn.
        val pairs=mutableListOf<Pair<MobileChatMessage,MobileChatMessage>>()
        var pending:MobileChatMessage?=null
        prepared.dropLast(1).forEach { m ->
            when(m.role) {
                "user" -> pending=m
                "assistant" -> {
                    pending?.let { pairs.add(Pair(it,m)) }
                    pending=null
                }
            }
        }
        val history=pairs.takeLast(8).flatMap { listOf(it.first,it.second) }
        val tokenLimit=args.optInt("max_tokens",384).coerceIn(1,1024)
        val temperature=args.optDouble("temperature",0.7).coerceIn(0.0,1.5).toFloat()
        chatRequest=id
        ui.keepScreenOn(true)
        chatting=scope.launch {
            var opened=false
            try {
                rt.setChatHistory(listOfNotNull(first)+history)
                ui.result(id,200,json("stream" to true))
                opened=true
                var wrote=false
                rt.sendUserPrompt(last.content,tokenLimit,temperature).collect { token ->
                    wrote=true
                    ui.chunk(id,json("choices" to array(listOf(json("delta" to json("content" to token))))))
                }
                if(wrote) ui.chunk(id,null) else ui.result(id,500,json("error" to "The model did not answer. Try a shorter prompt."))
            } catch(e:CancellationException) { if(opened) ui.chunk(id,null); throw e }
            catch(e:Exception) {
                val info=json("error" to (e.localizedMessage ?: "The model stopped responding."))
                ui.result(id,500,info)
            } finally {
                chatRequest=null
                ui.keepScreenOn(active?.isActive==true)
            }
        }
    }

    fun abort(id:String) { if(chatRequest==id) chatting?.cancel() }
    companion object {
        private val terminal=setOf("done","error","cancelled")
        private fun quantName(value:String):String =
            Regex("(?i)(?:UD-)?(?:IQ|Q)[1-8](?:_[A-Z0-9]+){1,3}").find(value)?.value?.uppercase(Locale.ROOT) ?: "GGUF"
        private fun checksum(file:File):String {
            val digest=MessageDigest.getInstance("SHA-256")
            file.inputStream().use { s->
                val buf=ByteArray(256*1024)
                while(true) {val n=s.read(buf); if(n<0)break; digest.update(buf,0,n)}
            }
            return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
        }
    }
}
