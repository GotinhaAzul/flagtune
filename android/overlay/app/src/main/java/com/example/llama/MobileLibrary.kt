package com.example.llama

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.nio.charset.StandardCharsets
import java.security.MessageDigest

internal fun json(vararg entries: Pair<String, Any?>): JSONObject = JSONObject().also { o ->
    entries.forEach { (k, v) -> o.put(k, v ?: JSONObject.NULL) }
}
internal fun array(entries: Iterable<Any?> = emptyList()): JSONArray = JSONArray().also { out ->
    entries.forEach { out.put(it ?: JSONObject.NULL) }
}
internal fun JSONObject.copyObject(): JSONObject = JSONObject(toString())

internal class MobileLibrary(val root: File) {
    init { check(root.isDirectory || root.mkdirs()) { "Could not open the model library." } }

    data class Part(val name: String, val size: Long, val sha256: String?, val url: String? = null) {
        init {
            require(name.matches(Regex("[A-Za-z0-9][A-Za-z0-9._ -]{0,198}\\.gguf", RegexOption.IGNORE_CASE)))
            require(size > 0)
            require(sha256 == null || sha256.matches(Regex("[0-9a-f]{64}")))
            require(url == null || url.startsWith("https://huggingface.co/"))
        }
        fun toJson() = json("name" to name, "size" to size, "sha256" to sha256, "url" to url)
    }

    data class Entry(
        val id: String, val name: String, val catalogId: String?, val quant: String,
        val repo: String?, val parts: List<Part>, val context: Int
    ) {
        init {
            require(id.matches(Regex("[a-z0-9][a-z0-9._-]{0,95}")) && id != "." && id != "..")
            require(parts.isNotEmpty() && parts.distinctBy { it.name }.size == parts.size)
            require(parts.size <= 32)
            require(context in 512..8192)
        }
        val bytes: Long get() = parts.sumOf { it.size }
        fun toJson() = json(
            "id" to id, "name" to name, "catalog_id" to catalogId, "quant" to quant, "repo" to repo,
            "parts" to array(parts.map { it.toJson() }), "context" to context
        )
    }

    fun dirs(id: String): File {
        require(id.matches(Regex("[a-z0-9][a-z0-9._-]{0,95}")) && id != "." && id != "..")
        return File(root, id)
    }
    fun path(entry: Entry, part: Part = entry.parts.first()): File = File(dirs(entry.id), part.name)
    fun complete(entry: Entry): Boolean = entry.parts.all { path(entry, it).isFile && path(entry, it).length() == it.size }
    fun bytesDone(entry: Entry): Long = entry.parts.sumOf {
        val file = path(entry, it)
        if (file.isFile && file.length() == it.size) it.size
        else File(file.path + ".part").length().coerceAtMost(it.size)
    }

    fun store(entry: Entry) {
        val dir = dirs(entry.id)
        check(dir.isDirectory || dir.mkdirs())
        atomicJson(File(dir, "model.json"), entry.toJson())
    }
    fun profile(entry: Entry): JSONObject? = loadJson(File(dirs(entry.id), "profile.json"))
    fun storeProfile(entry: Entry, profile: JSONObject) = atomicJson(File(dirs(entry.id), "profile.json"), profile)
    fun all(): List<Entry> = root.listFiles()?.asSequence()?.filter { it.isDirectory }
        ?.mapNotNull { runCatching { read(it.name) }.getOrNull() }?.sortedBy { it.name.lowercase() }?.toList() ?: emptyList()
    fun read(id: String): Entry? {
        val j = loadJson(File(dirs(id), "model.json")) ?: return null
        if (j.getString("id") != id) return null
        val p = j.getJSONArray("parts")
        fun JSONObject.nullable(k: String): String? = if (isNull(k)) null else getString(k)
        return Entry(id, j.getString("name"), j.nullable("catalog_id"), j.getString("quant"), j.nullable("repo"),
            List(p.length()) { k -> p.getJSONObject(k).let { Part(it.getString("name"), it.getLong("size"), it.nullable("sha256"), it.nullable("url")) } },
            j.getInt("context"))
    }
    fun remove(entry: Entry): Long {
        val bytes = dirs(entry.id).walkTopDown().filter { it.isFile }.sumOf { it.length() }
        check(dirs(entry.id).deleteRecursively()) { "Could not remove the downloaded files." }
        return bytes
    }

    fun copyGguf(entry: Entry, stream: InputStream, cancel: () -> Unit, progress: (Long) -> Unit) {
        val f = path(entry)
        val tmp = File(f.path + ".import")
        try {
            stream.use { input ->
                val header = ByteArray(4)
                check(input.readNBytes(header, 0, 4) == 4 && header.contentEquals(byteArrayOf(71, 71, 85, 70))) { "This file is not a GGUF." }
                tmp.outputStream().use { output ->
                    output.write(header)
                    val buf = ByteArray(256 * 1024)
                    var size = 4L
                    var tick = 0L
                    while (true) {
                        cancel()
                        val n = input.read(buf)
                        if (n < 0) break
                        size += n
                        check(size <= entry.bytes) { "The file changed while it was copying." }
                        output.write(buf, 0, n)
                        if (size - tick >= 2L * 1024 * 1024) { progress(size); tick = size }
                    }
                    check(size == entry.bytes) { "The file is incomplete." }
                }
            }
            cancel()
            check(tmp.renameTo(f)) { "Could not save the copied file." }
        } finally { tmp.delete() }
    }

    fun exportCommand(entry: Entry): String {
        val p = profile(entry)
        val c = p?.optInt("context", entry.context) ?: entry.context
        val t = p?.optInt("threads", 4) ?: 4
        return "llama-server -m '${entry.parts.first().name.replace("'", "'\\''")}' -c $c -t $t"
    }
    fun export(entry: Entry, extra: String, out: OutputStream, cancel: () -> Unit) {
        val cmd = exportCommand(entry)
        val runner = "#!/bin/sh\nset -eu\ncd \"\$(dirname \"\$0\")\"\nexec $cmd \"\$@\"\n"
        val modelfile = "FROM ./${entry.parts.first().name}\n"
        when (extra) {
            "run.sh" -> out.write(runner.toByteArray())
            "Modelfile" -> out.write(modelfile.toByteArray())
            "profile.json" -> out.write((profile(entry) ?: json()).toString(2).toByteArray())
            "tar" -> {
                check(complete(entry)) { "Download the weights before exporting." }
                val t = TarStream(out)
                entry.parts.forEach { p -> path(entry, p).inputStream().use { t.write(p.name, p.size, it, cancel) } }
                t.text("run.sh", runner, cancel)
                t.text("Modelfile", modelfile, cancel)
                t.text("profile.json", (profile(entry) ?: json()).toString(2), cancel)
                t.finish()
            }
            else -> error("That export is not available.")
        }
    }

    companion object {
        fun loadJson(f: File): JSONObject? = runCatching { if (f.isFile) JSONObject(f.readText()) else null }.getOrNull()
        fun atomicJson(f: File, o: JSONObject) {
            val temp = File(f.path + ".tmp")
            temp.writeText(o.toString())
            check(temp.renameTo(f)) { "Could not save settings." }
        }
        fun customId(seed: String): String {
            val md = MessageDigest.getInstance("SHA-256").digest(seed.toByteArray())
            return "gguf-" + md.take(10).joinToString("") { "%02x".format(it.toInt() and 255) }
        }
    }
}

/** Standard POSIX ustar; callers pass only normalized GGUF basenames and fixed text filenames. */
internal class TarStream(private val out: OutputStream) {
    fun write(name: String, size: Long, input: InputStream, cancel: () -> Unit) {
        val h = ByteArray(512)
        fun put(s: String, o: Int, limit: Int) {
            val b = s.toByteArray(StandardCharsets.US_ASCII)
            require(b.size <= limit)
            b.copyInto(h, o)
        }
        fun oct(v: Long, off: Int, len: Int) = put(v.toString(8).padStart(len - 1, '0'), off, len - 1)
        val longName = name.length > 100
        if (longName) {
            val nameBytes = (name + "\u0000").toByteArray()
            headerForLongName(nameBytes)
        }
        put(name.take(100), 0, 100); oct(if (name == "run.sh") 493 else 420, 100, 8)
        oct(0, 108, 8); oct(0, 116, 8); oct(size, 124, 12); oct(0, 136, 12)
        h.fill(32, 148, 156); h[156] = '0'.code.toByte()
        put("ustar\u0000", 257, 6); put("00", 263, 2)
        put(h.sumOf { it.toInt() and 255 }.toString(8).padStart(6, '0') + "\u0000 ", 148, 8)
        out.write(h)
        val buf = ByteArray(256 * 1024)
        var left = size
        while (left > 0) {
            cancel()
            val n = input.read(buf, 0, minOf(buf.size.toLong(), left).toInt())
            check(n > 0) { "The file changed while exporting." }
            out.write(buf, 0, n); left -= n
        }
        out.write(ByteArray(((512 - size % 512) % 512).toInt()))
    }
    private fun headerForLongName(name: ByteArray) {
        val h = ByteArray(512)
        "././@LongLink".toByteArray().copyInto(h)
        "0000644".toByteArray().copyInto(h, 100)
        "0000000".toByteArray().copyInto(h, 108); "0000000".toByteArray().copyInto(h, 116)
        name.size.toString(8).padStart(11, '0').toByteArray().copyInto(h, 124)
        "00000000000".toByteArray().copyInto(h, 136)
        h.fill(32, 148, 156); h[156] = 'L'.code.toByte()
        "ustar\u0000".toByteArray().copyInto(h, 257); "00".toByteArray().copyInto(h, 263)
        (h.sumOf { it.toInt() and 255 }.toString(8).padStart(6, '0') + "\u0000 ").toByteArray().copyInto(h, 148)
        out.write(h); out.write(name); out.write(ByteArray((512 - name.size % 512) % 512))
    }
    fun text(name: String, text: String, cancel: () -> Unit) {
        val b = text.toByteArray()
        write(name, b.size.toLong(), b.inputStream(), cancel)
    }
    fun finish() { out.write(ByteArray(1024)); out.flush() }
}
