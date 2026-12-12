package com.example.llama

import android.content.ContentResolver
import android.net.Uri
import android.provider.DocumentsContract as Docs
import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FilterInputStream
import java.io.InputStream
import java.io.IOException
import java.util.UUID

/** The picker grants a tree, never a desktop path. Only listed document IDs can be opened. */
internal class MobileWork(private val resolver: ContentResolver, private val cache: File) {
    @Volatile private var documents = emptyMap<String, Uri>()
    @Volatile private var pickedImage: Pair<String, Uri>? = null
    private var export: Export? = null
    data class Export(val id: String, val file: File, val size: Int, var ready: Boolean = false)

    fun list(tree: Uri): JSONObject {
        check(Docs.isTreeUri(tree))
        val root = Docs.getTreeDocumentId(tree)
        val rootUri = Docs.buildDocumentUriUsingTree(tree, root)
        val name = resolver.query(rootUri, arrayOf(Docs.Document.COLUMN_DISPLAY_NAME), null, null, null)
            ?.use { if (it.moveToFirst()) it.getString(0) else null } ?: "Work folder"
        data class Folder(val id: String, val prefix: String, val depth: Int)
        val folders = ArrayDeque<Folder>()
        folders.add(Folder(root, "", 0))
        val entries = JSONArray()
        val next = mutableMapOf<String, Uri>()
        val cols = arrayOf(Docs.Document.COLUMN_DOCUMENT_ID, Docs.Document.COLUMN_DISPLAY_NAME,
            Docs.Document.COLUMN_MIME_TYPE, Docs.Document.COLUMN_SIZE)
        var seen = 0
        var limited = false
        while (folders.isNotEmpty() && seen < 2000 && next.size < 250) {
            val (id, prefix, depth) = folders.removeFirst()
            val children = Docs.buildChildDocumentsUriUsingTree(tree, id)
            try {
                resolver.query(children, cols, null, null, null)?.use { row ->
                    while (row.moveToNext()) {
                        if (++seen > 2000 || next.size >= 250) { limited = true; break }
                        val doc = row.getString(0) ?: continue
                        val title = row.getString(1) ?: continue
                        if (title.startsWith(".") || '/' in title || title.length > 255) continue
                        if (row.getString(2) == Docs.Document.MIME_TYPE_DIR) {
                            if (depth < 8) folders.addLast(Folder(doc, "$prefix$title/", depth + 1))
                            else limited = true
                        } else if (title.lowercase().let { it.endsWith(".design.svg") || it.substringAfterLast('.') in extensions }) {
                            if (!row.isNull(3) && row.getLong(3) > MAX_BYTES) { limited = true; continue }
                            val key = UUID.randomUUID().toString()
                            next[key] = Docs.buildDocumentUriUsingTree(tree, doc)
                            entries.put(JSONObject().put("id", key).put("name", title).put("path", prefix + title))
                        }
                    }
                } ?: error("The selected folder could not be read.")
            } catch (e: Exception) {
                if (depth == 0) throw e
                limited = true
            }
        }
        documents = next.toMap()
        return JSONObject().put("name", name).put("entries", entries).put("limited", limited || folders.isNotEmpty())
    }

    fun selectImage(uri: Uri): JSONObject {
        val mime = resolver.getType(uri) ?: error("Android did not report an image type.")
        if (mime !in imageTypes) error("Choose a PNG, JPEG, WebP or GIF image.")
        val id = UUID.randomUUID().toString()
        pickedImage = id to uri
        return JSONObject().put("id", id).put("name", "Selected image").put("mime", mime)
    }

    fun open(id: String): InputStream? {
        val doc = documents[id] ?: pickedImage?.takeIf { it.first == id }?.second ?: return null
        val input = resolver.openInputStream(doc) ?: return null
        return object : FilterInputStream(input) {
            private var used = 0L
            private fun record(n: Int): Int {
                if (n > 0) used += n
                if (used > MAX_BYTES) throw IOException("This document exceeds the Android Work limit.")
                return n
            }
            override fun read(): Int = super.read().also { if (it != -1) record(1) }
            override fun read(b: ByteArray, off: Int, len: Int): Int =
                record(super.read(b, off, minOf(len, MAX_BYTES - used.toInt() + 1)))
            override fun skip(n: Long): Long = super.skip(minOf(n, MAX_BYTES - used + 1)).also { record(it.toInt()) }
        }
    }

    @Synchronized fun begin(size: Int): String {
        if (size !in 1..MAX_BYTES || export != null) return ""
        val file = File.createTempFile("work-export-", ".bin", cache)
        val id = UUID.randomUUID().toString()
        export = Export(id, file, size)
        return id
    }

    @Synchronized fun append(id: String, encoded: String): Boolean {
        val active = export?.takeIf { it.id == id && !it.ready } ?: return false
        if (encoded.length > 65_536) return false
        val chunk = Base64.decode(encoded, Base64.NO_WRAP)
        if (active.file.length() + chunk.size > active.size) return false
        active.file.appendBytes(chunk)
        return true
    }

    @Synchronized fun ready(id: String): Export? {
        val active = export?.takeIf { it.id == id && !it.ready && it.file.length() == it.size.toLong() } ?: return null
        active.ready = true
        return active
    }

    @Synchronized fun finish(id: String, cancelReady: Boolean = false) {
        export?.takeIf { it.id == id && (cancelReady || !it.ready) }?.let {
            it.file.delete()
            export = null
        }
    }

    @Synchronized fun close() {
        documents = emptyMap()
        pickedImage = null
        export?.file?.delete()
        export = null
    }

    companion object {
        const val MAX_BYTES = 30 * 1024 * 1024
        private val extensions = setOf("pdf", "xlsx", "docx")
        val imageTypes = setOf("image/png", "image/jpeg", "image/webp", "image/gif")
        val mimeTypes = mapOf(
            "pdf" to "application/pdf",
            "xlsx" to "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "docx" to "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "svg" to "image/svg+xml",
            "png" to "image/png",
        )
    }
}
