package com.example.llama

import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.net.URI
import java.net.URL
import java.util.Locale
import javax.net.ssl.HttpsURLConnection

data class HfArtifact(val path: String, val bytes: Long, val sha256: String, val url: String)

data class HfGroup(val label: String, val files: List<HfArtifact>)

data class HfSelection(
    val repo: String,
    val revision: String,
    val groups: List<HfGroup>,
    val projectors: List<HfArtifact> = emptyList()
)

/** Public metadata only. No HF tokens, arbitrary hosts, mutable resolve URLs or unchecked model files. */
object MobileHfImport {
    private const val HOST = "huggingface.co"
    private const val MAX_METADATA_BYTES = 8 * 1024 * 1024
    private const val MAX_SIBLINGS = 24_000
    private const val MAX_TOTAL_MODEL_BYTES = 2_199_023_255_552L // 2 TiB; bounds hostile size claims/aggregation
    private val repoPart = Regex("[A-Za-z0-9_][A-Za-z0-9_.-]{0,94}[A-Za-z0-9_]|[A-Za-z0-9_]")
    private val filePart = Regex("[A-Za-z0-9_][-A-Za-z0-9_.+ ]{0,199}")
    private val commitSha = Regex("[a-fA-F0-9]{40}")
    private val lfsSha = Regex("[a-fA-F0-9]{64}")
    private val shard = Regex("-(\\d{5})-of-(\\d{5})\\.gguf$", RegexOption.IGNORE_CASE)
    private val draftPrefixes = listOf("mtp-", "dspark", "dflash", "draft-", "eagle")
    private val draftDirs = setOf("mtp", "dspark", "dflash", "draft")

    fun resolve(repo: String): HfSelection {
        val normalized = checkedRepo(repo)
        val endpoint = URL("https://$HOST/api/models/$normalized?blobs=true")
        val connection = endpoint.openConnection() as HttpsURLConnection
        connection.instanceFollowRedirects = false
        connection.connectTimeout = 15_000
        connection.readTimeout = 20_000
        connection.setRequestProperty("Accept", "application/json")
        connection.setRequestProperty("Accept-Encoding", "identity")
        try {
            when (val code = connection.responseCode) {
                200 -> Unit
                401, 403 -> throw IOException("This Hugging Face model requires access. Choose a public model.")
                404 -> throw IOException("Hugging Face repo not found. Check owner/name.")
                429 -> throw IOException("Hugging Face is rate limiting requests. Try again later.")
                else -> throw IOException("Hugging Face metadata request failed (HTTP $code).")
            }
            val announced = connection.contentLengthLong
            if (announced > MAX_METADATA_BYTES) throw IOException("This Hugging Face file listing is too large.")
            val bytes = connection.inputStream.use { input ->
                val out = ByteArrayOutputStream()
                val buffer = ByteArray(16_384)
                while (true) {
                    val n = input.read(buffer)
                    if (n < 0) break
                    if (out.size() + n > MAX_METADATA_BYTES) throw IOException("This Hugging Face file listing is too large.")
                    out.write(buffer, 0, n)
                }
                out.toByteArray()
            }
            return parseManifest(normalized, bytes.toString(Charsets.UTF_8))
        } finally {
            connection.disconnect()
        }
    }

    fun checkedRepo(value: String): String {
        val repo = value.trim()
        val pieces = repo.split('/')
        require(
            pieces.size == 2 && pieces.all { repoPart.matches(it) && !it.contains("..") && !it.contains("--") }
        ) { "Enter a Hugging Face repo as owner/name." }
        return repo
    }

    /** Kept separate so exact discovery/selection policies can be exercised with a real public manifest. */
    internal fun parseManifest(requestedRepo: String, manifest: String): HfSelection {
        val requested = checkedRepo(requestedRepo)
        val json = JSONObject(manifest)
        if (json.opt("private") != false || json.opt("gated") != false || json.optBoolean("disabled")) {
            throw IOException("This Hugging Face model requires access. Choose a public model.")
        }
        val canonical = checkedRepo(json.optString("id"))
        if (!canonical.equals(requested, ignoreCase = true)) throw IOException("Unexpected Hugging Face repo.")
        val revision = json.optString("sha").lowercase(Locale.ROOT)
        if (!commitSha.matches(revision)) throw IOException("The repo did not supply an immutable revision.")
        val siblings = json.optJSONArray("siblings") ?: throw IOException("No model files found in this repo.")
        if (siblings.length() > MAX_SIBLINGS) throw IOException("This Hugging Face file listing is too large.")

        // Track even invalid entries so a duplicate/malformed shard cannot be mistaken for a complete set.
        val paths = linkedMapOf<String, HfArtifact?>()
        for (index in 0 until siblings.length()) {
            val metadata = siblings.optJSONObject(index) ?: continue
            val path = metadata.optString("rfilename")
            if (!path.endsWith(".gguf", ignoreCase = true) || !safeRelativePath(path)) continue
            if (paths.containsKey(path)) {
                paths[path] = null
                continue
            }
            paths[path] = verifiedArtifact(canonical, revision, path, metadata)
        }

        val projectors = mutableListOf<HfArtifact>()
        val singles = mutableListOf<HfGroup>()
        val splitGroups = linkedMapOf<String, MutableList<SplitPart>>()
        for ((path, artifact) in paths) {
            val normalized = path.lowercase(Locale.ROOT)
            val name = normalized.substringAfterLast('/')
            if ("mmproj" in normalized) {
                if (artifact != null && shard.find(path) == null) projectors.add(artifact)
                continue
            }
            if (name.startsWith("imatrix") || draftPrefixes.any { name.startsWith(it) } ||
                normalized.split('/').dropLast(1).any { it in draftDirs }) continue

            val match = shard.find(path)
            if (match == null) {
                if (artifact != null) singles.add(HfGroup(path.dropLast(5), listOf(artifact)))
                continue
            }
            val key = path.substring(0, match.range.first)
            splitGroups.getOrPut(key) { mutableListOf() }.add(
                SplitPart(match.groupValues[1].toInt(), match.groupValues[2].toInt(), artifact)
            )
        }

        val groups = (singles + splitGroups.mapNotNull { (label, parts) ->
            val total = parts.first().total
            if (total < 1 || parts.size != total || parts.any { it.total != total || it.artifact == null }) {
                return@mapNotNull null
            }
            val sorted = parts.sortedBy { it.index }
            if (sorted.withIndex().any { (i, part) -> part.index != i + 1 }) return@mapNotNull null
            val files = sorted.map { it.artifact!! }
            var bytes = 0L
            for (file in files) {
                if (file.bytes > MAX_TOTAL_MODEL_BYTES - bytes) return@mapNotNull null
                bytes += file.bytes
            }
            HfGroup(label, files)
        }).sortedWith(compareBy<HfGroup> { it.files.sumOf(HfArtifact::bytes) }.thenBy { it.label })
        if (groups.isEmpty()) throw IOException("No complete GGUF with verifiable size and SHA-256 was found.")
        return HfSelection(canonical, revision, groups, projectors.sortedBy(HfArtifact::bytes))
    }

    private data class SplitPart(val index: Int, val total: Int, val artifact: HfArtifact?)

    private fun safeRelativePath(path: String): Boolean =
        path.length <= 1024 && path.split('/').let { pieces ->
            pieces.size <= 10 && pieces.all { filePart.matches(it) && !it.endsWith(' ') && !it.endsWith('.') }
        }

    private fun exactBytes(value: Any?): Long? =
        (value as? Number)?.toString()?.toLongOrNull()?.takeIf { it in 1..MAX_TOTAL_MODEL_BYTES }

    private fun verifiedArtifact(repo: String, revision: String, path: String, metadata: JSONObject): HfArtifact? {
        val lfs = metadata.optJSONObject("lfs") ?: return null
        val sha = lfs.optString("sha256").lowercase(Locale.ROOT)
        if (!lfsSha.matches(sha)) return null
        val size = exactBytes(metadata.opt("size")) ?: return null
        if (exactBytes(lfs.opt("size")) != size) return null
        // Construct from already validated path components, so names with spaces and + remain opaque file names.
        val url = URI("https", HOST, "/$repo/resolve/$revision/$path", null).toASCIIString()
        return HfArtifact(path, size, sha, url)
    }
}
