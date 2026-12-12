package com.example.llama

import org.json.JSONObject

private const val MIB: Long = 1024L * 1024L
private const val DISK_RESERVE_BYTES: Long = 256L * MIB

/**
 * Download metadata. RAM thresholds are deliberately conservative admission
 * estimates, not a claim that a file of [bytes] bytes uses that much RAM.
 */
data class MobileModel(
    val id: String,
    val name: String,
    val quant: String,
    val repo: String,
    val revision: String,
    val file: String,
    val bytes: Long,
    val sha256: String,
    val contextTokens: Int,
    val recommendedMinTotalRamBytes: Long,
    val recommendedMinAvailableRamBytes: Long,
    val automatic: Boolean,
    val license: String,
    val licenseUrl: String,
    val evidence: String,
    val notes: String,
) {
    // Both repository components and the single file segment are validated at load time.
    val downloadUrl: String get() = "https://huggingface.co/$repo/resolve/$revision/$file"
}

data class MobileEligibility(val eligible: Boolean, val reason: String, val code: String)
data class MobileRecommendation(val model: MobileModel?, val reason: String)

/** A small, revision-pinned mobile catalog; its order defines recommendation priority. */
class MobileCatalog private constructor(val models: List<MobileModel>) {
    fun find(id: String): MobileModel? = models.firstOrNull { it.id == id }

    fun assess(
        model: MobileModel,
        totalRamBytes: Long,
        availableRamBytes: Long,
        freeDiskBytes: Long,
        installedIds: Set<String> = emptySet(),
        partialBytesById: Map<String, Long> = emptyMap(),
    ): MobileEligibility {
        if (totalRamBytes < model.recommendedMinTotalRamBytes) {
            return MobileEligibility(false, "This device is below the estimated memory floor for this model.", "total_ram")
        }
        if (availableRamBytes.coerceIn(0, totalRamBytes) < model.recommendedMinAvailableRamBytes) {
            return MobileEligibility(false, "Not enough memory available right now. Close other apps and try again.", "available_ram")
        }
        // Existing usable checkpoints don't allocate another file or require extra disk headroom.
        if (model.id in installedIds) {
            return MobileEligibility(true, "Uses a model already on this device. No new download.", "installed")
        }
        // Only count partial data for the original pinned transfer. If the server ignores Range,
        // the installer still performs its independent full-download space check before replacing it.
        val remaining = model.bytes - (partialBytesById[model.id] ?: 0).coerceIn(0, model.bytes)
        if (freeDiskBytes < remaining + DISK_RESERVE_BYTES) {
            return MobileEligibility(false, "Not enough free storage for this download and its safety margin.", "disk")
        }
        return MobileEligibility(true, "Estimated to fit; Flagtune will verify by running it on this device.", "estimated")
    }

    fun recommend(
        totalRamBytes: Long,
        availableRamBytes: Long,
        freeDiskBytes: Long,
        installedIds: Set<String> = emptySet(),
        partialBytesById: Map<String, Long> = emptyMap(),
    ): MobileRecommendation {
        fun assessOne(model: MobileModel) =
            assess(model, totalRamBytes, availableRamBytes, freeDiskBytes, installedIds, partialBytesById)

        models.firstOrNull { it.id in installedIds && assessOne(it).eligible }?.let {
            return MobileRecommendation(it, assessOne(it).reason)
        }

        for (model in models.filter { it.automatic }) {
            val verdict = assessOne(model)
            if (verdict.eligible) {
                val reason = if (model == models.first { it.automatic }) verdict.reason
                    else "The compact model needs less memory and storage. Its fit is still an estimate."
                return MobileRecommendation(model, reason)
            }
        }

        val reasons = models.filter { it.automatic || it.id in installedIds }.map { assessOne(it).code }.toSet()
        val reason = when {
            "disk" in reasons -> "Free up storage to download a model, or select a compatible model you already have."
            "available_ram" in reasons -> "Close other apps and try again. There isn't enough available memory for a recommended model right now."
            else -> "This device is below the estimated memory floor for the mobile catalog."
        }
        return MobileRecommendation(null, reason)
    }

    companion object {
        private val slug = Regex("[A-Za-z0-9][A-Za-z0-9._-]{0,159}")
        private val id = Regex("[a-z0-9][a-z0-9.-]{0,63}")
        private val commit = Regex("[0-9a-f]{40}")
        private val sha = Regex("[0-9a-f]{64}")

        fun load(json: String): MobileCatalog {
            val catalog = JSONObject(json)
            require(catalog.getInt("schemaVersion") == 1) { "Unsupported mobile catalog version" }
            val entries = catalog.getJSONArray("models")
            require(entries.length() in 1..16) { "Invalid mobile catalog size" }
            val models = (0 until entries.length()).map { index ->
                val model = entries.getJSONObject(index)
                val modelId = model.getString("id")
                val repo = model.getString("repo")
                val repoParts = repo.split('/')
                val revision = model.getString("revision")
                val file = model.getString("file")
                val digest = model.getString("sha256")
                val bytes = model.getLong("bytes")
                val context = model.getInt("contextTokens")
                val total = model.getLong("minimumTotalRamMiB")
                val available = model.getLong("minimumAvailableRamMiB")
                val licenseUrl = model.getString("licenseUrl")
                require(modelId.matches(id) && ".." !in modelId && repoParts.size == 2 && repoParts.all { it.matches(slug) })
                require(file.matches(slug) && file.endsWith(".gguf") && revision.matches(commit) && digest.matches(sha))
                require(bytes in 1..(16L * 1024L * MIB) && context in 512..8192)
                require(total in 512..65536 && available in 256..total)
                require(licenseUrl.startsWith("https://"))
                MobileModel(
                    modelId, model.getString("name"), model.getString("quant"), repo, revision, file,
                    bytes, digest, context, total * MIB, available * MIB, model.getBoolean("automatic"),
                    model.getString("license"), licenseUrl, model.getString("evidence"), model.getString("notes"),
                )
            }
            require(models.map { it.id }.distinct().size == models.size && models.any { it.automatic }) {
                "Mobile catalog needs unique IDs and at least one recommendation"
            }
            return MobileCatalog(models)
        }
    }
}
