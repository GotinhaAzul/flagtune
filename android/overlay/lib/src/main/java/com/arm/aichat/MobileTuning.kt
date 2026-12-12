package com.arm.aichat

/** The replayable configuration of the embedded Android CPU runtime. */
data class MobileTuneConfig(val contextTokens: Int = 2048, val threads: Int = 4) {
    init {
        require(contextTokens in 512..8192) { "Context must be between 512 and 8192 tokens" }
        require(threads in 1..8) { "Thread count must be between 1 and 8" }
    }
}

/** A measured local fixture. Decode throughput excludes time-to-first-token. */
data class MobileTuneMeasurement(
    val threads: Int,
    val tokensPerSecond: Double,
    val firstTokenMs: Long,
    val generatedTokens: Int,
    val elapsedMs: Long,
)

/** Stages: loading, warming, screening, confirming, verifying, done. */
data class MobileTuneProgress(
    val phase: String,
    val completed: Int,
    val total: Int,
    val threads: Int? = null,
)

data class MobileTuneResult(
    val config: MobileTuneConfig,
    val measurement: MobileTuneMeasurement,
    val candidates: List<MobileTuneMeasurement>,
    val elapsedMs: Long,
    val verified: Boolean,
)

/** One completed message supplied by the client. */
data class MobileChatMessage(val role: String, val content: String)
