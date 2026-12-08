package com.arm.aichat.internal

import android.content.Context
import android.util.Log
import com.arm.aichat.InferenceEngine
import com.arm.aichat.MobileChatMessage
import com.arm.aichat.MobileTuneConfig
import com.arm.aichat.MobileTuneMeasurement
import com.arm.aichat.MobileTuneProgress
import com.arm.aichat.MobileTuneResult
import com.arm.aichat.UnsupportedArchitectureException
import com.arm.aichat.internal.InferenceEngineImpl.Companion.getInstance
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import kotlin.coroutines.coroutineContext

/**
 * JNI wrapper for the llama.cpp library providing Android-friendly access to large language models.
 *
 * This class implements a singleton pattern for managing the lifecycle of a single LLM instance.
 * All operations are executed on a dedicated single-threaded dispatcher to ensure thread safety
 * with the underlying C++ native code.
 *
 * The typical usage flow is:
 * 1. Get instance via [getInstance]
 * 2. Load a model with [loadModel]
 * 3. Send prompts with [sendUserPrompt]
 * 4. Generate responses as token streams
 * 5. Perform [cleanUp] when done with a model
 * 6. Properly [destroy] when completely done
 *
 * State transitions are managed automatically and validated at each operation.
 *
 * @see ai_chat.cpp for the native implementation details
 */
internal class InferenceEngineImpl private constructor(
    private val nativeLibDir: String
) : InferenceEngine {

    companion object {
        private const val DEFAULT_TEMP = 0.3f
        private const val TUNE_PROMPT = "Write a numbered list of eight things you might see in a public park. Add a short, distinct description to each item."
        private val TAG = InferenceEngineImpl::class.java.simpleName

        @Volatile
        private var instance: InferenceEngine? = null

        /**
         * Create or obtain [InferenceEngineImpl]'s single instance.
         *
         * @param Context for obtaining native library directory
         * @throws IllegalArgumentException if native library path is invalid
         * @throws UnsatisfiedLinkError if library failed to load
         */
        internal fun getInstance(context: Context) =
            instance ?: synchronized(this) {
                val nativeLibDir = context.applicationInfo.nativeLibraryDir
                require(nativeLibDir.isNotBlank()) { "Expected a valid native library path!" }

                try {
                    Log.i(TAG, "Instantiating InferenceEngineImpl,,,")
                    InferenceEngineImpl(nativeLibDir).also { instance = it }
                } catch (e: UnsatisfiedLinkError) {
                    Log.e(TAG, "Failed to load native library from $nativeLibDir", e)
                    throw e
                }
            }
    }

    /**
     * JNI methods
     * @see ai_chat.cpp
     */
    private external fun init(nativeLibDir: String)

    private external fun load(modelPath: String): Int

    private external fun prepare(contextTokens: Int, threads: Int): Int

    private external fun setThreadCount(threads: Int)

    private external fun resetConversation(temperature: Float)

    private external fun applyTemperature(temperature: Float)

    private external fun replaceHistory(roles: Array<String>, messages: Array<ByteArray>)

    private external fun processUserPrompt(userPrompt: ByteArray, predictLength: Int): Int

    private external fun systemInfo(): String

    private external fun benchModel(pp: Int, tg: Int, pl: Int, nr: Int): String

    private external fun generateNextToken(): String?

    private external fun unload()

    private external fun shutdown()

    private val _state =
        MutableStateFlow<InferenceEngine.State>(InferenceEngine.State.Uninitialized)
    override val state: StateFlow<InferenceEngine.State> = _state.asStateFlow()

    @Volatile
    private var _cancelGeneration = false

    /**
     * Single-threaded coroutine dispatcher & scope for LLama asynchronous operations
     */
    @OptIn(ExperimentalCoroutinesApi::class)
    private val llamaDispatcher = Dispatchers.IO.limitedParallelism(1)
    private val llamaScope = CoroutineScope(llamaDispatcher + SupervisorJob())

    init {
        llamaScope.launch {
            try {
                check(_state.value is InferenceEngine.State.Uninitialized) {
                    "Cannot load native library in ${_state.value.javaClass.simpleName}!"
                }
                _state.value = InferenceEngine.State.Initializing
                Log.i(TAG, "Loading native library...")
                System.loadLibrary("ai-chat")
                init(nativeLibDir)
                _state.value = InferenceEngine.State.Initialized
                Log.i(TAG, "Native library loaded! System info: \n${systemInfo()}")

            } catch (e: CancellationException) {
                throw e
            } catch (e: LinkageError) {
                _state.value = InferenceEngine.State.Error(IOException("Could not load the native runtime", e))
            } catch (e: Exception) {
                _state.value = InferenceEngine.State.Error(e)
            }
        }
    }

    /**
     * Load the LLM
     */
    override suspend fun loadModel(pathToModel: String) =
        loadModel(pathToModel, MobileTuneConfig(threads = defaultThreads()))

    override suspend fun loadModel(pathToModel: String, config: MobileTuneConfig) =
        withContext(llamaDispatcher) {
            check(_state.value is InferenceEngine.State.Initialized) {
                "Cannot load a model in ${_state.value.javaClass.simpleName}"
            }
            try {
                loadOnDispatcher(pathToModel, config)
                coroutineContext.ensureActive()
            } catch (e: CancellationException) {
                unload()
                _state.value = InferenceEngine.State.Initialized
                throw e
            } catch (e: Exception) {
                unload()
                _state.value = InferenceEngine.State.Error(e)
                throw e
            }
        }

    private fun defaultThreads() = (Runtime.getRuntime().availableProcessors() - 2).coerceIn(1, 4)

    private fun loadOnDispatcher(path: String, config: MobileTuneConfig) {
        val file = File(path)
        require(file.isFile && file.canRead()) { "Cannot read the selected model" }
        _state.value = InferenceEngine.State.LoadingModel
        if (load(path) != 0) throw UnsupportedArchitectureException()
        when (prepare(config.contextTokens, config.threads)) {
            0 -> Unit
            2 -> throw IOException("Selected context exceeds this model's trained context size")
            else -> throw IOException("Failed to prepare the model at the selected context size")
        }
        _cancelGeneration = false
        _state.value = InferenceEngine.State.ModelReady
    }

    override suspend fun resetChat() = setChatHistory(emptyList())

    override suspend fun setChatHistory(messages: List<MobileChatMessage>) =
        withContext(llamaDispatcher) {
            check(_state.value is InferenceEngine.State.ModelReady) { "Model is not ready" }
            require(messages.size <= 128) { "Chat history has too many messages" }
            val system = messages.firstOrNull()?.role == "system"
            val turns = if (system) messages.drop(1) else messages
            require(turns.size % 2 == 0 && turns.withIndex().all { (i, msg) ->
                msg.role == if (i % 2 == 0) "user" else "assistant"
            }) { "History must contain completed user/assistant turns after an optional system prompt" }
            val bytes = messages.map { it.content.encodeToByteArray() }
            require(bytes.sumOf { it.size.toLong() } <= 256 * 1024) { "Chat history is too large" }
            resetConversation(DEFAULT_TEMP)
            replaceHistory(messages.map { it.role }.toTypedArray(), bytes.toTypedArray())
        }

    override suspend fun tune(
        pathToModel: String,
        contextTokens: Int,
        onProgress: (MobileTuneProgress) -> Unit,
    ): MobileTuneResult = withContext(llamaDispatcher) {
        val initial = MobileTuneConfig(contextTokens, defaultThreads())
        val wasReady = _state.value is InferenceEngine.State.ModelReady
        check(wasReady || _state.value is InferenceEngine.State.Initialized) { "Engine is busy" }
        val maxThreads = (Runtime.getRuntime().availableProcessors() - 1).coerceIn(1, 6)
        val threads = listOf(2, 4, 6).map { it.coerceAtMost(maxThreads) }.distinct()
        val finalistCount = threads.size.coerceAtMost(2)
        val total = 2 + threads.size + finalistCount * 2
        val start = System.nanoTime()
        var completed = 0
        val job = coroutineContext
        fun progress(phase: String, threads: Int? = null) {
            job.ensureActive()
            onProgress(MobileTuneProgress(phase, completed, total, threads))
        }

        try {
            progress("loading")
            if (wasReady) unload()
            loadOnDispatcher(pathToModel, initial)
            _state.value = InferenceEngine.State.Benchmarking
            progress("warming", initial.threads)
            measureFixture(initial.threads, 6)
            completed++
            val screened = threads.map { count ->
                progress("screening", count)
                measureFixture(count, 18).also { completed++ }
            }
            val finalists = screened.sortedBy(::score).take(finalistCount).map { it.threads }
            val runs = mutableListOf<MobileTuneMeasurement>()
            repeat(2) { round ->
                val order = if (round == 0) finalists else finalists.reversed()
                for (count in order) {
                    progress("confirming", count)
                    runs += measureFixture(count, 24)
                    completed++
                }
            }
            val candidates = finalists.map { count ->
                val samples = runs.filter { it.threads == count }
                MobileTuneMeasurement(
                    count, samples.map { it.tokensPerSecond }.average(),
                    samples.map { it.firstTokenMs }.average().toLong(),
                    samples.minOf { it.generatedTokens },
                    samples.map { it.elapsedMs }.average().toLong(),
                )
            }
            val fastest = candidates.minOf(::score)
            val winner = candidates.filter { score(it) <= fastest * 1.03 }.minBy { it.threads }
            progress("verifying", winner.threads)
            measureFixture(winner.threads, 12, DEFAULT_TEMP, minTokens = 2)
            completed++
            resetConversation(DEFAULT_TEMP)
            _state.value = InferenceEngine.State.ModelReady
            progress("done", winner.threads)
            MobileTuneResult(
                MobileTuneConfig(contextTokens, winner.threads), winner, candidates,
                (System.nanoTime() - start) / 1_000_000, true,
            )
        } catch (e: CancellationException) {
            unload()
            _state.value = InferenceEngine.State.Initialized
            throw e
        } catch (e: Exception) {
            unload()
            _state.value = InferenceEngine.State.Error(e)
            throw e
        }
    }

    private fun score(sample: MobileTuneMeasurement) =
        sample.firstTokenMs + 23_000.0 / sample.tokensPerSecond

    private suspend fun measureFixture(
        threads: Int,
        tokenBudget: Int,
        temperature: Float = 0f,
        minTokens: Int = 4,
    ): MobileTuneMeasurement {
        val job = coroutineContext
        job.ensureActive()
        setThreadCount(threads)
        resetConversation(temperature)
        val start = System.nanoTime()
        if (processUserPrompt(TUNE_PROMPT.encodeToByteArray(), tokenBudget) != 0) {
            throw IOException("Could not run the local calibration prompt")
        }
        var tokens = 0
        var firstStep = 0L
        var firstText = 0L
        var last = start
        while (tokens < tokenBudget) {
            job.ensureActive()
            val text = generateNextToken() ?: break
            last = System.nanoTime()
            if (tokens == 0) firstStep = last
            tokens++
            if (firstText == 0L && text.isNotBlank()) firstText = last
        }
        job.ensureActive()
        if (tokens < minTokens || firstText == 0L || last <= firstStep) {
            throw IOException("Model did not produce enough text to verify tuning")
        }
        return MobileTuneMeasurement(
            threads, (tokens - 1) * 1_000_000_000.0 / (last - firstStep),
            (firstText - start) / 1_000_000, tokens, (last - start) / 1_000_000,
        )
    }

    /**
     * Replace the current conversation with a plain text system prompt.
     */
    override suspend fun setSystemPrompt(systemPrompt: String) {
        require(systemPrompt.isNotBlank()) { "Cannot use an empty system prompt" }
        setChatHistory(listOf(MobileChatMessage("system", systemPrompt)))
    }

    /**
     * Send plain text user prompt to LLM, which starts generating tokens in a [Flow]
     */
    override fun sendUserPrompt(
        message: String,
        predictLength: Int,
    ): Flow<String> = sendUserPrompt(message, predictLength, DEFAULT_TEMP)

    override fun sendUserPrompt(
        message: String,
        predictLength: Int,
        temperature: Float,
    ): Flow<String> = flow {
        require(temperature.isFinite() && temperature in 0f..2f) { "Temperature must be between 0 and 2" }
        require(message.isNotEmpty()) { "User prompt discarded due to being empty!" }
        val prompt = message.encodeToByteArray()
        require(prompt.size <= 128 * 1024) { "User prompt is too large" }
        check(_state.value is InferenceEngine.State.ModelReady) {
            "User prompt discarded due to: ${_state.value.javaClass.simpleName}"
        }

        try {
            Log.i(TAG, "Sending user prompt...")
            _state.value = InferenceEngine.State.ProcessingUserPrompt

            applyTemperature(temperature)
            val result = processUserPrompt(prompt, predictLength)
            if (result != 0) {
                throw IOException(
                    if (result == 1) "The conversation does not fit in the context or chat template"
                    else "The model could not process the prompt"
                )
            }

            Log.i(TAG, "User prompt processed. Generating assistant prompt...")
            _state.value = InferenceEngine.State.Generating
            while (!_cancelGeneration) {
                coroutineContext.ensureActive()
                generateNextToken()?.let { utf8token ->
                    if (utf8token.isNotEmpty()) emit(utf8token)
                } ?: break
            }
            if (_cancelGeneration) {
                Log.i(TAG, "Assistant generation aborted per requested.")
            } else {
                Log.i(TAG, "Assistant generation complete. Awaiting user prompt...")
            }
            _state.value = InferenceEngine.State.ModelReady
        } catch (e: CancellationException) {
            Log.i(TAG, "Assistant generation's flow collection cancelled.")
            _state.value = InferenceEngine.State.ModelReady
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Error during generation!", e)
            _state.value = InferenceEngine.State.ModelReady
            throw e
        }
    }.flowOn(llamaDispatcher)

    /**
     * Benchmark the model
     */
    override suspend fun bench(pp: Int, tg: Int, pl: Int, nr: Int): String =
        withContext(llamaDispatcher) {
            check(_state.value is InferenceEngine.State.ModelReady) {
                "Benchmark request discarded due to: $state"
            }
            Log.i(TAG, "Start benchmark (pp: $pp, tg: $tg, pl: $pl, nr: $nr)")
            _state.value = InferenceEngine.State.Benchmarking
            benchModel(pp, tg, pl, nr).also {
                _state.value = InferenceEngine.State.ModelReady
            }
        }

    /**
     * Unloads the model and frees resources, or reset error states
     */
    override fun cleanUp() {
        _cancelGeneration = true
        runBlocking(llamaDispatcher) {
            when (val state = _state.value) {
                is InferenceEngine.State.ModelReady -> {
                    Log.i(TAG, "Unloading model and free resources...")
                    _state.value = InferenceEngine.State.UnloadingModel

                    unload()

                    _state.value = InferenceEngine.State.Initialized
                    Log.i(TAG, "Model unloaded!")
                    Unit
                }

                is InferenceEngine.State.Error -> {
                    Log.i(TAG, "Resetting error states...")
                    unload()
                    _state.value = InferenceEngine.State.Initialized
                    Log.i(TAG, "States reset!")
                    Unit
                }

                else -> throw IllegalStateException("Cannot unload model in ${state.javaClass.simpleName}")
            }
        }
    }

    /**
     * Cancel all ongoing coroutines and free GGML backends
     */
    override fun destroy() {
        _cancelGeneration = true
        runBlocking(llamaDispatcher) {
            when(_state.value) {
                is InferenceEngine.State.Uninitialized -> {}
                is InferenceEngine.State.Initialized -> shutdown()
                else -> { unload(); shutdown() }
            }
        }
        llamaScope.cancel()
    }
}
