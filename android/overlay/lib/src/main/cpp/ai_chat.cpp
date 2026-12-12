#include <android/log.h>
#include <jni.h>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <sampling.h>

#include "logging.h"
#include "chat.h"
#include "common.h"
#include "llama.h"

template<class T>
static std::string join(const std::vector<T> &values, const std::string &delim) {
    std::ostringstream str;
    for (size_t i = 0; i < values.size(); i++) {
        str << values[i];
        if (i < values.size() - 1) { str << delim; }
    }
    return str.str();
}

/**
 * LLama resources: context, model, batch and sampler
 */
constexpr int   N_THREADS_MIN           = 2;
constexpr int   N_THREADS_MAX           = 4;
constexpr int   N_THREADS_HEADROOM      = 2;

constexpr int   DEFAULT_CONTEXT_SIZE    = 2048;
constexpr int   OVERFLOW_HEADROOM       = 4;
constexpr int   BATCH_SIZE              = 512;
constexpr float DEFAULT_SAMPLER_TEMP    = 0.3f;

static llama_model                      * g_model;
static llama_context                    * g_context;
static int                                 g_context_tokens;
static common_batch                       g_batch;
static common_chat_templates_ptr          g_chat_templates;
static common_sampler                   * g_sampler;

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_init(JNIEnv *env, jobject /*unused*/, jstring nativeLibDir) {
    // Set llama log handler to Android
    llama_log_set(aichat_android_log_callback, nullptr);

    // Loading all CPU backend variants
    const auto *path_to_backend = env->GetStringUTFChars(nativeLibDir, 0);
    LOGi("Loading backends from %s", path_to_backend);
    ggml_backend_load_all_from_path(path_to_backend);
    env->ReleaseStringUTFChars(nativeLibDir, path_to_backend);

    // Initialize backends
    llama_backend_init();
    LOGi("Backend initiated; Log handler set.");
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_load(JNIEnv *env, jobject, jstring jmodel_path) {
    llama_model_params model_params = llama_model_default_params();

    const auto *model_path = env->GetStringUTFChars(jmodel_path, 0);
    LOGd("%s: Loading model from: \n%s\n", __func__, model_path);

    auto *model = llama_model_load_from_file(model_path, model_params);
    env->ReleaseStringUTFChars(jmodel_path, model_path);
    if (!model) {
        return 1;
    }
    g_model = model;
    return 0;
}

static llama_context *init_context(llama_model *model, const int n_ctx = DEFAULT_CONTEXT_SIZE,
                                   const int configured_threads = 0) {
    if (!model) {
        LOGe("%s: model cannot be null", __func__);
        return nullptr;
    }

    // Multi-threading setup
    const int n_threads = configured_threads > 0 ? configured_threads : std::max(N_THREADS_MIN, std::min(N_THREADS_MAX,
                                                     (int) sysconf(_SC_NPROCESSORS_ONLN) -
                                                     N_THREADS_HEADROOM));
    LOGi("%s: Using %d threads", __func__, n_threads);

    // Context parameters setup
    llama_context_params ctx_params = llama_context_default_params();
    const int trained_context_size = llama_model_n_ctx_train(model);
    if (n_ctx > trained_context_size) {
        LOGw("%s: Model was trained with only %d context size! Enforcing %d context size...",
             __func__, trained_context_size, n_ctx);
    }
    ctx_params.n_ctx = n_ctx;
    ctx_params.n_batch = BATCH_SIZE;
    ctx_params.n_ubatch = BATCH_SIZE;
    ctx_params.n_threads = n_threads;
    ctx_params.n_threads_batch = n_threads;
    auto *context = llama_init_from_model(model, ctx_params);
    if (context == nullptr) {
        LOGe("%s: llama_init_from_model() returned null)", __func__);
    }
    return context;
}

static common_sampler *new_sampler(float temp) {
    common_params_sampling sparams;
    sparams.temp = temp;
    return common_sampler_init(g_model, sparams);
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_prepare(JNIEnv *, jobject, jint context_tokens, jint threads) {
    if (!g_model || context_tokens < 512 || context_tokens > 8192 || threads < 1 || threads > 8) return 1;
    const auto trained = llama_model_n_ctx_train(g_model);
    if (trained > 0 && context_tokens > trained) return 2;
    try {
        g_context = init_context(g_model, context_tokens, threads);
        if (!g_context || int(llama_n_ctx(g_context)) < context_tokens ||
            llama_n_threads(g_context) != threads || llama_n_threads_batch(g_context) != threads) return 1;
        g_context_tokens = context_tokens;
        g_batch = common_batch(g_context);
        g_chat_templates = common_chat_templates_init(g_model, "");
        g_sampler = new_sampler(DEFAULT_SAMPLER_TEMP);
        return !g_chat_templates || !g_sampler ? 1 : 0;
    } catch (const std::exception & error) {
        LOGe("%s: %s", __func__, error.what());
        return 1;
    }
}

static void throw_io(JNIEnv *env, const char *message) {
    if (!env->ExceptionCheck()) {
        auto cls = env->FindClass("java/io/IOException");
        if (cls) env->ThrowNew(cls, message);
    }
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_setThreadCount(JNIEnv *env, jobject, jint threads) {
    if (!g_context || threads < 1 || threads > 8) {
        throw_io(env, "Invalid thread count or model is not loaded");
        return;
    }
    llama_set_n_threads(g_context, threads, threads);
    if (llama_n_threads(g_context) != threads || llama_n_threads_batch(g_context) != threads) {
        throw_io(env, "Runtime did not apply the thread configuration");
    }
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_applyTemperature(JNIEnv *env, jobject, jfloat temp) {
    if (!g_model || !std::isfinite(temp) || temp < 0 || temp > 2) {
        throw_io(env, "Invalid temperature or model is not loaded");
        return;
    }
    try {
        auto *replacement = new_sampler(temp);
        if (!replacement) {
            throw_io(env, "Could not initialize the sampler");
            return;
        }
        if (g_sampler) common_sampler_free(g_sampler);
        g_sampler = replacement;
    } catch (const std::exception &) {
        throw_io(env, "Could not initialize the sampler");
    }
}

static std::string get_backend() {
    std::vector<std::string> backends;
    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        auto *reg = ggml_backend_reg_get(i);
        std::string name = ggml_backend_reg_name(reg);
        if (name != "CPU") {
            backends.push_back(ggml_backend_reg_name(reg));
        }
    }
    return backends.empty() ? "CPU" : join(backends, ",");
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_systemInfo(JNIEnv *env, jobject /*unused*/) {
    return env->NewStringUTF(llama_print_system_info());
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_benchModel(JNIEnv *env, jobject /*unused*/, jint pp, jint tg,
                                                      jint pl, jint nr) {
    auto *context = init_context(g_model, pp);
    if (!context) {
        const auto *const err_msg = "Fail to init_context! Bench aborted.";
        LOGe(err_msg);
        return env->NewStringUTF(err_msg);
    }

    auto pp_avg = 0.0;
    auto tg_avg = 0.0;
    auto pp_std = 0.0;
    auto tg_std = 0.0;

    const uint32_t n_ctx = llama_n_ctx(context);
    LOGi("n_ctx = %d", n_ctx);

    int i, j;
    int nri;
    for (nri = 0; nri < nr; nri++) {
        LOGi("Benchmark prompt processing (pp = %d)", pp);

        common_batch batch(context);

        const int n_tokens = pp;
        for (i = 0; i < n_tokens; i++) {
            batch.add(0, i, 0, false);
        }

        batch.set_output(batch.size() - 1, true);
        llama_memory_clear(llama_get_memory(context), false);

        const auto t_pp_start = ggml_time_us();
        if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOGe("llama_decode() failed during prompt processing");
        }
        const auto t_pp_end = ggml_time_us();

        // bench text generation

        LOGi("Benchmark text generation (tg = %d)", tg);

        llama_memory_clear(llama_get_memory(context), false);
        const auto t_tg_start = ggml_time_us();
        for (i = 0; i < tg; i++) {
            batch.clear();
            for (j = 0; j < pl; j++) {
                batch.add(0, i, j, true);
            }

            if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOGe("llama_decode() failed during text generation");
            }
        }
        const auto t_tg_end = ggml_time_us();

        llama_memory_clear(llama_get_memory(context), false);

        const auto t_pp = double(t_pp_end - t_pp_start) / 1000000.0;
        const auto t_tg = double(t_tg_end - t_tg_start) / 1000000.0;

        const auto speed_pp = double(pp) / t_pp;
        const auto speed_tg = double(pl * tg) / t_tg;

        pp_avg += speed_pp;
        tg_avg += speed_tg;

        pp_std += speed_pp * speed_pp;
        tg_std += speed_tg * speed_tg;

        LOGi("pp %f t/s, tg %f t/s", speed_pp, speed_tg);
    }

    llama_free(context);

    pp_avg /= double(nr);
    tg_avg /= double(nr);

    if (nr > 1) {
        pp_std = sqrt(pp_std / double(nr - 1) - pp_avg * pp_avg * double(nr) / double(nr - 1));
        tg_std = sqrt(tg_std / double(nr - 1) - tg_avg * tg_avg * double(nr) / double(nr - 1));
    } else {
        pp_std = 0;
        tg_std = 0;
    }

    char model_desc[128];
    llama_model_desc(g_model, model_desc, sizeof(model_desc));

    const auto model_size = double(llama_model_size(g_model)) / 1024.0 / 1024.0 / 1024.0;
    const auto model_n_params = double(llama_model_n_params(g_model)) / 1e9;

    const auto backend = get_backend();
    std::stringstream result;
    result << std::setprecision(3);
    result << "| model | size | params | backend | test | t/s |\n";
    result << "| --- | --- | --- | --- | --- | --- |\n";
    result << "| " << model_desc << " | " << model_size << "GiB | " << model_n_params << "B | "
           << backend << " | pp " << pp << " | " << pp_avg << " ± " << pp_std << " |\n";
    result << "| " << model_desc << " | " << model_size << "GiB | " << model_n_params << "B | "
           << backend << " | tg " << tg << " | " << tg_avg << " ± " << tg_std << " |\n";
    return env->NewStringUTF(result.str().c_str());
}


/**
 * Completion loop's long-term states:
 * - chat management
 * - position tracking
 */
constexpr const char *ROLE_SYSTEM       = "system";
constexpr const char *ROLE_USER         = "user";
constexpr const char *ROLE_ASSISTANT    = "assistant";

static std::vector<common_chat_msg> chat_msgs;
static llama_pos current_position;

static void reset_long_term_states(const bool clear_kv_cache = true) {
    chat_msgs.clear();
    current_position = 0;

    if (clear_kv_cache && g_context)
        llama_memory_clear(llama_get_memory(g_context), true);
}

/**
 * Completion loop's short-term states:
 * - stop generation position
 * - token chars caching
 * - current assistant message being generated
 */
static llama_pos stop_generation_position;
static std::string cached_token_chars;
static std::ostringstream assistant_ss;

static void reset_short_term_states() {
    stop_generation_position = 0;
    cached_token_chars.clear();
    assistant_ss.str("");
}

static std::string read_bytes(JNIEnv *env, jbyteArray bytes) {
    if (!bytes) return {};
    std::string result(env->GetArrayLength(bytes), '\0');
    if (!result.empty())
        env->GetByteArrayRegion(bytes, 0, result.size(), reinterpret_cast<jbyte *>(result.data()));
    return result;
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_resetConversation(JNIEnv *env, jobject self, jfloat temp) {
    Java_com_arm_aichat_internal_InferenceEngineImpl_applyTemperature(env, self, temp);
    if (env->ExceptionCheck()) return;
    reset_long_term_states();
    reset_short_term_states();
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_replaceHistory(JNIEnv *env, jobject,
                                                                jobjectArray roles, jobjectArray content) {
    if (!g_context || !roles || !content || env->GetArrayLength(roles) != env->GetArrayLength(content)) {
        throw_io(env, "Invalid chat history");
        return;
    }
    try {
        std::vector<common_chat_msg> updated;
        for (jsize i = 0, n = env->GetArrayLength(roles); i < n; ++i) {
            auto role = static_cast<jstring>(env->GetObjectArrayElement(roles, i));
            const char *role_text = role ? env->GetStringUTFChars(role, nullptr) : nullptr;
            if (!role_text) {
                throw_io(env, "Invalid chat role");
                return;
            }
            common_chat_msg msg;
            msg.role = role_text;
            env->ReleaseStringUTFChars(role, role_text);
            env->DeleteLocalRef(role);
            auto bytes = static_cast<jbyteArray>(env->GetObjectArrayElement(content, i));
            msg.content = read_bytes(env, bytes);
            env->DeleteLocalRef(bytes);
            if (env->ExceptionCheck()) return;
            updated.push_back(std::move(msg));
        }
        chat_msgs = std::move(updated);
    } catch (const std::exception &) {
        throw_io(env, "Could not copy chat history");
    }
}

static jstring to_java_string(JNIEnv *env, const std::string &utf8) {
    auto bytes = env->NewByteArray(utf8.size());
    if (!bytes) return nullptr;
    env->SetByteArrayRegion(bytes, 0, utf8.size(), reinterpret_cast<const jbyte *>(utf8.data()));
    if (env->ExceptionCheck()) return nullptr;
    auto str = env->FindClass("java/lang/String");
    if (!str) return nullptr;
    auto ctor = env->GetMethodID(str, "<init>", "([BLjava/lang/String;)V");
    if (!ctor) return nullptr;
    auto encoding = env->NewStringUTF("UTF-8");
    if (!encoding) return nullptr;
    return static_cast<jstring>(env->NewObject(str, ctor, bytes, encoding));
}

static int decode_tokens_in_batches(
        llama_context *context,
        common_batch &batch,
        const llama_tokens &tokens,
        const llama_pos start_pos,
        const bool compute_last_logit = false) {
    // Process tokens in batches using the global batch
    LOGd("%s: Decode %d tokens starting at position %d", __func__, (int) tokens.size(), start_pos);
    for (int i = 0; i < (int) tokens.size(); i += BATCH_SIZE) {
        const int cur_batch_size = std::min((int) tokens.size() - i, BATCH_SIZE);
        batch.clear();
        LOGv("%s: Preparing a batch size of %d starting at: %d", __func__, cur_batch_size, i);

        if (start_pos + i + cur_batch_size > g_context_tokens - OVERFLOW_HEADROOM) {
            LOGe("%s: Batch does not fit in context", __func__);
            return 1;
        }

        // Add tokens to the batch with proper positions
        for (int j = 0; j < cur_batch_size; j++) {
            const llama_token token_id = tokens[i + j];
            const llama_pos position = start_pos + i + j;
            const bool want_logit = compute_last_logit && (i + j == tokens.size() - 1);
            batch.add(token_id, position, 0, want_logit);
        }

        // Decode this batch
        const int decode_result = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (decode_result) {
            LOGe("%s: llama_decode failed w/ %d", __func__, decode_result);
            return 1;
        }
    }
    return 0;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_processUserPrompt(
        JNIEnv *env, jobject, jbyteArray juser_prompt, jint n_predict
) {
    if (!g_context || !g_chat_templates || !g_sampler) return 1;
    // LFM3 is recurrent. Rebuild short histories with its actual Jinja template
    // rather than shifting the token cache, which cannot remove recurrent state.
    try {
        common_chat_msg message;
        message.role = ROLE_USER;
        message.content = read_bytes(env, juser_prompt);
        if (env->ExceptionCheck()) return 1;
        common_chat_templates_inputs input;
        input.messages = chat_msgs;
        input.messages.push_back(std::move(message));
        input.enable_thinking = false;
        input.use_jinja = true;
        const int max_output = std::min(2048, g_context_tokens / 2);
        const int output_budget = std::clamp((int) n_predict, 1, max_output);
        const int input_budget = g_context_tokens - OVERFLOW_HEADROOM - output_budget;
        std::vector<llama_token> tokens;
        for (;;) {
            const auto formatted = common_chat_templates_apply(g_chat_templates.get(), input);
            tokens.clear();
            for (size_t i = 0; i < formatted.prompt.parts.size(); ++i) {
                const auto & part = formatted.prompt.parts[i];
                auto part_tokens = common_tokenize(g_context, part.text, i == 0, !part.is_input());
                tokens.insert(tokens.end(), part_tokens.begin(), part_tokens.end());
            }
            if ((int) tokens.size() <= input_budget) break;
            const size_t first_turn = input.messages.front().role == ROLE_SYSTEM ? 1 : 0;
            if (input.messages.size() < first_turn + 3) return 1;
            const auto first = input.messages.begin() + first_turn;
            input.messages.erase(first, first + 2);
        }
        if (tokens.empty()) return 1;
        llama_memory_clear(llama_get_memory(g_context), true);
        common_sampler_reset(g_sampler);
        reset_short_term_states();
        current_position = 0;
        if (decode_tokens_in_batches(g_context, g_batch, tokens, 0, true)) return 2;
        chat_msgs = std::move(input.messages);
        current_position = (int) tokens.size();
        stop_generation_position = current_position + output_budget;
        return 0;
    } catch (const std::exception &) {
        LOGe("%s: unable to apply the model's chat template", __func__);
        return 1;
    }
}

static bool is_valid_utf8(const char *string) {
    if (!string) { return true; }

    const auto *bytes = (const unsigned char *) string;
    int num;

    while (*bytes != 0x00) {
        if ((*bytes & 0x80) == 0x00) {
            // U+0000 to U+007F
            num = 1;
        } else if ((*bytes & 0xE0) == 0xC0) {
            // U+0080 to U+07FF
            num = 2;
        } else if ((*bytes & 0xF0) == 0xE0) {
            // U+0800 to U+FFFF
            num = 3;
        } else if ((*bytes & 0xF8) == 0xF0) {
            // U+10000 to U+10FFFF
            num = 4;
        } else {
            return false;
        }

        bytes += 1;
        for (int i = 1; i < num; ++i) {
            if ((*bytes & 0xC0) != 0x80) {
                return false;
            }
            bytes += 1;
        }
    }
    return true;
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_generateNextToken(
        JNIEnv *env,
        jobject /*unused*/
) {
    // Stop if reaching the marked position
    if (current_position >= stop_generation_position) {
        common_chat_msg answer;
        answer.role = ROLE_ASSISTANT;
        answer.content = assistant_ss.str();
        chat_msgs.push_back(std::move(answer));
        LOGw("%s: STOP: hitting stop position: %d", __func__, stop_generation_position);
        return nullptr;
    }

    if (!g_context || !g_sampler || current_position >= g_context_tokens - OVERFLOW_HEADROOM) {
        throw_io(env, "Maximum context reached during generation");
        return nullptr;
    }

    // Sample next token
    const auto new_token_id = common_sampler_sample(g_sampler, g_context, -1);
    common_sampler_accept(g_sampler, new_token_id, true);

    // Populate the batch with new token, then decode
    g_batch.clear();
    g_batch.add(new_token_id, current_position, 0, true);
    if (llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, g_batch.get()) != 0) {
        LOGe("%s: llama_decode() failed for generated token", __func__);
        throw_io(env, "The model could not decode the next token");
        return nullptr;
    }

    // Update position
    current_position++;

    // Stop if next token is EOG
    if (llama_vocab_is_eog(llama_model_get_vocab(g_model), new_token_id)) {
        LOGd("id: %d,\tIS EOG!\nSTOP.", new_token_id);
        common_chat_msg answer;
        answer.role = ROLE_ASSISTANT;
        answer.content = assistant_ss.str();
        chat_msgs.push_back(std::move(answer));
        return nullptr;
    }

    // If not EOG, convert to text
    auto new_token_chars = common_token_to_piece(g_context, new_token_id);
    cached_token_chars += new_token_chars;

    // Create and return a valid UTF-8 Java string
    jstring result = nullptr;
    if (is_valid_utf8(cached_token_chars.c_str())) {
        result = to_java_string(env, cached_token_chars);

        assistant_ss << cached_token_chars;
        cached_token_chars.clear();
    } else {
        LOGv("id: %d,\tappend to cache", new_token_id);
        result = env->NewStringUTF("");
    }
    return result;
}


extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_unload(JNIEnv * /*unused*/, jobject /*unused*/) {
    // Reset long-term & short-term states
    reset_long_term_states();
    reset_short_term_states();

    // Free up resources
    if (g_sampler) common_sampler_free(g_sampler);
    g_sampler = nullptr;
    g_chat_templates.reset();
    g_batch = common_batch();
    if (g_context) llama_free(g_context);
    g_context = nullptr;
    g_context_tokens = 0;
    if (g_model) llama_model_free(g_model);
    g_model = nullptr;
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_shutdown(JNIEnv *, jobject /*unused*/) {
    llama_backend_free();
}
