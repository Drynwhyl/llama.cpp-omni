#include "voxcpm2_runtime.h"

#include "ggml-alloc.h"
#include "gguf.h"
#include "log.h"

#define GGML_KQ_MASK_PAD 256

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

// ---- profiling instrumentation (local experiment) ----
namespace voxcpm2_profile {
static std::chrono::steady_clock::time_point t_last;
static double accum_dit = 0, accum_llm = 0, accum_fsq = 0, accum_res = 0;
static double accum_backhalf = 0;
static int    n_steps  = 0;
static double accum_prefill = 0, accum_refenc = 0, accum_vae = 0;
static inline double since_last() {
    auto now = std::chrono::steady_clock::now();
    double d = std::chrono::duration<double>(now - t_last).count();
    t_last = now;
    return d;
}
static inline void tick() { t_last = std::chrono::steady_clock::now(); }
static void dump() {
    if (n_steps == 0) return;
    fprintf(stderr, "PROFILE: steps=%d | dit=%.2fs (%.1f%%) llm=%.2fs (%.1f%%) fsq=%.2fs (%.1f%%) reslm=%.2fs (%.1f%%) | back_half=%.2fs | refenc=%.2fs prefill=%.2fs vae=%.2fs\n",
            n_steps, accum_dit, 100.0*accum_dit/(accum_dit+accum_llm+accum_fsq+accum_res),
            accum_llm, 100.0*accum_llm/(accum_dit+accum_llm+accum_fsq+accum_res),
            accum_fsq, 100.0*accum_fsq/(accum_dit+accum_llm+accum_fsq+accum_res),
            accum_res, 100.0*accum_res/(accum_dit+accum_llm+accum_fsq+accum_res),
            accum_backhalf,
            accum_refenc, accum_prefill, accum_vae);
}
}

namespace {

constexpr int   kAudioStartToken       = 101;
constexpr int   kRefAudioStartToken    = 103;
constexpr int   kRefAudioEndToken      = 104;
constexpr float kDefaultEmbeddingScale = 12.0f;

// Graph context sizes (mem_size in no_alloc mode: tensor metadata only, not activation data).
// Actual data buffers are allocated separately via ggml_backend_alloc_ctx_tensors / ggml_gallocr.
// Values are over-provisioned with safe margins; mem_size does not consume physical memory.
constexpr size_t kSmallGraphMem  = 32ull * 1024ull * 1024ull;   // simple projections (matmul + bias): ~50 nodes
constexpr size_t kMediumGraphMem = 128ull * 1024ull * 1024ull;  // ResidualLM forward / FSQ:      ~1-3K nodes
constexpr size_t kLargeGraphMem  = 512ull * 1024ull * 1024ull;  // CFM 10-step / AudioVAE decode: ~4.5K nodes

// Graph node count limits (ggml_new_graph_custom capacity). Upper bounds only; not pre-allocated.
constexpr size_t kSmallGraphNodes  = 8192;    // simple projections
constexpr size_t kMediumGraphNodes = 65536;   // 8-layer transformer / FSQ
constexpr size_t kLargeGraphNodes  = 262144;  // 10-step CFM (4462 nodes observed) + AudioVAE

// Upper bound on CFM timesteps for the precomputed time-embedding table.
constexpr int kMaxTimeTableSteps = 512;

struct GgmlContextGuard {
    ggml_context * ctx = nullptr;

    explicit GgmlContextGuard(size_t mem_size, bool no_alloc = true) {
        ggml_init_params params{};
        params.mem_size   = mem_size;
        params.mem_buffer = nullptr;
        params.no_alloc   = no_alloc;
        ctx               = ggml_init(params);
    }

    ~GgmlContextGuard() {
        if (ctx) {
            ggml_free(ctx);
        }
    }

    ggml_context * get() const { return ctx; }
};

struct BackendBufferGuard {
    ggml_backend_buffer_t buffer = nullptr;

    explicit BackendBufferGuard(ggml_backend_buffer_t buf) : buffer(buf) {}

    ~BackendBufferGuard() {
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
    }
};

static std::vector<float> tensor_to_vector(ggml_tensor * tensor) {
    std::vector<float> out(static_cast<size_t>(ggml_nelements(tensor)));
    ggml_backend_tensor_get(tensor, out.data(), 0, out.size() * sizeof(float));
    return out;
}

static std::vector<float> make_causal_mask(int n_tokens) {
    const int   padded  = GGML_PAD(n_tokens, GGML_KQ_MASK_PAD);
    const float neg_inf = -std::numeric_limits<float>::infinity();

    std::vector<float> mask(static_cast<size_t>(n_tokens) * static_cast<size_t>(padded), neg_inf);
    for (int q = 0; q < n_tokens; ++q) {
        for (int k = 0; k <= q; ++k) {
            mask[static_cast<size_t>(k) + static_cast<size_t>(q) * static_cast<size_t>(n_tokens)] = 0.0f;
        }
    }
    return mask;
}

static void copy_token(const std::vector<float> & src, int hidden, int token_idx, std::vector<float> & dst) {
    dst.resize(static_cast<size_t>(hidden));
    std::copy_n(src.data() + static_cast<size_t>(token_idx) * static_cast<size_t>(hidden), static_cast<size_t>(hidden),
                dst.data());
}

static bool read_embedding_scale(const std::string & path, float & scale) {
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;

    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx) {
        return false;
    }

    const char * keys[] = {
        "minicpm4.embedding_scale",
        "minicpm.embedding_scale",
        "llama.embedding_scale",
    };
    bool ok = false;
    for (const char * key : keys) {
        const int64_t id = gguf_find_key(ctx, key);
        if (id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT32) {
            scale = gguf_get_val_f32(ctx, id);
            ok    = true;
            break;
        }
    }

    gguf_free(ctx);
    if (meta) {
        ggml_free(meta);
    }
    return ok;
}

static bool read_gguf_string(const std::string & path, const char * key, std::string & value) {
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;

    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx) {
        return false;
    }

    bool          ok = false;
    const int64_t id = gguf_find_key(ctx, key);
    if (id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_STRING) {
        value = gguf_get_val_str(ctx, id);
        ok    = true;
    }

    gguf_free(ctx);
    if (meta) {
        ggml_free(meta);
    }
    return ok;
}

static std::vector<float> resample_mono_linear(const std::vector<float> & input, int source_rate, int target_rate) {
    if (input.empty() || source_rate <= 0 || target_rate <= 0 || source_rate == target_rate) {
        return input;
    }
    if (input.size() == 1) {
        return input;
    }

    const double ratio = static_cast<double>(target_rate) / static_cast<double>(source_rate);
    const size_t n_out = std::max<size_t>(1, static_cast<size_t>(std::ceil(static_cast<double>(input.size()) * ratio)));
    std::vector<float> output(n_out, 0.0f);
    const double       src_step = static_cast<double>(source_rate) / static_cast<double>(target_rate);
    for (size_t i = 0; i < n_out; ++i) {
        const double src_pos = static_cast<double>(i) * src_step;
        const size_t i0      = std::min(static_cast<size_t>(src_pos), input.size() - 1);
        const size_t i1      = std::min(i0 + 1, input.size() - 1);
        const float  frac    = static_cast<float>(src_pos - static_cast<double>(i0));
        output[i]            = input[i0] + (input[i1] - input[i0]) * frac;
    }
    return output;
}

static std::string remove_spm_space_marker(std::string text) {
    static const std::string marker = "\xE2\x96\x81";
    size_t                   pos    = 0;
    while ((pos = text.find(marker, pos)) != std::string::npos) {
        text.erase(pos, marker.size());
    }
    return text;
}

static bool utf8_to_codepoints(const std::string & text, std::vector<char32_t> & out) {
    out.clear();
    for (size_t i = 0; i < text.size();) {
        const unsigned char c  = static_cast<unsigned char>(text[i]);
        char32_t            cp = 0;
        size_t              n  = 0;
        if (c < 0x80) {
            cp = c;
            n  = 1;
        } else if ((c & 0xE0) == 0xC0) {
            cp = c & 0x1F;
            n  = 2;
        } else if ((c & 0xF0) == 0xE0) {
            cp = c & 0x0F;
            n  = 3;
        } else if ((c & 0xF8) == 0xF0) {
            cp = c & 0x07;
            n  = 4;
        } else {
            return false;
        }
        if (i + n > text.size()) {
            return false;
        }
        for (size_t j = 1; j < n; ++j) {
            const unsigned char cc = static_cast<unsigned char>(text[i + j]);
            if ((cc & 0xC0) != 0x80) {
                return false;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        out.push_back(cp);
        i += n;
    }
    return true;
}

static std::string utf8_from_codepoint(char32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

static bool is_cjk_codepoint(char32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF);
}

}  // namespace

bool VoxCPM2TokenEmbeddingTable::load(const std::string & gguf_path) {
    free();

    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;

    gguf_context * ctx_gguf = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf || !meta) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: failed to open GGUF: %s\n", gguf_path.c_str());
        if (ctx_gguf) {
            gguf_free(ctx_gguf);
        }
        if (meta) {
            ggml_free(meta);
        }
        return false;
    }

    const int64_t tensor_id = gguf_find_tensor(ctx_gguf, "token_embd.weight");
    if (tensor_id < 0) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: token_embd.weight not found in %s\n", gguf_path.c_str());
        gguf_free(ctx_gguf);
        ggml_free(meta);
        return false;
    }

    ggml_tensor * tensor = ggml_get_tensor(meta, "token_embd.weight");
    if (!tensor || ggml_n_dims(tensor) < 2) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: invalid token_embd.weight metadata\n");
        gguf_free(ctx_gguf);
        ggml_free(meta);
        return false;
    }

    path        = gguf_path;
    type        = tensor->type;
    n_embd      = static_cast<int>(tensor->ne[0]);
    n_vocab     = static_cast<int>(tensor->ne[1]);
    row_bytes   = ggml_row_size(type, n_embd);
    data_offset = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, tensor_id);

    const ggml_type_traits * traits = ggml_get_type_traits(type);
    if (type != GGML_TYPE_F32 && (!traits || !traits->to_float)) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: unsupported token embedding type %s\n", ggml_type_name(type));
        free();
        gguf_free(ctx_gguf);
        ggml_free(meta);
        return false;
    }

    LOG_INF("VoxCPM2TokenEmbeddingTable: loaded metadata vocab=%d embd=%d type=%s\n", n_vocab, n_embd,
            ggml_type_name(type));

    gguf_free(ctx_gguf);
    ggml_free(meta);
    return true;
}

bool VoxCPM2TokenEmbeddingTable::embedding_for_token(int32_t token_id, std::vector<float> & dst) const {
    if (path.empty() || n_embd <= 0 || n_vocab <= 0 || row_bytes == 0) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: table is not loaded\n");
        return false;
    }
    if (token_id < 0 || token_id >= n_vocab) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: token id %d out of range [0, %d)\n", token_id, n_vocab);
        return false;
    }

    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: failed to open %s\n", path.c_str());
        return false;
    }

    const size_t offset = data_offset + static_cast<size_t>(token_id) * row_bytes;
    fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!fin) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: seek failed for token %d\n", token_id);
        return false;
    }

    std::vector<uint8_t> row(row_bytes);
    fin.read(reinterpret_cast<char *>(row.data()), static_cast<std::streamsize>(row.size()));
    if (!fin) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: read failed for token %d\n", token_id);
        return false;
    }

    dst.resize(static_cast<size_t>(n_embd));
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst.data(), row.data(), dst.size() * sizeof(float));
        return true;
    }

    const ggml_type_traits * traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: unsupported token embedding type %s\n", ggml_type_name(type));
        return false;
    }
    traits->to_float(row.data(), dst.data(), n_embd);
    return true;
}

void VoxCPM2TokenEmbeddingTable::free() {
    path.clear();
    data_offset = 0;
    row_bytes   = 0;
    n_embd      = 0;
    n_vocab     = 0;
    type        = GGML_TYPE_COUNT;
}

VoxCPM2ResidualLM::~VoxCPM2ResidualLM() {
    free();
}

bool VoxCPM2ResidualLM::init_from_gguf(const std::string & path, ggml_backend_t backend_in) {
    free();
    if (!backend_in) {
        LOG_ERR("VoxCPM2ResidualLM: backend is null\n");
        return false;
    }
    backend = backend_in;

    store = std::make_unique<VoxCPM2GGUFWeightStore>();
    if (!store->load(path, backend, { "residual_lm." })) {
        free();
        return false;
    }

    store->get_u32("voxcpm.residual_lm.n_layer", config.n_layer);
    store->get_u32("voxcpm.residual_lm.n_embd", config.hidden_size);
    config.n_heads        = 16;
    config.n_kv_heads     = 2;
    config.head_dim       = config.hidden_size / config.n_heads;
    config.max_length     = 32768;
    config.use_flash_attn = false;

    // Read no_rope from GGUF metadata; default to false for v0.5/v1.5 models
    bool no_rope = false;
    store->get_bool("voxcpm.residual_lm.no_rope", no_rope);
    config.no_rope = no_rope;

    if (!voxcpm2_bind_transformer_weights(store->tensors, "residual_lm", config, weights)) {
        free();
        return false;
    }

    if (!kv_cache.init(config.n_layer, config.n_kv_heads, config.max_length, config.head_dim, backend)) {
        LOG_ERR("VoxCPM2ResidualLM: failed to initialize KV cache\n");
        free();
        return false;
    }

    LOG_INF("VoxCPM2ResidualLM: loaded layers=%d hidden=%d heads=%d kv_heads=%d kv_cache=%d\n", config.n_layer,
            config.hidden_size, config.n_heads, config.n_kv_heads, config.max_length);
    return true;
}

std::vector<float> VoxCPM2ResidualLM::prefill_kv(const std::vector<float> & input, int seq_len) {
    if (!backend || seq_len <= 0 || config.hidden_size <= 0 ||
        input.size() != static_cast<size_t>(config.hidden_size) * static_cast<size_t>(seq_len)) {
        LOG_ERR("VoxCPM2ResidualLM::prefill_kv: invalid input\n");
        return {};
    }

    kv_cache.clear();

    GgmlContextGuard ctx_guard(kMediumGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        return {};
    }

    ggml_tensor * input_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, config.hidden_size, seq_len);
    ggml_set_input(input_t);

    // Build the prefill causal mask explicitly and pass it in. (Previously the
    // mask was created as a leaf input *inside* attention_forward_kv and the
    // runtime tried to locate it by scanning graph op-nodes — but leaf inputs
    // are not op-nodes, so the scan matched 0 tensors and the softmax ran with
    // an uninitialized mask, corrupting the prefill output and the cached K/V.)
    ggml_tensor * mask_t = nullptr;
    if (seq_len > 1) {
        mask_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, seq_len, GGML_PAD(seq_len, GGML_KQ_MASK_PAD));
        ggml_set_input(mask_t);
    }

    std::vector<ggml_tensor *> cache_writes;
    ggml_tensor * output =
        voxcpm2_transformer_forward_prefill(ctx, config, weights, input_t, seq_len, kv_cache, mask_t, &cache_writes);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kMediumGraphNodes, false);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
    // Add KV cache writes as independent graph roots so they execute without
    // feeding into (and thus perturbing) the attention output value.
    for (ggml_tensor * w : cache_writes) {
        ggml_build_forward_expand(graph, w);
    }

    BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer.buffer) {
        return {};
    }

    ggml_backend_tensor_set(input_t, input.data(), 0, input.size() * sizeof(float));
    if (mask_t) {
        const std::vector<float> mask = make_causal_mask(seq_len);
        ggml_backend_tensor_set(mask_t, mask.data(), 0, mask.size() * sizeof(float));
    }

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return {};
    }

    std::vector<float> all = tensor_to_vector(output);
    std::vector<float> last;
    copy_token(all, config.hidden_size, seq_len - 1, last);
    return last;
}

void VoxCPM2ResidualLM::clear_kv() {
    kv_cache.clear();
}

void VoxCPM2ResidualLM::free() {
    kv_cache.free();
    store.reset();
    weights = {};
    config  = {};
    backend = nullptr;
}

void VoxCPM2Runtime::CachedDecodeFrontHalfGraph::free_graph() {
    if (galloc) {
        ggml_gallocr_free(galloc);
        galloc = nullptr;
    }
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
    graph            = nullptr;
    noise_input      = nullptr;
    lm_input         = nullptr;
    res_input        = nullptr;
    cond_input       = nullptr;
    patch_output     = nullptr;
    embed_output     = nullptr;
    stop_output      = nullptr;
    cached_timesteps = 0;
    cached_cfg       = 0.0f;
}

void VoxCPM2Runtime::DeviceState::free() {
    if (buf) {
        ggml_backend_buffer_free(buf);
        buf = nullptr;
    }
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
    lm_hidden       = nullptr;
    residual_hidden = nullptr;
    prefix_cond     = nullptr;
    base_hidden     = nullptr;
    embed_staging   = nullptr;
    pool            = nullptr;
    time_table      = nullptr;
    pool_capacity   = 0;
    pool_count      = 0;
    time_table_steps = 0;
}

VoxCPM2Runtime::VoxCPM2Runtime() : rng(0) {}

VoxCPM2Runtime::~VoxCPM2Runtime() {
    free();
}

bool VoxCPM2Runtime::fail(const std::string & message) {
    last_error_msg = message;
    LOG_ERR("VoxCPM2Runtime: %s\n", message.c_str());
    return false;
}

void VoxCPM2Runtime::clear_error() {
    last_error_msg.clear();
}

bool VoxCPM2Runtime::init(const std::string & base_lm_path,
                          const std::string & acoustic_path,
                          int                 n_gpu_layers,
                          bool                use_gpu_backend) {
    free();
    clear_error();

    ggml_backend_load_all();

    if (use_gpu_backend) {
        backend = ggml_backend_init_best();
        if (!backend) {
            LOG_WRN("VoxCPM2Runtime: no GPU backend found, falling back to CPU\n");
        }
    }
    if (!backend) {
        backend = ggml_backend_init_by_name("cpu", nullptr);
    }
    if (!backend) {
        return fail("failed to initialize ggml backend");
    }

    LOG_INF("VoxCPM2Runtime: custom component backend=%s\n", ggml_backend_name(backend));

    if (!base_lm.init(base_lm_path, n_gpu_layers)) {
        return fail("failed to initialize BaseLM");
    }
    if (!token_embeddings.load(base_lm_path)) {
        return fail("failed to load BaseLM token embeddings");
    }
    if (token_embeddings.n_embd != base_lm.n_embd) {
        return fail("token embedding size does not match BaseLM hidden size");
    }
    if (!build_text_tokenizer_metadata(base_lm_path)) {
        return fail("failed to initialize text tokenizer metadata");
    }

    embedding_scale = kDefaultEmbeddingScale;
    if (!read_embedding_scale(base_lm_path, embedding_scale)) {
        LOG_WRN("VoxCPM2Runtime: embedding_scale metadata missing, using %.3f\n", embedding_scale);
    }

    if (!fsq.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize FSQ");
    }
    if (!residual_lm.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize ResidualLM");
    }
    if (!loc_enc.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize LocEnc");
    }
    if (!loc_dit.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize LocDiT");
    }
    if (!projections.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize projections");
    }
    if (!stop_predictor.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize stop predictor");
    }
    if (!audio_vae.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize AudioVAE");
    }

    cfm_solver.config.cfg_rate = loc_dit.config.cfg_rate;
    rng.seed(0);

    if (!init_device_state()) {
        return fail("failed to initialize device state");
    }

    is_initialized = true;
    reset_state();
    LOG_INF("VoxCPM2Runtime: initialized (embedding_scale=%.3f)\n", embedding_scale);
    return true;
}

bool VoxCPM2Runtime::build_text_tokenizer_metadata(const std::string & base_lm_path) {
    tokenizer_available = false;
    cjk_split_map.clear();
    cjk_prefix_single_split_map.clear();
    cjk_token_ids.clear();

    std::string tokenizer_model;
    if (!read_gguf_string(base_lm_path, "tokenizer.ggml.model", tokenizer_model) || tokenizer_model == "no_vocab" ||
        tokenizer_model == "none") {
        LOG_WRN("VoxCPM2Runtime: BaseLM GGUF has no text tokenizer; generate(text) is disabled\n");
        return true;
    }

    const llama_vocab * vocab = base_lm.vocab;
    if (!vocab) {
        return false;
    }

    const int                                n_tokens = llama_vocab_n_tokens(vocab);
    std::unordered_map<std::string, int32_t> piece_to_id;
    piece_to_id.reserve(static_cast<size_t>(n_tokens));
    for (int32_t id = 0; id < n_tokens; ++id) {
        const char * text = llama_vocab_get_text(vocab, id);
        if (text) {
            piece_to_id.emplace(text, id);
        }
    }

    const auto    marker_it    = piece_to_id.find("\xE2\x96\x81");
    const int32_t spm_space_id = marker_it == piece_to_id.end() ? -1 : marker_it->second;

    std::vector<char32_t> codepoints;
    for (int32_t id = 0; id < n_tokens; ++id) {
        const char * raw = llama_vocab_get_text(vocab, id);
        if (!raw) {
            continue;
        }

        const std::string raw_text = raw;
        const std::string clean    = remove_spm_space_marker(raw);
        if (!utf8_to_codepoints(clean, codepoints)) {
            continue;
        }
        if (codepoints.size() < 2) {
            if (codepoints.size() == 1 && is_cjk_codepoint(codepoints[0])) {
                cjk_token_ids.insert(id);
                if (spm_space_id >= 0 && raw_text.rfind("\xE2\x96\x81", 0) == 0) {
                    const std::string ch = utf8_from_codepoint(codepoints[0]);
                    const auto        it = piece_to_id.find(ch);
                    if (it != piece_to_id.end() && it->second != 0) {
                        cjk_prefix_single_split_map.emplace(id, std::vector<int32_t>{ spm_space_id, it->second });
                    }
                }
            }
            continue;
        }
        if (!std::all_of(codepoints.begin(), codepoints.end(), is_cjk_codepoint)) {
            continue;
        }
        cjk_token_ids.insert(id);

        std::vector<int32_t> split_ids;
        split_ids.reserve(codepoints.size());
        bool can_split = true;
        for (const char32_t cp : codepoints) {
            const std::string ch = utf8_from_codepoint(cp);
            const auto        it = piece_to_id.find(ch);
            if (it == piece_to_id.end() || it->second == 0) {
                can_split = false;
                break;
            }
            split_ids.push_back(it->second);
        }
        if (can_split) {
            cjk_token_ids.insert(split_ids.begin(), split_ids.end());
            cjk_split_map.emplace(id, std::move(split_ids));
        }
    }

    tokenizer_available = true;
    LOG_INF("VoxCPM2Runtime: text tokenizer enabled (%d tokens, %zu CJK split entries, %zu CJK prefix entries)\n",
            n_tokens, cjk_split_map.size(), cjk_prefix_single_split_map.size());
    return true;
}

void VoxCPM2Runtime::reset_state() {
    current_position  = 0;
    dev.pool_count    = 0;
    state_ready       = false;
    base_lm.clear_kv_cache();
    residual_lm.clear_kv();
}

bool VoxCPM2Runtime::prefill_tokens(const std::vector<int32_t> & token_ids) {
    VoxCPM2PrefillInputs inputs;
    inputs.token_ids = token_ids;
    inputs.text_mask.assign(token_ids.size(), 1);
    inputs.feat_mask.assign(token_ids.size(), 0);
    return prefill(inputs);
}

bool VoxCPM2Runtime::prefill(const VoxCPM2PrefillInputs & inputs) {
    clear_error();
    if (!is_initialized) {
        return fail("runtime is not initialized");
    }
    if (inputs.token_ids.empty()) {
        return fail("prefill requires at least one token");
    }

    const int seq_len     = static_cast<int>(inputs.token_ids.size());
    const int hidden      = base_lm.n_embd;
    const int fdim        = feat_dim();
    const int psize       = patch_size();
    const int patch_elems = fdim * psize;

    std::vector<int32_t> text_mask = inputs.text_mask;
    std::vector<int32_t> feat_mask = inputs.feat_mask;
    if (text_mask.empty()) {
        text_mask.assign(static_cast<size_t>(seq_len), 1);
    }
    if (feat_mask.empty()) {
        feat_mask.assign(static_cast<size_t>(seq_len), 0);
    }
    if (text_mask.size() != static_cast<size_t>(seq_len) || feat_mask.size() != static_cast<size_t>(seq_len)) {
        return fail("prefill mask sizes must match token_ids");
    }

    const bool has_feat = std::any_of(feat_mask.begin(), feat_mask.end(), [](int32_t v) { return v != 0; });
    if (has_feat && inputs.audio_feat.size() != static_cast<size_t>(seq_len) * static_cast<size_t>(patch_elems)) {
        return fail("audio_feat must be [feat_dim, patch_size, seq_len] when feat_mask is set");
    }

    reset_state();

    std::vector<float> combined(static_cast<size_t>(hidden) * static_cast<size_t>(seq_len), 0.0f);
    std::vector<float> token_embed;
    for (int i = 0; i < seq_len; ++i) {
        if (text_mask[static_cast<size_t>(i)] == 0) {
            continue;
        }
        if (!token_embeddings.embedding_for_token(inputs.token_ids[static_cast<size_t>(i)], token_embed)) {
            return fail("failed to read token embedding");
        }
        std::copy_n(token_embed.data(), static_cast<size_t>(hidden),
                    combined.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden));
    }

    std::vector<float> feat_embed(static_cast<size_t>(hidden) * static_cast<size_t>(seq_len), 0.0f);
    if (has_feat) {
        std::vector<float> loc_hidden = run_locenc_sequence(inputs.audio_feat, seq_len);
        if (loc_hidden.empty()) {
            return fail("LocEnc sequence forward failed");
        }
        feat_embed = run_enc_to_lm(loc_hidden, seq_len);
        if (feat_embed.empty()) {
            return fail("enc_to_lm projection failed");
        }

        for (int i = 0; i < seq_len; ++i) {
            if (feat_mask[static_cast<size_t>(i)] == 0) {
                continue;
            }
            std::copy_n(feat_embed.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden),
                        static_cast<size_t>(hidden),
                        combined.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden));
        }
    }

    std::vector<float> base_input = combined;
    if (embedding_scale != 0.0f) {
        for (float & v : base_input) {
            v /= embedding_scale;
        }
    }

    if (!base_lm.prefill(base_input.data(), seq_len, 0)) {
        return fail("BaseLM prefill failed");
    }
    std::vector<float> base_hidden = base_lm.get_all_hidden();
    if (base_hidden.size() != static_cast<size_t>(hidden) * static_cast<size_t>(seq_len)) {
        return fail("BaseLM did not return all prefill hidden states");
    }

    std::vector<float> blended = base_hidden;
    if (has_feat) {
        std::vector<float> fsq_hidden = run_fsq(base_hidden, seq_len);
        if (fsq_hidden.empty()) {
            return fail("FSQ prefill forward failed");
        }
        for (int i = 0; i < seq_len; ++i) {
            if (feat_mask[static_cast<size_t>(i)] == 0) {
                continue;
            }
            std::copy_n(fsq_hidden.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden),
                        static_cast<size_t>(hidden),
                        blended.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden));
        }
    }

    std::vector<float> feat_embed_masked(static_cast<size_t>(hidden) * static_cast<size_t>(seq_len), 0.0f);
    for (int i = 0; i < seq_len; ++i) {
        if (feat_mask[static_cast<size_t>(i)] == 0) {
            continue;
        }
        std::copy_n(combined.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden), static_cast<size_t>(hidden),
                    feat_embed_masked.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden));
    }

    // Store for debug/dump

    std::vector<float> residual_fusion_input = run_residual_fusion(blended, feat_embed_masked, seq_len);
    if (residual_fusion_input.empty()) {
        return fail("residual fusion prefill failed");
    }

    // Store for debug/dump

    // Single consistent path (mirrors PyTorch voxcpm2.py:1036-1041): the SAME
    // forward that populates the ResidualLM KV cache also produces residual_hidden,
    // so decode step 0 attends to exactly the K/V that produced the prefill output.
    // prefill_kv() now returns the last hidden state of the prefill forward and the
    // cache writes are pure graph sinks that do not perturb that value.
    std::vector<float> residual_hidden_vec = residual_lm.prefill_kv(residual_fusion_input, seq_len);
    if (residual_hidden_vec.size() != static_cast<size_t>(hidden)) {
        return fail("ResidualLM KV cache prefill failed");
    }

    std::vector<float> lm_hidden_vec;
    copy_token(blended, hidden, seq_len - 1, lm_hidden_vec);

    // Seed the device pipeline state consumed by the decode loop.
    ggml_backend_tensor_set(dev.lm_hidden, lm_hidden_vec.data(), 0, hidden * sizeof(float));
    ggml_backend_tensor_set(dev.residual_hidden, residual_hidden_vec.data(), 0, hidden * sizeof(float));

    std::vector<float> prefix_cond_vec(static_cast<size_t>(patch_elems), 0.0f);
    if (has_feat && feat_mask.back() != 0) {
        const float * patch =
            inputs.audio_feat.data() + static_cast<size_t>(seq_len - 1) * static_cast<size_t>(patch_elems);
        std::copy_n(patch, static_cast<size_t>(patch_elems), prefix_cond_vec.data());
    }
    ggml_backend_tensor_set(dev.prefix_cond, prefix_cond_vec.data(), 0, prefix_cond_vec.size() * sizeof(float));

    current_position  = seq_len;
    dev.pool_count    = 0;
    state_ready       = true;

    return true;
}

std::vector<float> VoxCPM2Runtime::random_noise() {
    const int                       n = feat_dim() * patch_size();
    std::vector<float>              noise(static_cast<size_t>(n));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float & v : noise) {
        v = dist(rng);
    }
    return noise;
}

std::vector<float> VoxCPM2Runtime::run_locenc_sequence(const std::vector<float> & feat, int seq_len) {
    GgmlContextGuard ctx_guard(kLargeGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        return {};
    }

    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, feat_dim(), patch_size(), seq_len);
    ggml_set_input(input);
    ggml_tensor * output = loc_enc.forward_sequence(ctx, input);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kLargeGraphNodes, false);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);

    BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer.buffer) {
        return {};
    }

    ggml_backend_tensor_set(input, feat.data(), 0, feat.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return {};
    }
    return tensor_to_vector(output);
}

std::vector<float> VoxCPM2Runtime::run_enc_to_lm(const std::vector<float> & locenc_hidden, int seq_len) {
    GgmlContextGuard ctx_guard(kSmallGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        return {};
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, loc_enc.config.transformer.hidden_size, seq_len);
    ggml_set_input(input);
    ggml_tensor * output = projections.enc_to_lm(ctx, input);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kSmallGraphNodes, false);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);

    BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer.buffer) {
        return {};
    }

    ggml_backend_tensor_set(input, locenc_hidden.data(), 0, locenc_hidden.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return {};
    }
    return tensor_to_vector(output);
}

std::vector<float> VoxCPM2Runtime::run_fsq(const std::vector<float> & input_vec, int seq_len) {
    GgmlContextGuard ctx_guard(kSmallGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        return {};
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fsq.config.hidden_size, seq_len);
    ggml_set_input(input);
    ggml_tensor * output = fsq.forward(ctx, input);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kMediumGraphNodes, false);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);

    BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer.buffer) {
        return {};
    }

    ggml_backend_tensor_set(input, input_vec.data(), 0, input_vec.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return {};
    }
    return tensor_to_vector(output);
}

std::vector<float> VoxCPM2Runtime::run_residual_fusion(const std::vector<float> & blended,
                                                       const std::vector<float> & feat_embed,
                                                       int                        seq_len) {
    GgmlContextGuard ctx_guard(kSmallGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        return {};
    }

    ggml_tensor * blended_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, projections.config.lm_hidden_size, seq_len);
    ggml_tensor * feat_t    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, projections.config.lm_hidden_size, seq_len);
    ggml_set_input(blended_t);
    ggml_set_input(feat_t);
    ggml_tensor * output = projections.build_residual_fusion(ctx, blended_t, feat_t);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kSmallGraphNodes, false);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);

    BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer.buffer) {
        return {};
    }

    ggml_backend_tensor_set(blended_t, blended.data(), 0, blended.size() * sizeof(float));
    ggml_backend_tensor_set(feat_t, feat_embed.data(), 0, feat_embed.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return {};
    }
    return tensor_to_vector(output);
}

bool VoxCPM2Runtime::run_decode_back_half() {
    const int hidden      = base_lm.n_embd;
    const int fdim        = feat_dim();
    const int psize       = patch_size();
    const int patch_elems = fdim * psize;
    const int p           = dev.pool_count;  // pool slot for this step's patch

    // State commits from the front-half's device outputs. These MUST use
    // ggml_backend_tensor_copy (backend device copies) instead of graph cpy
    // nodes: the front-half output tensors carry op chains, so an in-graph cpy
    // would re-expand the entire DiT graph into this graph (recompute + wrong
    // ordering vs the lm/res staging writes). The copies land in leaf buffers
    // (dev.prefix_cond, dev.pool@p) that this graph and the AudioVAE consume
    // as plain leaves. (dev.embed_staging is staged in decode_step, before the
    // BaseLM decode.)
    GgmlContextGuard ctx_guard(kMediumGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        return fail("failed to create decode_back_half context");
    }

    // Pool / prefix-condition commit views (fresh per step so the pool offset
    // needs no in-place view mutation). Views must be bound to the backend
    // buffer before use in ggml_backend_tensor_copy.
    ggml_tensor * pool_view =
        ggml_view_2d(ctx, dev.pool, fdim, psize, dev.pool->nb[1],
                     static_cast<size_t>(p) * static_cast<size_t>(patch_elems) * sizeof(float));
    ggml_tensor * cond_view = ggml_view_2d(ctx, dev.prefix_cond, fdim, psize, dev.prefix_cond->nb[1], 0);
    ggml_backend_view_init(pool_view);
    ggml_backend_view_init(cond_view);
    ggml_backend_tensor_copy(cached_front_half.patch_output, pool_view);
    ggml_backend_tensor_copy(cached_front_half.patch_output, cond_view);

    // Device-tensor inputs. base_hidden is the BaseLM hidden state (filled from
    // the llama embeddings buffer); embed is the staged front-half output (leaf).
    // [hidden, 1] shapes match the previous CPU-vector graph plumbing exactly.
    ggml_tensor * base_hidden_t = ggml_view_2d(ctx, dev.base_hidden, hidden, 1, dev.base_hidden->nb[1], 0);
    ggml_tensor * embed_t = ggml_view_2d(ctx, dev.embed_staging, hidden, 1, dev.embed_staging->nb[1], 0);

    // FSQ
    ggml_tensor * lm_hidden = fsq.forward(ctx, base_hidden_t);  // [hidden, 1]
    // Residual fusion
    ggml_tensor * fusion = projections.build_residual_fusion(ctx, lm_hidden, embed_t);  // [hidden, 1]
    // ResidualLM single-step decode (KV cache)
    std::vector<ggml_tensor *> cache_writes;
    ggml_tensor * res_hidden =
        voxcpm2_transformer_forward_step(ctx, residual_lm.config, residual_lm.weights, fusion, current_position,
                                         residual_lm.kv_cache, &cache_writes);  // [hidden] 1D

    // State commits for the next step's front-half graph (pure sinks, expand
    // only this graph's own chain — safe as in-graph cpys).
    ggml_tensor * lm_staging_cpy =
        ggml_cpy(ctx, lm_hidden, ggml_view_2d(ctx, dev.lm_hidden, hidden, 1, dev.lm_hidden->nb[1], 0));
    ggml_tensor * res_staging_cpy = ggml_cpy(ctx, res_hidden, ggml_view_1d(ctx, dev.residual_hidden, hidden, 0));

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kMediumGraphNodes, false);
    ggml_set_output(lm_hidden);
    ggml_set_output(res_hidden);
    ggml_build_forward_expand(graph, lm_hidden);
    ggml_build_forward_expand(graph, res_hidden);
    // KV cache writes as independent roots so the current token's K/V commits
    // without perturbing the decode output value.
    for (ggml_tensor * w : cache_writes) {
        ggml_build_forward_expand(graph, w);
    }
    ggml_build_forward_expand(graph, lm_staging_cpy);
    ggml_build_forward_expand(graph, res_staging_cpy);

    BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer.buffer) {
        return fail("failed to allocate decode_back_half graph tensors");
    }

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return fail("decode_back_half graph compute failed");
    }
    return true;
}

bool VoxCPM2Runtime::init_device_state() {
    dev.free();

    const int hidden        = base_lm.n_embd;
    const int fdim          = feat_dim();
    const int psize         = patch_size();
    const int patch_elems   = fdim * psize;
    const int pool_capacity = 4096;  // upper bound for max_steps (default 200, auto up to 2000)

    ggml_init_params params{};
    params.mem_size   = 16 * ggml_tensor_overhead();
    params.mem_buffer = nullptr;
    params.no_alloc   = true;
    dev.ctx = ggml_init(params);
    if (!dev.ctx) {
        return fail("failed to create device state context");
    }

    dev.lm_hidden       = ggml_new_tensor_1d(dev.ctx, GGML_TYPE_F32, hidden);
    dev.residual_hidden = ggml_new_tensor_1d(dev.ctx, GGML_TYPE_F32, hidden);
    dev.prefix_cond     = ggml_new_tensor_2d(dev.ctx, GGML_TYPE_F32, fdim, psize);
    dev.base_hidden     = ggml_new_tensor_1d(dev.ctx, GGML_TYPE_F32, hidden);
    dev.embed_staging   = ggml_new_tensor_1d(dev.ctx, GGML_TYPE_F32, hidden);
    dev.pool            = ggml_new_tensor_3d(dev.ctx, GGML_TYPE_F32, fdim, psize, pool_capacity);
    dev.time_table      = ggml_new_tensor_2d(dev.ctx, GGML_TYPE_F32, loc_dit.config.transformer.hidden_size, kMaxTimeTableSteps);
    dev.pool_capacity   = pool_capacity;

    dev.buf = ggml_backend_alloc_ctx_tensors(dev.ctx, backend);
    if (!dev.buf) {
        dev.free();
        return fail("failed to allocate device state buffer");
    }

    // prefix_cond must be zeroed (prefill may leave it as the all-zero fallback).
    std::vector<float> zeros(static_cast<size_t>(patch_elems), 0.0f);
    ggml_backend_tensor_set(dev.prefix_cond, zeros.data(), 0, zeros.size() * sizeof(float));

    LOG_INF("VoxCPM2Runtime: device state allocated (pool_capacity=%d, buffer=%.1f MiB)\n", pool_capacity,
            static_cast<double>(ggml_backend_buffer_get_size(dev.buf)) / (1024.0 * 1024.0));
    return true;
}

bool VoxCPM2Runtime::build_time_table(int n_steps, float sway_coef) {
    if (n_steps <= 0) {
        return fail("build_time_table: n_steps must be positive");
    }
    if (n_steps > kMaxTimeTableSteps) {
        return fail("build_time_table: n_steps exceeds kMaxTimeTableSteps");
    }
    if (dev.time_table_steps == n_steps) {
        return true;  // already built for this n_steps
    }

    const int hidden = loc_dit.config.transformer.hidden_size;

    ggml_init_params params{};
    params.mem_size   = 64ull * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc   = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return fail("failed to create time table context");
    }

    const std::vector<float> t_span = cfm_solver.build_timesteps(n_steps, sway_coef);
    float                    t      = t_span[0];
    float                    dt     = t_span[0] - t_span[1];

    // Replicate the exact t progression of UnifiedCFMSolver::solve: step i uses
    // t = t_span[i-1] evolved by the same float operations (t -= dt). This keeps
    // the precomputed embeddings bit-identical to the in-graph chain.
    ggml_tensor * zero_scalar = ggml_arange(ctx, 0.0f, 1.0f, 1.0f);
    ggml_tensor * delta_zero  = loc_dit.build_delta_time_embedding(ctx, zero_scalar);

    std::vector<ggml_tensor *> cols;
    cols.reserve(static_cast<size_t>(n_steps));
    for (int step = 1; step <= n_steps; ++step) {
        ggml_tensor * t_scalar = ggml_arange(ctx, t, t + 1.0f, 1.0f);
        ggml_tensor * emb      = loc_dit.build_time_embedding(ctx, t_scalar);  // [hidden] 1D
        emb                    = ggml_add(ctx, emb, delta_zero);               // same as compute_velocity_with_cfg
        emb                    = ggml_reshape_2d(ctx, emb, hidden, 1);         // [hidden, 1]
        cols.push_back(emb);

        t -= dt;
        if (step < n_steps) {
            dt = t - t_span[static_cast<size_t>(step + 1)];
        }
    }

    ggml_tensor * table = cols[0];
    for (int i = 1; i < n_steps; ++i) {
        table = ggml_concat(ctx, table, cols[i], 1);  // [hidden, n_steps]
    }

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 65536, false);
    ggml_set_output(table);
    ggml_build_forward_expand(graph, table);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return fail("failed to allocate time table buffer");
    }

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return fail("time table compute failed");
    }

    GGML_ASSERT(ggml_nelements(table) <= ggml_nelements(dev.time_table));
    // One-shot host round-trip: the table is tiny (hidden x n_steps) and built
    // once per (n_steps, sway_coef) — never re-uploaded per patch.
    std::vector<float> tmp(static_cast<size_t>(hidden) * n_steps);
    ggml_backend_tensor_get(table, tmp.data(), 0, tmp.size() * sizeof(float));
    ggml_backend_tensor_set(dev.time_table, tmp.data(), 0, tmp.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    dev.time_table_steps = n_steps;
    LOG_INF("VoxCPM2Runtime: precomputed time table (%d steps x %d hidden)\n", n_steps, hidden);
    return true;
}

bool VoxCPM2Runtime::ensure_decode_front_half_graph(int n_timesteps, float cfg_value) {
    if (cached_front_half.graph && cached_front_half.cached_timesteps == n_timesteps &&
        cached_front_half.cached_cfg == cfg_value) {
        return true;
    }

    if (!build_time_table(n_timesteps, cfm_solver.config.sway_sampling_coef)) {
        return false;
    }

    cached_front_half.free_graph();

    ggml_init_params ctx_params{};
    ctx_params.mem_size   = kLargeGraphMem;
    ctx_params.mem_buffer = nullptr;
    ctx_params.no_alloc   = true;
    cached_front_half.ctx = ggml_init(ctx_params);
    if (!cached_front_half.ctx) {
        return fail("failed to create decode_front_half graph context");
    }

    ggml_context * ctx    = cached_front_half.ctx;
    const int      fdim   = feat_dim();
    const int      psize  = patch_size();
    const int      hidden = base_lm.n_embd;

    // Graph inputs. Only the noise input is uploaded per step (the RNG noise is
    // host-generated); lm/res/cond are views of the persistent device staging
    // buffers filled by the back-half graph / prefill — no per-step uploads.
    cached_front_half.noise_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fdim, psize);
    ggml_set_input(cached_front_half.noise_input);
    cached_front_half.lm_input    = ggml_view_1d(ctx, dev.lm_hidden, hidden, 0);
    cached_front_half.res_input   = ggml_view_1d(ctx, dev.residual_hidden, hidden, 0);
    cached_front_half.cond_input  = ggml_view_2d(ctx, dev.prefix_cond, fdim, psize, dev.prefix_cond->nb[1], 0);

    // Build dit condition: mu = project(lm_hidden, residual_hidden)
    ggml_tensor * mu = projections.build_dit_condition(ctx, cached_front_half.lm_input, cached_front_half.res_input);

    // CFM solve (all Euler steps in one graph)
    ggml_tensor * patch = cfm_solver.solve(ctx, cached_front_half.noise_input, mu, cached_front_half.cond_input,
                                           loc_dit, n_timesteps, cfg_value, 1.0f, cfm_solver.config.sway_sampling_coef,
                                           cfm_solver.config.use_cfg_zero_star, dev.time_table);
    cached_front_half.patch_output = patch;

    // LocEnc + enc_to_lm
    ggml_tensor * encoded          = loc_enc.forward_patch(ctx, patch);
    cached_front_half.embed_output = projections.enc_to_lm(ctx, encoded);

    // Stop predictor (uses lm_hidden, independent of CFM output)
    cached_front_half.stop_output = stop_predictor.forward(ctx, cached_front_half.lm_input);

    ggml_set_output(cached_front_half.patch_output);
    ggml_set_output(cached_front_half.embed_output);
    ggml_set_output(cached_front_half.stop_output);

    cached_front_half.graph = ggml_new_graph_custom(ctx, kLargeGraphNodes, false);
    ggml_build_forward_expand(cached_front_half.graph, cached_front_half.patch_output);
    ggml_build_forward_expand(cached_front_half.graph, cached_front_half.embed_output);
    ggml_build_forward_expand(cached_front_half.graph, cached_front_half.stop_output);

    // Use ggml_gallocr — the standard ggml graph-aware allocator.
    // Unlike ggml_backend_alloc_ctx_tensors (which naively allocates every tensor),
    // gallocr analyzes tensor lifetimes from the graph and allocates based on the
    // actual compute plan. This is the same approach used by ggml_backend_sched internally.
    cached_front_half.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!cached_front_half.galloc) {
        cached_front_half.free_graph();
        return fail("failed to create graph allocator for decode_front_half");
    }

    if (!ggml_gallocr_reserve(cached_front_half.galloc, cached_front_half.graph)) {
        cached_front_half.free_graph();
        return fail("failed to reserve graph memory for decode_front_half");
    }

    cached_front_half.cached_timesteps = n_timesteps;
    cached_front_half.cached_cfg       = cfg_value;

    LOG_INF("VoxCPM2Runtime: built decode_front_half graph (timesteps=%d, cfg=%.2f, nodes=%d, buffer=%.1f MiB)\n",
            n_timesteps, cfg_value, ggml_graph_n_nodes(cached_front_half.graph),
            static_cast<double>(ggml_gallocr_get_buffer_size(cached_front_half.galloc, 0)) / (1024.0 * 1024.0));
    return true;
}

bool VoxCPM2Runtime::run_decode_front_half(const std::vector<float> &    noise,
                                           const VoxCPM2GenerateParams & params,
                                           VoxCPM2DecodeStepResult &     result) {
    const int patch_elems = feat_dim() * patch_size();
    if (noise.size() != static_cast<size_t>(patch_elems)) {
        return fail("decode noise size does not match feat_dim * patch_size");
    }

    if (!ensure_decode_front_half_graph(params.inference_timesteps, params.cfg_value)) {
        return false;
    }

    if (!ggml_gallocr_alloc_graph(cached_front_half.galloc, cached_front_half.graph)) {
        return fail("failed to allocate decode_front_half graph tensors");
    }

    // Temperature scaling is CPU-side since the graph is built with temperature=1.0.
    // The noise is host-generated by the RNG, so its per-step upload is a required
    // CPU touchpoint; lm/res/cond are device views already in place.
    if (params.temperature != 1.0f) {
        std::vector<float> scaled_noise(noise.size());
        for (size_t i = 0; i < noise.size(); ++i) {
            scaled_noise[i] = noise[i] * params.temperature;
        }
        ggml_backend_tensor_set(cached_front_half.noise_input, scaled_noise.data(), 0,
                                scaled_noise.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(cached_front_half.noise_input, noise.data(), 0, noise.size() * sizeof(float));
    }

    if (ggml_backend_graph_compute(backend, cached_front_half.graph) != GGML_STATUS_SUCCESS) {
        return fail("decode_front_half graph compute failed");
    }

    // The CPU reads back ONLY the stop logits (2 floats). The per-step finite
    // check on the latent patch / current_embed is dropped (roadmap decision):
    // a non-finite latent would surface here as non-finite stop logits, which
    // still aborts the run — the guard just moved to a cheaper readback.
    float stop_logits[2] = { 0.0f, 0.0f };
    ggml_backend_tensor_get(cached_front_half.stop_output, stop_logits, 0, 2 * sizeof(float));
    if (!std::isfinite(stop_logits[0]) || !std::isfinite(stop_logits[1])) {
        return fail("decode_front_half produced non-finite stop logits");
    }
    result.continue_logit = stop_logits[0];
    result.stop_logit     = stop_logits[1];
    result.should_stop    = stop_logits[1] > stop_logits[0];

    result.position = current_position;
    return true;
}

VoxCPM2DecodeStepResult VoxCPM2Runtime::decode_step(const VoxCPM2GenerateParams & params) {
    if (params.seed != 0) {
        rng.seed(params.seed + static_cast<uint32_t>(current_position));
    }
    return decode_step(random_noise(), params);
}

VoxCPM2DecodeStepResult VoxCPM2Runtime::decode_step(const std::vector<float> &    noise,
                                                    const VoxCPM2GenerateParams & params) {
    clear_error();
    VoxCPM2DecodeStepResult result;
    if (!is_initialized || !state_ready) {
        fail("decode_step requires initialized runtime and successful prefill");
        return result;
    }

    voxcpm2_profile::tick();
    if (!run_decode_front_half(noise, params, result)) {
        return result;
    }
    voxcpm2_profile::accum_dit += voxcpm2_profile::since_last();
    // No per-step finite check on the patch/embed (roadmap decision): NaN would
    // be caught by the non-finite stop-logits check inside run_decode_front_half.

    // Stage the front-half's device embed output into a leaf buffer so the
    // back-half graph can consume it without re-expanding the DiT graph.
    ggml_backend_tensor_copy(cached_front_half.embed_output, dev.embed_staging);

    // BaseLM decode consumes the staged device embed output.
    if (!base_lm.decode_step(dev.embed_staging, current_position, embedding_scale)) {
        fail("BaseLM decode_step failed");
        return {};
    }
    voxcpm2_profile::accum_llm += voxcpm2_profile::since_last();

    if (!base_lm.get_last_hidden(dev.base_hidden)) {
        fail("BaseLM decode_step did not return a hidden state");
        return {};
    }

    voxcpm2_profile::tick();
    if (!run_decode_back_half()) {
        return {};
    }
    const double back_half_s = voxcpm2_profile::since_last();
    voxcpm2_profile::accum_backhalf += back_half_s;
    voxcpm2_profile::accum_fsq += back_half_s;

    ++dev.pool_count;
    ++current_position;
    state_ready = true;
    result.valid = true;
    return result;
}

void VoxCPM2Runtime::decode_loop(const VoxCPM2GenerateParams &                                params,
                                 const std::function<void(const VoxCPM2DecodeStepResult &)> & callback) {
    voxcpm2_profile::accum_dit = voxcpm2_profile::accum_llm = voxcpm2_profile::accum_fsq = voxcpm2_profile::accum_res = 0;
    voxcpm2_profile::accum_backhalf = 0;
    voxcpm2_profile::n_steps = 0;
    for (int i = 0; i < params.max_steps; ++i) {
        VoxCPM2DecodeStepResult step = decode_step(params);
        if (!step.valid) {
            break;
        }
        ++voxcpm2_profile::n_steps;
        if (callback) {
            callback(step);
        }
        if (params.stop_on_predictor && i > params.min_steps && step.should_stop) {
            break;
        }
    }
    voxcpm2_profile::dump();
}

std::vector<float> VoxCPM2Runtime::decode_to_waveform(int target_sr) {
    clear_error();
    if (!is_initialized) {
        fail("runtime is not initialized");
        return {};
    }
    const int n_patches = dev.pool_count;
    if (n_patches <= 0) {
        return {};
    }

    const int fdim         = feat_dim();
    const int psize        = patch_size();
    const int total_frames = n_patches * psize;

    GgmlContextGuard ctx_guard(kLargeGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        fail("failed to create AudioVAE decode context");
        return {};
    }

    // Latents from the device pool, no CPU staging. The pool stores patches as
    // [feat_dim, patch_size, n_patches] (patch p, channel c, frame t at
    // p*patch_elems + c + t*feat_dim), which is already the [feat_dim,
    // total_frames] layout: (c, t, p) at c + t*feat_dim + p*patch_elems =
    // c + feat_dim*(4p + t) = c + feat_dim*frame. The AudioVAE input is a
    // contiguous [total_frames, feat_dim] tensor with element
    // (frame, c) at frame + c*total_frames — exactly the element order of the
    // former CPU reassembly loop. So the whole transform is a 2D transpose.
    ggml_tensor * pool_mat = ggml_view_2d(ctx, dev.pool, fdim, total_frames, fdim * sizeof(float), 0);
    ggml_tensor * latents_t = ggml_cont(ctx, ggml_transpose(ctx, pool_mat));

    ggml_tensor * waveform =
        audio_vae.decode(ctx, latents_t, target_sr > 0 ? target_sr : audio_vae.config.output_sample_rate());

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kLargeGraphNodes, false);
    ggml_set_output(waveform);
    ggml_build_forward_expand(graph, waveform);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!galloc) {
        fail("failed to create AudioVAE decode graph allocator");
        return {};
    }
    if (!ggml_gallocr_reserve(galloc, graph)) {
        ggml_gallocr_free(galloc);
        fail("failed to reserve AudioVAE decode graph memory");
        return {};
    }
    if (!ggml_gallocr_alloc_graph(galloc, graph)) {
        ggml_gallocr_free(galloc);
        fail("failed to allocate AudioVAE decode graph tensors");
        return {};
    }

    audio_vae.prepare_decode_inputs();
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(galloc);
        fail("AudioVAE decode graph compute failed");
        return {};
    }

    auto result = tensor_to_vector(waveform);
    ggml_gallocr_free(galloc);
    return result;
}

std::vector<float> VoxCPM2Runtime::encode_reference_audio(const std::vector<float> & reference_wav, int sample_rate) {
    clear_error();
    if (!is_initialized) {
        fail("runtime is not initialized");
        return {};
    }
    if (reference_wav.empty()) {
        fail("reference_wav must not be empty");
        return {};
    }

    const int          actual_sample_rate = sample_rate > 0 ? sample_rate : audio_vae.config.sample_rate;
    std::vector<float> audio = resample_mono_linear(reference_wav, actual_sample_rate, audio_vae.config.sample_rate);
    const int          audio_patch_len = patch_size() * audio_vae.config.hop_length();
    if (audio_patch_len <= 0) {
        fail("invalid AudioVAE hop length or patch size");
        return {};
    }
    const size_t patch_len = static_cast<size_t>(audio_patch_len);
    const size_t aligned   = ((audio.size() + patch_len - 1) / patch_len) * patch_len;
    audio.resize(aligned, 0.0f);

    GgmlContextGuard ctx_guard(kLargeGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        fail("failed to create AudioVAE encode context");
        return {};
    }

    ggml_tensor * waveform_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<int64_t>(audio.size()));
    ggml_set_input(waveform_t);
    ggml_tensor * latent      = audio_vae.encode(ctx, waveform_t);
    ggml_tensor * patch_major = ggml_cont(ctx, ggml_transpose(ctx, latent));

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kLargeGraphNodes, false);
    ggml_set_output(patch_major);
    ggml_build_forward_expand(graph, patch_major);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!galloc) {
        fail("failed to create AudioVAE encode graph allocator");
        return {};
    }
    if (!ggml_gallocr_reserve(galloc, graph)) {
        ggml_gallocr_free(galloc);
        fail("failed to reserve AudioVAE encode graph memory");
        return {};
    }
    if (!ggml_gallocr_alloc_graph(galloc, graph)) {
        ggml_gallocr_free(galloc);
        fail("failed to allocate AudioVAE encode graph tensors");
        return {};
    }

    ggml_backend_tensor_set(waveform_t, audio.data(), 0, audio.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(galloc);
        fail("AudioVAE encode graph compute failed");
        return {};
    }

    const int total_latent_frames = static_cast<int>(latent->ne[0]);
    const int latent_dim          = static_cast<int>(latent->ne[1]);
    if (latent_dim != feat_dim()) {
        ggml_gallocr_free(galloc);
        fail("AudioVAE reference latent dimension does not match VoxCPM2 feat_dim");
        return {};
    }
    if (total_latent_frames <= 0 || total_latent_frames % patch_size() != 0) {
        ggml_gallocr_free(galloc);
        fail("AudioVAE reference latent frames are not divisible by patch_size");
        return {};
    }

    auto result = tensor_to_vector(patch_major);
    ggml_gallocr_free(galloc);
    return result;
}

std::vector<int32_t> VoxCPM2Runtime::expand_multichar_cjk_tokens(const std::vector<int32_t> & ids) const {
    std::vector<int32_t> expanded;
    expanded.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t id = ids[i];
        const auto    it = cjk_split_map.find(id);
        if (it == cjk_split_map.end()) {
            const auto prefix_it = cjk_prefix_single_split_map.find(id);
            if (prefix_it != cjk_prefix_single_split_map.end() && i + 1 < ids.size() &&
                cjk_token_ids.find(ids[i + 1]) != cjk_token_ids.end()) {
                expanded.insert(expanded.end(), prefix_it->second.begin(), prefix_it->second.end());
            } else {
                expanded.push_back(id);
            }
        } else {
            expanded.insert(expanded.end(), it->second.begin(), it->second.end());
        }
    }
    return expanded;
}

std::vector<int32_t> VoxCPM2Runtime::tokenize_text(const std::string & text, bool add_special, bool parse_special) {
    clear_error();
    if (!is_initialized) {
        fail("runtime is not initialized");
        return {};
    }
    if (!tokenizer_available || !base_lm.vocab) {
        fail("text tokenization is unavailable; re-export BaseLM GGUF with tokenizer.json metadata");
        return {};
    }

    std::vector<llama_token> tokens(static_cast<size_t>(text.size()) + 8);
    int32_t n_tokens = llama_tokenize(base_lm.vocab, text.data(), static_cast<int32_t>(text.size()), tokens.data(),
                                      static_cast<int32_t>(tokens.size()), add_special, parse_special);
    if (n_tokens == std::numeric_limits<int32_t>::min()) {
        fail("text tokenization overflowed int32_t token count");
        return {};
    }
    if (n_tokens < 0) {
        tokens.resize(static_cast<size_t>(-n_tokens));
        n_tokens = llama_tokenize(base_lm.vocab, text.data(), static_cast<int32_t>(text.size()), tokens.data(),
                                  static_cast<int32_t>(tokens.size()), add_special, parse_special);
    }
    if (n_tokens < 0) {
        fail("llama_tokenize failed");
        return {};
    }

    tokens.resize(static_cast<size_t>(n_tokens));
    std::vector<int32_t> ids(tokens.begin(), tokens.end());
    return expand_multichar_cjk_tokens(ids);
}

bool VoxCPM2Runtime::build_reference_prefill_inputs(const std::vector<int32_t> & text_token_ids,
                                                    const std::vector<float> &   reference_feat,
                                                    bool                         append_audio_start,
                                                    VoxCPM2PrefillInputs &       inputs) {
    inputs = {};
    if (text_token_ids.empty()) {
        return fail("text tokenization produced no tokens");
    }

    const int    patch_elems = feat_dim() * patch_size();
    const size_t stride      = static_cast<size_t>(patch_elems);
    if (patch_elems <= 0) {
        return fail("invalid feat_dim or patch_size");
    }
    if (reference_feat.empty() || (reference_feat.size() % stride) != 0) {
        return fail("reference features must contain whole VoxCPM2 latent patches");
    }

    const int reference_frames = static_cast<int>(reference_feat.size() / stride);
    if (reference_frames <= 0) {
        return fail("reference features are empty");
    }

    std::vector<int32_t> prompt = text_token_ids;
    if (append_audio_start && (prompt.empty() || prompt.back() != kAudioStartToken)) {
        prompt.push_back(kAudioStartToken);
    }

    const int seq_len = reference_frames + 2 + static_cast<int>(prompt.size());
    inputs.token_ids.reserve(static_cast<size_t>(seq_len));
    inputs.text_mask.reserve(static_cast<size_t>(seq_len));
    inputs.feat_mask.reserve(static_cast<size_t>(seq_len));
    inputs.audio_feat.reserve(static_cast<size_t>(seq_len) * stride);

    const auto append_zero_patch = [&]() {
        inputs.audio_feat.insert(inputs.audio_feat.end(), stride, 0.0f);
    };

    inputs.token_ids.push_back(kRefAudioStartToken);
    inputs.text_mask.push_back(1);
    inputs.feat_mask.push_back(0);
    append_zero_patch();

    for (int i = 0; i < reference_frames; ++i) {
        inputs.token_ids.push_back(0);
        inputs.text_mask.push_back(0);
        inputs.feat_mask.push_back(1);
        const size_t offset = static_cast<size_t>(i) * stride;
        inputs.audio_feat.insert(inputs.audio_feat.end(), reference_feat.begin() + static_cast<std::ptrdiff_t>(offset),
                                 reference_feat.begin() + static_cast<std::ptrdiff_t>(offset + stride));
    }

    inputs.token_ids.push_back(kRefAudioEndToken);
    inputs.text_mask.push_back(1);
    inputs.feat_mask.push_back(0);
    append_zero_patch();

    for (const int32_t token : prompt) {
        inputs.token_ids.push_back(token);
        inputs.text_mask.push_back(1);
        inputs.feat_mask.push_back(0);
        append_zero_patch();
    }

    return true;
}

bool VoxCPM2Runtime::build_continuation_prefill_inputs(const std::vector<int32_t> & text_token_ids,
                                                       const std::vector<float> &   prompt_feat,
                                                       bool                         append_audio_start,
                                                       VoxCPM2PrefillInputs &       inputs) {
    // Mirrors Python continuation mode (voxcpm2.py:589-623). The text segment
    // (already the tokenized prompt_text + target_text concatenation) is laid on
    // the text track, followed by audio_start, then the prompt-audio VAE features
    // on the audio track. audio_start (token 101) marks the text/audio boundary.
    inputs = {};
    if (text_token_ids.empty()) {
        return fail("text tokenization produced no tokens");
    }

    const int    patch_elems = feat_dim() * patch_size();
    const size_t stride      = static_cast<size_t>(patch_elems);
    if (patch_elems <= 0) {
        return fail("invalid feat_dim or patch_size");
    }
    if (prompt_feat.empty() || (prompt_feat.size() % stride) != 0) {
        return fail("prompt features must contain whole VoxCPM2 latent patches");
    }

    const int prompt_frames = static_cast<int>(prompt_feat.size() / stride);
    if (prompt_frames <= 0) {
        return fail("prompt features are empty");
    }

    // text region = [tokens..., audio_start]; matches Python text_length, which
    // includes audio_start (text_token cat audio_start_token before text_length).
    std::vector<int32_t> text_segment = text_token_ids;
    if (append_audio_start && (text_segment.empty() || text_segment.back() != kAudioStartToken)) {
        text_segment.push_back(kAudioStartToken);
    }

    const int text_length = static_cast<int>(text_segment.size());
    const int seq_len      = text_length + prompt_frames;
    inputs.token_ids.reserve(static_cast<size_t>(seq_len));
    inputs.text_mask.reserve(static_cast<size_t>(seq_len));
    inputs.feat_mask.reserve(static_cast<size_t>(seq_len));
    inputs.audio_feat.reserve(static_cast<size_t>(seq_len) * stride);

    const auto append_zero_patch = [&]() {
        inputs.audio_feat.insert(inputs.audio_feat.end(), stride, 0.0f);
    };

    // Text region: text tokens (incl. audio_start), text_mask=1, feat_mask=0,
    // zero audio patches (text_pad_feat in Python).
    for (const int32_t token : text_segment) {
        inputs.token_ids.push_back(token);
        inputs.text_mask.push_back(1);
        inputs.feat_mask.push_back(0);
        append_zero_patch();
    }

    // Prompt-audio region: pad token 0 (prompt_pad_token), text_mask=0, feat_mask=1,
    // carrying the prompt VAE features (prompt_feat) on the audio track.
    for (int i = 0; i < prompt_frames; ++i) {
        inputs.token_ids.push_back(0);
        inputs.text_mask.push_back(0);
        inputs.feat_mask.push_back(1);
        const size_t offset = static_cast<size_t>(i) * stride;
        inputs.audio_feat.insert(inputs.audio_feat.end(), prompt_feat.begin() + static_cast<std::ptrdiff_t>(offset),
                                 prompt_feat.begin() + static_cast<std::ptrdiff_t>(offset + stride));
    }

    return true;
}

std::vector<float> VoxCPM2Runtime::generate_tokens(const std::vector<int32_t> &  token_ids,
                                                   const VoxCPM2GenerateParams & params) {
    clear_error();
    if (params.seed != 0) {
        rng.seed(params.seed);
    }

    // Auto-compute max_steps from text token count if not explicitly overridden.
    // VoxCPM.cpp: max_len = text_tokens * ratio + 10, capped at 2000.
    VoxCPM2GenerateParams effective_params = params;
    if (params.max_steps >= 200) {  // default; user did not override via --steps
        const int n_text_tokens    = static_cast<int>(token_ids.size());
        const int auto_steps       = std::max(15, n_text_tokens * 3 + 15);
        effective_params.max_steps = std::min(auto_steps, params.max_steps);
        LOG_INF("VoxCPM2Runtime: auto max_steps=%d (text_tokens=%d)\n", effective_params.max_steps, n_text_tokens);
    }

    std::vector<int32_t> prompt = token_ids;
    if (params.append_audio_start && (prompt.empty() || prompt.back() != kAudioStartToken)) {
        prompt.push_back(kAudioStartToken);
    }
    if (!prefill_tokens(prompt)) {
        return {};
    }
    decode_loop(effective_params, nullptr);
    if (!last_error_msg.empty()) {
        return {};
    }
    return decode_to_waveform(effective_params.target_sr);
}

std::vector<float> VoxCPM2Runtime::generate(const std::string & text, const VoxCPM2GenerateParams & params) {
    std::vector<int32_t> token_ids = tokenize_text(text, false, true);
    if (token_ids.empty()) {
        if (last_error_msg.empty()) {
            fail("text tokenization produced no tokens");
        }
        return {};
    }
    return generate_tokens(token_ids, params);
}

std::vector<float> VoxCPM2Runtime::generate_with_clone(const std::string &           text,
                                                       const std::vector<float> &    reference_wav,
                                                       const VoxCPM2GenerateParams & params) {
    std::vector<int32_t> token_ids = tokenize_text(text, false, true);
    if (token_ids.empty()) {
        if (last_error_msg.empty()) {
            fail("text tokenization produced no tokens");
        }
        return {};
    }

    voxcpm2_profile::tick();
    std::vector<float> reference_feat = encode_reference_audio(reference_wav, params.reference_sample_rate);
    if (reference_feat.empty()) {
        return {};
    }
    voxcpm2_profile::accum_refenc += voxcpm2_profile::since_last();

    VoxCPM2PrefillInputs inputs;
    if (!build_reference_prefill_inputs(token_ids, reference_feat, params.append_audio_start, inputs)) {
        return {};
    }

    if (params.seed != 0) {
        rng.seed(params.seed);
    }
    voxcpm2_profile::tick();
    if (!prefill(inputs)) {
        return {};
    }
    voxcpm2_profile::accum_prefill += voxcpm2_profile::since_last();
    decode_loop(params, nullptr);
    if (!last_error_msg.empty()) {
        return {};
    }
    voxcpm2_profile::tick();
    std::vector<float> wav = decode_to_waveform(params.target_sr);
    voxcpm2_profile::accum_vae += voxcpm2_profile::since_last();
    voxcpm2_profile::dump();
    return wav;
}

bool VoxCPM2Runtime::generate_with_clone_streaming(const std::string &               text,
                                                   const std::vector<float> &        reference_wav,
                                                   const VoxCPM2AudioChunkCallback & callback,
                                                   const VoxCPM2GenerateParams &     params) {
    std::vector<int32_t> token_ids = tokenize_text(text, false, true);
    if (token_ids.empty()) {
        if (last_error_msg.empty()) {
            fail("text tokenization produced no tokens");
        }
        return false;
    }

    std::vector<float> reference_feat = encode_reference_audio(reference_wav, params.reference_sample_rate);
    if (reference_feat.empty()) {
        return false;
    }

    VoxCPM2PrefillInputs inputs;
    if (!build_reference_prefill_inputs(token_ids, reference_feat, params.append_audio_start, inputs)) {
        return false;
    }

    if (params.seed != 0) {
        rng.seed(params.seed);
    }
    if (!prefill(inputs)) {
        return false;
    }
    return decode_streaming_from_ready_state(params, callback);
}

std::vector<float> VoxCPM2Runtime::generate_with_continuation(const std::string &           target_text,
                                                             const std::string &           prompt_text,
                                                             const std::vector<float> &    prompt_wav,
                                                             const VoxCPM2GenerateParams & params) {
    // Continuation-mode voice cloning (Python voxcpm2.py:589-623 / 668-676).
    // Tokenize the CONCATENATED string (prompt_text + target_text) ONCE so that
    // CJK multi-char expansion applies to the joined string — do NOT tokenize the
    // two strings separately and concatenate token ids.
    const std::string    joined_text = prompt_text + target_text;
    std::vector<int32_t> token_ids   = tokenize_text(joined_text, false, true);
    if (token_ids.empty()) {
        if (last_error_msg.empty()) {
            fail("text tokenization produced no tokens");
        }
        return {};
    }

    // VAE-encode the prompt audio with the existing reference-audio encoder.
    std::vector<float> prompt_feat = encode_reference_audio(prompt_wav, params.reference_sample_rate);
    if (prompt_feat.empty()) {
        return {};
    }

    VoxCPM2PrefillInputs inputs;
    if (!build_continuation_prefill_inputs(token_ids, prompt_feat, params.append_audio_start, inputs)) {
        return {};
    }

    if (params.seed != 0) {
        rng.seed(params.seed);
    }
    if (!prefill(inputs)) {
        return {};
    }
    decode_loop(params, nullptr);
    if (!last_error_msg.empty()) {
        return {};
    }

    // Head-trim note (Python voxcpm2.py:947-948 / 668-676):
    //   Python pre-seeds pred_feat_seq with the last (streaming_prefix_len - 1)
    //   PROMPT audio patches (voxcpm2.py:1016-1020), decodes the whole sequence,
    //   then trims patch_len*(streaming_prefix_len - 1) leading samples to drop
    //   that regenerated prompt region.
    //   This C++ runtime does NOT pre-seed the output pool: prefill() seeds only
    //   prefix_feat_cond from the last prompt-audio patch (voxcpm2_runtime.cpp
    //   ~930-936) while the device pool starts empty, and the decode loop appends
    //   ONLY generated patches. decode_to_waveform() therefore already produces
    //   exactly the generated region — equivalent to Python's POST-trim output.
    //   So no explicit head-trim is applied here (same as the reference/clone
    //   path, which also never pre-seeds nor trims).
    return decode_to_waveform(params.target_sr);
}

bool VoxCPM2Runtime::decode_streaming_from_ready_state(const VoxCPM2GenerateParams &     params,
                                                       const VoxCPM2AudioChunkCallback & callback) {
    clear_error();
    if (!is_initialized || !state_ready) {
        return fail("streaming decode requires initialized runtime and successful prefill");
    }

    // AudioVAE causal convs need at least this many patches in the pool
    // (max left-pad = 54 frames from the dilation-9 residual units,
    //  patch_size = 4 -> 14 patches; keep margin).
    constexpr size_t kMinStreamPatches = 16;

    size_t emitted_samples = 0;
    bool   sent_final      = false;
    for (int i = 0; i < params.max_steps; ++i) {
        VoxCPM2DecodeStepResult step = decode_step(params);
        if (!step.valid) {
            break;
        }

        const bool is_final = params.stop_on_predictor && i > params.min_steps && step.should_stop;
        const bool pool_ready = dev.pool_count >= static_cast<int>(kMinStreamPatches);

        if (!pool_ready && !is_final) {
            continue;
        }

        std::vector<float> waveform = decode_to_waveform(params.target_sr);
        if (waveform.size() < emitted_samples) {
            return fail("streaming waveform unexpectedly shrank");
        }

        std::vector<float> chunk;
        if (waveform.size() > emitted_samples) {
            chunk.assign(waveform.begin() + static_cast<std::ptrdiff_t>(emitted_samples), waveform.end());
            emitted_samples = waveform.size();
        }

        if (callback && (!chunk.empty() || is_final)) {
            callback(chunk, is_final);
        }
        if (is_final) {
            sent_final = true;
            break;
        }
    }

    if (!last_error_msg.empty()) {
        return false;
    }
    if (callback && !sent_final) {
        callback({}, true);
    }
    return true;
}

bool VoxCPM2Runtime::generate_tokens_streaming(const std::vector<int32_t> &      token_ids,
                                               const VoxCPM2AudioChunkCallback & callback,
                                               const VoxCPM2GenerateParams &     params) {
    clear_error();
    if (params.seed != 0) {
        rng.seed(params.seed);
    }

    std::vector<int32_t> prompt = token_ids;
    if (params.append_audio_start && (prompt.empty() || prompt.back() != kAudioStartToken)) {
        prompt.push_back(kAudioStartToken);
    }
    if (!prefill_tokens(prompt)) {
        return false;
    }
    return decode_streaming_from_ready_state(params, callback);
}

bool VoxCPM2Runtime::generate_streaming(const std::string &               text,
                                        const VoxCPM2AudioChunkCallback & callback,
                                        const VoxCPM2GenerateParams &     params) {
    std::vector<int32_t> token_ids = tokenize_text(text, false, true);
    if (token_ids.empty()) {
        if (last_error_msg.empty()) {
            fail("text tokenization produced no tokens");
        }
        return false;
    }
    return generate_tokens_streaming(token_ids, callback, params);
}

void VoxCPM2Runtime::free() {
    cached_front_half.free_graph();
    dev.free();
    reset_state();
    audio_vae.free();
    stop_predictor.free();
    projections.free();
    loc_dit.free();
    loc_enc.free();
    residual_lm.free();
    fsq.free();
    token_embeddings.free();
    base_lm.free();

    if (backend) {
        ggml_backend_free(backend);
        backend = nullptr;
    }

    is_initialized      = false;
    state_ready         = false;
    tokenizer_available = false;
    cjk_split_map.clear();
    cjk_prefix_single_split_map.clear();
    cjk_token_ids.clear();
    embedding_scale = kDefaultEmbeddingScale;
}
