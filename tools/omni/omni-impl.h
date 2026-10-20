#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "vision.h"
#include "audition.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cinttypes>
#include <fstream>
#include <sstream>
#include <vector>
#include <set>
#include <string>
#include <memory>
#include <unordered_map>

#define KEY_FTYPE               "general.file_type"
#define KEY_NAME                "general.name"
#define KEY_DESCRIPTION         "general.description"
#define KEY_MODEL_TYPE          "general.model_type"
#define KEY_PROJ_TYPE           "clip.projector_type"
#define KEY_HAS_AUDIO_ENC       "clip.has_audio_encoder"
#define KEY_HAS_VISION_ENC      "clip.has_vision_encoder"
#define KEY_USE_GELU            "clip.use_gelu"
#define KEY_USE_SILU            "clip.use_silu"

#define KEY_N_EMBD              "clip.%s.embedding_length"
#define KEY_N_FF                "clip.%s.feed_forward_length"
#define KEY_N_BLOCK             "clip.%s.block_count"
#define KEY_PROJ_DIM            "clip.%s.projection_dim"
#define KEY_N_HEAD              "clip.%s.attention.head_count"
#define KEY_LAYER_NORM_EPS      "clip.%s.attention.layer_norm_epsilon"

// vision-specific
#define KEY_IMAGE_SIZE          "clip.vision.image_size"
#define KEY_PREPROC_IMAGE_SIZE  "clip.vision.preproc_image_size"
#define KEY_PATCH_SIZE          "clip.vision.patch_size"
#define KEY_IMAGE_MEAN          "clip.vision.image_mean"
#define KEY_IMAGE_STD           "clip.vision.image_std"
#define KEY_FEATURE_LAYER       "clip.vision.feature_layer"
#define KEY_PROJ_SCALE_FACTOR   "clip.vision.projector.scale_factor"
#define KEY_SPATIAL_MERGE_SIZE  "clip.vision.spatial_merge_size"

#define KEY_MM_PATCH_MERGE_TYPE   "clip.vision.mm_patch_merge_type"
#define KEY_IMAGE_GRID_PINPOINTS  "clip.vision.image_grid_pinpoints"
#define KEY_IMAGE_CROP_RESOLUTION "clip.vision.image_crop_resolution"
#define KEY_WIN_ATTN_PATTERN      "clip.vision.n_wa_pattern"
#define KEY_WIN_ATTN_LAYER_INDEXES "clip.vision.wa_layer_indexes"
#define KEY_ATTN_WINDOW_SIZE      "clip.vision.window_size"
#define KEY_MINICPMV_VERSION      "clip.minicpmv_version"
#define KEY_MINICPMV_QUERY_NUM    "clip.minicpmv_query_num"

// audio-specific
#define KEY_A_NUM_MEL_BINS      "clip.audio.num_mel_bins"
#define KEY_A_PROJ_STACK_FACTOR "clip.audio.projector.stack_factor"

#define TN_POS_EMBD        "%s.position_embd.weight"
#define TN_CLASS_EMBD      "v.class_embd"
#define TN_PATCH_EMBD      "v.patch_embd.weight"  // not rename tensor with ".0" postfix for backwrad compat
#define TN_PATCH_EMBD_1    "v.patch_embd.weight.1"
#define TN_PATCH_BIAS      "v.patch_embd.bias"
#define TN_ATTN_K          "%s.blk.%d.attn_k.%s"
#define TN_ATTN_Q          "%s.blk.%d.attn_q.%s"
#define TN_ATTN_V          "%s.blk.%d.attn_v.%s"
#define TN_ATTN_OUTPUT     "%s.blk.%d.attn_out.%s"
#define TN_ATTN_K_NORM     "%s.blk.%d.attn_k_norm.%s"
#define TN_ATTN_Q_NORM     "%s.blk.%d.attn_q_norm.%s"
#define TN_FFN_DOWN        "%s.blk.%d.ffn_down.%s"
#define TN_FFN_GATE        "%s.blk.%d.ffn_gate.%s"
#define TN_FFN_UP          "%s.blk.%d.ffn_up.%s"
#define TN_FFN_GATE        "%s.blk.%d.ffn_gate.%s"
#define TN_LN_1            "%s.blk.%d.ln1.%s" // layer norm
#define TN_LN_2            "%s.blk.%d.ln2.%s" // layer norm
#define TN_LS_1            "%s.blk.%d.ls1.%s" // layer scale
#define TN_LS_2            "%s.blk.%d.ls2.%s" // layer scale
#define TN_LN_PRE          "%s.pre_ln.%s"
#define TN_LN_POST         "%s.post_ln.%s"
#define TN_LLAVA_PROJ      "mm.%d.%s"
#define TN_MM_UP           "mm.up.%s"
#define TN_MM_DOWN         "mm.down.%s"
#define TN_MVLM_PROJ_MLP   "mm.model.mlp.%d.%s"
#define TN_MVLM_PROJ_BLOCK "mm.model.mb_block.%d.block.%d.%s"
#define TN_MVLM_PROJ_PEG   "mm.model.peg.%d.%s"
#define TN_IMAGE_NEWLINE   "model.image_newline"
#define TN_MM_INP_NORM     "mm.input_norm.weight"
#define TN_MM_INP_NORM_B   "mm.input_norm.bias"
#define TN_MM_INP_PROJ     "mm.input_projection.weight" // gemma3
#define TN_MM_SOFT_EMB_N   "mm.soft_emb_norm.weight"    // gemma3
#define TN_MM_PROJECTOR    "mm.model.fc.weight"         // idefics3
#define TN_MM_PATCH_MERGER "mm.patch_merger.weight"     // mistral small 3.1
#define TN_TOK_IMG_BREAK   "v.token_embd.img_break"     // pixtral
#define TN_TOK_GLM_BOI     "adapter.boi"                // glm-edge (these embeddings are not in text model)
#define TN_TOK_GLM_EOI     "adapter.eoi"                // glm-edge (these embeddings are not in text model)

// mimicpmv
#define TN_MINICPMV_POS_EMBD_K "resampler.pos_embed_k"
#define TN_MINICPMV_QUERY      "resampler.query"
#define TN_MINICPMV_PROJ       "resampler.proj.weight"
#define TN_MINICPMV_KV_PROJ    "resampler.kv.weight"
#define TN_MINICPMV_ATTN       "resampler.attn.%s.%s"
#define TN_MINICPMV_LN         "resampler.ln_%s.%s"

// MiniCPM-o 4.6 ViT merger (ported from MiniCPM-V 4.6 vision tower)
#define TN_VIT_MERGER_LN1      "v.vit_merger.ln1.%s"
#define TN_VIT_MERGER_ATTN_Q   "v.vit_merger.attn_q.%s"
#define TN_VIT_MERGER_ATTN_K   "v.vit_merger.attn_k.%s"
#define TN_VIT_MERGER_ATTN_V   "v.vit_merger.attn_v.%s"
#define TN_VIT_MERGER_ATTN_O   "v.vit_merger.attn_out.%s"
#define TN_VIT_MERGER_DS_LN    "v.vit_merger.ds_ln.%s"
#define TN_VIT_MERGER_DS_UP    "v.vit_merger.ds_ffn_up.%s"
#define TN_VIT_MERGER_DS_DOWN  "v.vit_merger.ds_ffn_down.%s"

#define TN_GLM_ADAPER_CONV      "adapter.conv.%s"
#define TN_GLM_ADAPTER_LINEAR   "adapter.linear.linear.%s"
#define TN_GLM_ADAPTER_NORM_1   "adapter.linear.norm1.%s"
#define TN_GLM_ADAPTER_D_H_2_4H "adapter.linear.dense_h_to_4h.%s"
#define TN_GLM_ADAPTER_GATE     "adapter.linear.gate.%s"
#define TN_GLM_ADAPTER_D_4H_2_H "adapter.linear.dense_4h_to_h.%s"

// align x to upper multiple of n
#define VISION_ALIGN(x, n) ((((x) + (n) - 1) / (n)) * (n))

enum omni_model_type {
    MiniCPM_o,
    MiniCPM_o_4_6,
    OMNI_MODEL_TYPE_UNKNOWN,
};

static std::map<omni_model_type, std::string> OMNI_MODEL_TYPE_NAMES = {
    { MiniCPM_o,     "MiniCPM-o" },
    { MiniCPM_o_4_6, "MiniCPM-o-4_6" },
};

static omni_model_type omni_model_type_from_string(const std::string & str) {
    for (const auto & pair : OMNI_MODEL_TYPE_NAMES) {
        if (pair.second == str) {
            return pair.first;
        }
    }
    return OMNI_MODEL_TYPE_UNKNOWN;
}

//
// logging
//
static void omni_log_callback_default(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    fputs(text, stderr);
    fflush(stderr);
}

struct omni_logger_state {
    ggml_log_level verbosity_thold;
    ggml_log_callback log_callback;
    void * log_callback_user_data;
};

extern struct omni_logger_state g_logger_state;

static void omni_log_internal_v(enum ggml_log_level level, const char * format, va_list args) {
    if (format == NULL) {
        return;
    }
    va_list args_copy;
    va_copy(args_copy, args);
    char buffer[128];
    int len = vsnprintf(buffer, 128, format, args);
    if (len < 128) {
        g_logger_state.log_callback(level, buffer, g_logger_state.log_callback_user_data);
    } else {
        char * buffer2 = (char *) calloc(len + 1, sizeof(char));
        vsnprintf(buffer2, len + 1, format, args_copy);
        buffer2[len] = 0;
        g_logger_state.log_callback(level, buffer2, g_logger_state.log_callback_user_data);
        free(buffer2);
    }
    va_end(args_copy);
}

static void omni_log_internal(enum ggml_log_level level, const char * format, ...) {
    va_list args;
    va_start(args, format);
    omni_log_internal_v(level, format, args);
    va_end(args);
}

#define LOG_TMPL(level, ...) \
    do { \
        if ((level) >= g_logger_state.verbosity_thold) { \
            omni_log_internal((level), __VA_ARGS__); \
        } \
    } while (0)
#define LOG_INF(...) LOG_TMPL(GGML_LOG_LEVEL_INFO,  __VA_ARGS__)
#define LOG_WRN(...) LOG_TMPL(GGML_LOG_LEVEL_WARN,  __VA_ARGS__)
#define LOG_ERR(...) LOG_TMPL(GGML_LOG_LEVEL_ERROR, __VA_ARGS__)
#define LOG_DBG(...) LOG_TMPL(GGML_LOG_LEVEL_DEBUG, __VA_ARGS__)
#define LOG_CNT(...) LOG_TMPL(GGML_LOG_LEVEL_CONT,  __VA_ARGS__)


//
// common utils
//

static std::string string_format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX); // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), buf.size());
}





//
// weight buffer type selection
//
// Each weight gets the first buffer type of its device that the device accepts for every op that
// reads the weight. The ops come from a real encoder graph, so the check uses the same shapes and
// the same supports_op call that the scheduler uses at run time.
//

// Buffer types of the device behind `backend`: the default type first, then the extra types from
// the public "ggml_backend_dev_get_extra_bufts" entry point. This is the order of
// make_gpu_buft_list() in src/llama-model.cpp.
static inline std::vector<ggml_backend_buffer_type_t> omni_weight_buft_candidates(ggml_backend_t backend) {
    std::vector<ggml_backend_buffer_type_t> res;
    res.push_back(ggml_backend_get_default_buffer_type(backend));

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        if (get_extra_bufts) {
            for (ggml_backend_buffer_type_t * p = get_extra_bufts(dev); p && *p; ++p) {
                if (*p != res[0] && ggml_backend_dev_supports_buft(dev, *p)) {
                    res.push_back(*p);
                }
            }
        }
    }
    return res;
}

// Returns one buffer type for each entry of `weights`. `gf` must be built from the same model
// before the weights are allocated.
//  - The candidates are tried in order. The first one that the device accepts for all consumer ops
//    of the weight is used.
//  - Extra types are tried only when every consumer is a matrix multiply that reads the weight
//    directly as src[0]. A weight with any other consumer (for example GET_ROWS on a position
//    table) keeps the default type.
//  - When no candidate is accepted, the weight keeps the default type. The scheduler then runs the
//    consumer on the CPU, as before this change.
//  - Without extra types, all weights keep the default type.
static inline std::vector<ggml_backend_buffer_type_t> omni_select_weight_bufts(
        ggml_backend_t backend, ggml_cgraph * gf, const std::vector<ggml_tensor *> & weights) {
    const std::vector<ggml_backend_buffer_type_t> cands = omni_weight_buft_candidates(backend);
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);

    std::vector<ggml_backend_buffer_type_t> res(weights.size(), cands[0]);
    if (dev == nullptr || cands.size() < 2) {
        return res;
    }

    std::unordered_map<const ggml_tensor *, size_t> index;
    for (size_t k = 0; k < weights.size(); ++k) {
        index[weights[k]] = k;
    }

    std::vector<std::vector<ggml_tensor *>> consumers(weights.size()); // ops that read the weight
    std::vector<std::vector<ggml_tensor *>> views(weights.size());     // graph nodes that alias the weight
    std::vector<bool> matmul_only(weights.size(), true);

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->view_src != nullptr) {
            auto it = index.find(node->view_src);
            if (it != index.end()) {
                views[it->second].push_back(node);
                continue;
            }
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (src == nullptr) {
                continue;
            }
            auto it = index.find(src->view_src ? src->view_src : src);
            if (it == index.end()) {
                continue;
            }
            const size_t k = it->second;
            if (consumers[k].empty() || consumers[k].back() != node) {
                consumers[k].push_back(node);
            }
            const bool is_matmul = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID;
            if (!is_matmul || j != 0 || src != weights[k]) {
                matmul_only[k] = false;
            }
        }
    }

    for (size_t k = 0; k < weights.size(); ++k) {
        ggml_tensor * w = weights[k];
        if (consumers[k].empty()) {
            continue;
        }
        for (size_t c = 0; c < cands.size(); ++c) {
            if (c > 0 && !matmul_only[k]) {
                break;
            }
            // a zero-size buffer of the candidate type lets supports_op see the buffer type
            GGML_ASSERT(w->buffer == nullptr);
            ggml_backend_buffer_t probe = ggml_backend_buft_alloc_buffer(cands[c], 0);
            std::vector<ggml_backend_buffer_t> view_bufs;
            w->buffer = probe;
            for (ggml_tensor * v : views[k]) {
                view_bufs.push_back(v->buffer);
                v->buffer = probe;
            }

            bool ok = true;
            for (ggml_tensor * node : consumers[k]) {
                if (!ggml_backend_dev_supports_op(dev, node)) {
                    ok = false;
                    break;
                }
            }

            for (size_t i = 0; i < views[k].size(); ++i) {
                views[k][i]->buffer = view_bufs[i];
            }
            w->buffer = nullptr;
            ggml_backend_buffer_free(probe);

            if (ok) {
                res[k] = cands[c];
                break;
            }
        }
    }
    return res;
}

// Prints how many weights and bytes each buffer type got.
static inline void omni_log_weight_bufts(const char * tag,
        const std::vector<ggml_tensor *> & weights, const std::vector<ggml_backend_buffer_type_t> & bufts) {
    std::vector<ggml_backend_buffer_type_t> order;
    std::unordered_map<ggml_backend_buffer_type_t, std::pair<int, size_t>> stats;
    for (size_t k = 0; k < weights.size(); ++k) {
        if (stats.find(bufts[k]) == stats.end()) {
            order.push_back(bufts[k]);
        }
        auto & s = stats[bufts[k]];
        s.first  += 1;
        s.second += ggml_nbytes(weights[k]);
        LOG_DBG("%s: weight %-48s %-6s -> %s\n", tag, weights[k]->name,
                ggml_type_name(weights[k]->type), ggml_backend_buft_name(bufts[k]));
    }
    for (ggml_backend_buffer_type_t b : order) {
        LOG_INF("%s: weight buffer type %-16s: %4d tensors, %9.2f MiB\n", tag,
                ggml_backend_buft_name(b), stats[b].first, stats[b].second / 1024.0 / 1024.0);
    }
}

// Allocates all tensors of `ctx`. The weights whose selected type is not `buft_default` go first
// into buffers of their own type. All other tensors of `ctx` then go into `buft_default` through
// ggml_backend_alloc_ctx_tensors_from_buft(), as before this change.
// The new buffers are appended to `out_bufs`. Returns false on failure.
static inline bool omni_alloc_weights(ggml_context * ctx,
        const std::vector<ggml_tensor *> & weights, const std::vector<ggml_backend_buffer_type_t> & bufts,
        ggml_backend_buffer_type_t buft_default, std::vector<ggml_backend_buffer_ptr> & out_bufs) {
    std::vector<ggml_backend_buffer_type_t> order;
    std::unordered_map<ggml_backend_buffer_type_t, std::vector<ggml_tensor *>> groups;
    for (size_t k = 0; k < weights.size(); ++k) {
        if (bufts[k] == buft_default || ggml_nbytes(weights[k]) == 0) {
            continue;
        }
        if (groups.find(bufts[k]) == groups.end()) {
            order.push_back(bufts[k]);
        }
        groups[bufts[k]].push_back(weights[k]);
    }

    for (ggml_backend_buffer_type_t b : order) {
        const std::vector<ggml_tensor *> & ts = groups[b];
        const size_t align    = ggml_backend_buft_get_alignment(b);
        const size_t max_size = ggml_backend_buft_get_max_size(b);
        size_t first = 0;
        while (first < ts.size()) {
            // same split rule as ggml_backend_alloc_ctx_tensors_from_buft(): respect the max buffer size
            size_t size = 0;
            size_t last = first;
            for (; last < ts.size(); ++last) {
                const size_t t_size = GGML_PAD(ggml_backend_buft_get_alloc_size(b, ts[last]), align);
                if (size > 0 && size + t_size > max_size) {
                    break;
                }
                size += t_size;
            }
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(b, size);
            if (buf == nullptr) {
                LOG_ERR("%s: failed to allocate %s buffer of %zu bytes\n", __func__, ggml_backend_buft_name(b), size);
                return false;
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            out_bufs.emplace_back(buf);
            ggml_tallocr talloc = ggml_tallocr_new(buf);
            for (size_t i = first; i < last; ++i) {
                if (ggml_tallocr_alloc(&talloc, ts[i]) != GGML_STATUS_SUCCESS) {
                    LOG_ERR("%s: failed to place tensor %s in %s buffer\n", __func__, ts[i]->name, ggml_backend_buft_name(b));
                    return false;
                }
            }
            first = last;
        }
    }

    ggml_backend_buffer_t rest = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft_default);
    if (rest != nullptr) {
        ggml_backend_buffer_set_usage(rest, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        out_bufs.emplace_back(rest);
        return true;
    }
    // NULL is also returned when no tensor is left; fail only if a tensor has no memory
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data == nullptr && t->view_src == nullptr && ggml_nbytes(t) > 0) {
            LOG_ERR("%s: failed to allocate %s buffer\n", __func__, ggml_backend_buft_name(buft_default));
            return false;
        }
    }
    return true;
}

// Writes the F32 tensor data `data` (shape of `t`) to <dir>/<tag>_<seq>_<ne0>x<ne1>x<ne2>.f32,
// where <dir> is the value of the environment variable `env_dir`. Does nothing when the variable
// is not set, so it is off by default.
static inline void omni_dump_output_f32(const char * env_dir, const char * tag, const float * data, const ggml_tensor * t) {
    const char * dir = std::getenv(env_dir);
    if (dir == nullptr || dir[0] == '\0') {
        return;
    }
    if (t->type != GGML_TYPE_F32) {
        LOG_WRN("%s: %s output is %s, not f32, skip dump\n", __func__, tag, ggml_type_name(t->type));
        return;
    }
    static std::atomic<int> seq{0};
    const int id = seq.fetch_add(1);
    const std::string path = string_format("%s/%s_%06d_%" PRId64 "x%" PRId64 "x%" PRId64 ".f32",
                                           dir, tag, id, t->ne[0], t->ne[1], t->ne[2]);
    FILE * f = fopen(path.c_str(), "wb");
    if (f == nullptr) {
        LOG_WRN("%s: cannot open %s\n", __func__, path.c_str());
        return;
    }
    const size_t n = (size_t) ggml_nelements(t);
    const size_t n_written = fwrite(data, sizeof(float), n, f);
    fclose(f);
    if (n_written != n) {
        LOG_WRN("%s: short write to %s (%zu of %zu floats)\n", __func__, path.c_str(), n_written, n);
        return;
    }
    LOG_INF("%s: wrote %s\n", __func__, path.c_str());
}
