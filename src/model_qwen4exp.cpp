#include "model_qwen4exp.hpp"

#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace qwen4m4 {

namespace {

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float softplus_f32(float x) {
    return x > 20.0f ? x : std::log1pf(std::exp(x));
}

inline void rms_norm(const float* x, const float* w, float* y, int n, float eps) {
    float32x4_t sum4 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        sum4 = vfmaq_f32(sum4, v, v);
    }
    float ss = vaddvq_f32(sum4);
    for (; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vx = vld1q_f32(x + i);
        const float32x4_t vw = vld1q_f32(w + i);
        vst1q_f32(y + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
    }
    for (; i < n; ++i) y[i] = x[i] * inv * w[i];
}

// Per-stream grouped RMSNorm: reduces each stream [n_embd] independently with gamma [n_embd, hc]
inline void grouped_rms_norm(const float* x, const float* w, float* y, int n_embd, int hc, float eps) {
    for (int c = 0; c < hc; ++c) {
        const int off = c * n_embd;
        rms_norm(x + off, w + off, y + off, n_embd, eps);
    }
}

// Exact GGML L2 norm: x / sqrt(sum(x^2) + eps)
inline void l2_norm_vec(float* x, int n, float eps) {
    float32x4_t sum4 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        sum4 = vfmaq_f32(sum4, v, v);
    }
    float ss = vaddvq_f32(sum4);
    for (; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss + eps);
    const float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    for (; i < n; ++i) x[i] *= inv;
}

inline void apply_partial_neox_rope(float* vec, int n_heads, int head_dim, int n_rot, int32_t pos, float freq_base) {
    const int half = n_rot / 2;
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
    float cos_tab[64], sin_tab[64];
    float freq = 1.0f;
    for (int ic = 0; ic < half; ++ic) {
        const float theta = static_cast<float>(pos) * freq;
        cos_tab[ic] = std::cos(theta);
        sin_tab[ic] = std::sin(theta);
        freq *= theta_scale;
    }
    for (int h = 0; h < n_heads; ++h) {
        float* vh = vec + h * head_dim;
        for (int ic = 0; ic < half; ++ic) {
            const float x0 = vh[ic];
            const float x1 = vh[ic + half];
            const float c = cos_tab[ic];
            const float s = sin_tab[ic];
            vh[ic]        = x0 * c - x1 * s;
            vh[ic + half] = x0 * s + x1 * c;
        }
    }
}

// Vectorized sigmoid via Accelerate vvexpf: out[i] = 1 / (1 + exp(-x[i]))
inline void vec_sigmoid_f32(const float* x, float* out, float* scratch, int n) {
    const float32x4_t vneg = vdupq_n_f32(-1.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(scratch + i, vmulq_f32(vld1q_f32(x + i), vneg));
    for (; i < n; ++i) scratch[i] = -x[i];
    vec_exp_f32(scratch, scratch, n);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t denom = vaddq_f32(vone, vld1q_f32(scratch + i));
        vst1q_f32(out + i, vdivq_f32(vone, denom));
    }
    for (; i < n; ++i) out[i] = 1.0f / (1.0f + scratch[i]);
}

// Vectorized SiLU via Accelerate vvexpf: out[i] = x[i] / (1 + exp(-x[i]))
inline void vec_silu_f32(const float* x, float* out, float* scratch, int n) {
    const float32x4_t vneg = vdupq_n_f32(-1.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(scratch + i, vmulq_f32(vld1q_f32(x + i), vneg));
    for (; i < n; ++i) scratch[i] = -x[i];
    vec_exp_f32(scratch, scratch, n);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t denom = vaddq_f32(vone, vld1q_f32(scratch + i));
        vst1q_f32(out + i, vdivq_f32(vld1q_f32(x + i), denom));
    }
    for (; i < n; ++i) out[i] = x[i] / (1.0f + scratch[i]);
}

} // namespace

void Qwen4State::init(const ModelParams& p, int32_t init_kv_cap, int32_t max_ctx_in) {
    max_ctx   = max_ctx_in;
    n_head_kv = static_cast<int32_t>(p.n_head_kv);
    head_dim  = static_cast<int32_t>(p.n_embd_head_k);
    idx_dim   = static_cast<int32_t>(p.indexer_head_dim);
    hc_dim    = static_cast<int32_t>(p.hc_mult * p.n_embd);

    uint32_t n_ssm = 0, n_attn = 0, max_kpool = 4;
    for (uint32_t il = 0; il < p.n_layer; ++il) {
        if (p.is_recurrent(il)) ++n_ssm;
        else {
            ++n_attn;
            if (p.compress_ratio(il) > 0) max_kpool = p.compress_ratio(il);
        }
    }
    kpool = static_cast<int32_t>(max_kpool);

    const uint32_t key_dim   = p.ssm_d_state * p.ssm_n_group;
    const uint32_t value_dim = p.ssm_d_state * p.ssm_dt_rank;
    const size_t conv_elems  = static_cast<size_t>(p.ssm_d_conv - 1) * (key_dim * 2 + value_dim);
    const size_t ssm_elems   = static_cast<size_t>(p.ssm_dt_rank) * p.ssm_d_state * p.ssm_d_state;
    delta.resize(n_ssm);
    for (auto& d : delta) {
        d.conv_state.assign(conv_elems, 0.0f);
        d.ssm_state.assign(ssm_elems, 0.0f);
    }

    ple_hist = static_cast<int32_t>((p.ple_conv_kernel - 1) * p.ple_ngram_size);
    ple_conv_state.assign(static_cast<size_t>(ple_hist) * hc_dim, 0.0f);

    kv.resize(n_attn);
    const int32_t cap = std::min(init_kv_cap, max_ctx);
    const size_t kv_elems = static_cast<size_t>(n_head_kv) * head_dim;
    for (auto& kvc : kv) {
        kvc.capacity = cap;
        kvc.k_cache.resize(static_cast<size_t>(cap) * kv_elems);
        kvc.v_cache.resize(static_cast<size_t>(cap) * kv_elems);
        kvc.idx_k_raw.resize(static_cast<size_t>(cap) * idx_dim);
        kvc.idx_k_pool.resize(static_cast<size_t>(cap / kpool + 1) * idx_dim);
    }

    n_past = 0;
    cached_tokens.clear();
    checkpoints.clear();
}

void Qwen4State::reset() {
    for (auto& d : delta) {
        std::fill(d.conv_state.begin(), d.conv_state.end(), 0.0f);
        std::fill(d.ssm_state.begin(), d.ssm_state.end(), 0.0f);
    }
    std::fill(ple_conv_state.begin(), ple_conv_state.end(), 0.0f);
    n_past = 0;
    cached_tokens.clear();
    checkpoints.clear();
}

void Qwen4State::ensure_kv_capacity(int32_t needed_len) {
    if (kv.empty() || needed_len <= kv[0].capacity) return;
    int32_t new_cap = kv[0].capacity;
    while (new_cap < needed_len) {
        new_cap = std::min(max_ctx, new_cap * 2);
        if (new_cap == kv[0].capacity) break;
    }
    if (new_cap < needed_len) new_cap = needed_len;
    const size_t kv_elems = static_cast<size_t>(n_head_kv) * head_dim;
    for (auto& kvc : kv) {
        kvc.k_cache.resize(static_cast<size_t>(new_cap) * kv_elems);
        kvc.v_cache.resize(static_cast<size_t>(new_cap) * kv_elems);
        kvc.idx_k_raw.resize(static_cast<size_t>(new_cap) * idx_dim);
        kvc.idx_k_pool.resize(static_cast<size_t>(new_cap / kpool + 1) * idx_dim);
        kvc.capacity = new_cap;
    }
}

void Qwen4State::save_checkpoint(const std::vector<int32_t>& prompt_tokens) {
    if (max_checkpoints <= 0 || n_past <= 0) return;
    for (const auto& ck : checkpoints) {
        if (ck.n_past == n_past && ck.tokens == prompt_tokens) return;
    }
    CheckpointSnapshot snap;
    snap.n_past = n_past;
    snap.tokens = prompt_tokens;
    snap.delta_states = delta;
    snap.ple_conv_state = ple_conv_state;
    if (static_cast<int32_t>(checkpoints.size()) >= max_checkpoints) {
        checkpoints.erase(checkpoints.begin());
    }
    checkpoints.push_back(std::move(snap));
}

int32_t Qwen4State::match_prefix_and_restore(const std::vector<int32_t>& prompt_tokens) {
    if (n_past == 0 || prompt_tokens.empty()) {
        reset();
        return 0;
    }

    int32_t cur_lcp = 0;
    const int32_t cur_lim = std::min(static_cast<int32_t>(prompt_tokens.size()),
                                     static_cast<int32_t>(cached_tokens.size()));
    while (cur_lcp < cur_lim && prompt_tokens[cur_lcp] == cached_tokens[cur_lcp]) ++cur_lcp;
    if (cur_lcp == n_past && cur_lcp < static_cast<int32_t>(prompt_tokens.size())) {
        return cur_lcp;
    }
    if (cur_lcp == n_past && cur_lcp == static_cast<int32_t>(prompt_tokens.size()) && cur_lcp > 0) {
        cur_lcp -= 1; // re-evaluate final token for logits
    }

    int best_idx = -1;
    int32_t best_match = 0;
    for (int i = static_cast<int>(checkpoints.size()) - 1; i >= 0; --i) {
        const auto& ck = checkpoints[i];
        int32_t lcp = 0;
        const int32_t lim = std::min(static_cast<int32_t>(prompt_tokens.size()),
                                     static_cast<int32_t>(ck.tokens.size()));
        while (lcp < lim && prompt_tokens[lcp] == ck.tokens[lcp]) ++lcp;
        if (lcp == ck.n_past) {
            if (lcp == static_cast<int32_t>(prompt_tokens.size()) && lcp > 0) continue;
            if (lcp > best_match) {
                best_match = lcp;
                best_idx = i;
            }
        }
    }

    if (best_idx >= 0) {
        const auto& ck = checkpoints[best_idx];
        delta = ck.delta_states;
        ple_conv_state = ck.ple_conv_state;
        n_past = ck.n_past;
        cached_tokens = ck.tokens;
        return best_match;
    }

    reset();
    return 0;
}

bool Qwen4ExpModel::init(const GGUFFile& gguf, bool enable_prefetch) {
    gguf_ = &gguf;
    const auto& p = gguf.params();

    token_embd_           = &gguf.require("token_embd.weight");
    per_layer_token_embd_ = gguf.find("per_layer_token_embd.weight");
    output_hc_norm_       = &gguf.require("output_hc_norm.weight");
    output_hc_down_       = &gguf.require("output_hc_down.weight");
    output_hc_up_         = &gguf.require("output_hc_up.weight");
    output_               = gguf.find("output.weight") ? gguf.find("output.weight") : token_embd_;

    layers_.resize(p.n_layer);
    layer_sub_idx_.resize(p.n_layer);
    int ssm_idx = 0, attn_idx = 0;

    for (uint32_t il = 0; il < p.n_layer; ++il) {
        auto& lw = layers_[il];
        const std::string pre = "blk." + std::to_string(il) + ".";
        lw.is_recurrent   = p.is_recurrent(il);
        lw.has_ple        = p.is_ple(il);
        lw.compress_ratio = p.compress_ratio(il);

        lw.hc_attn_norm        = &gguf.require(pre + "hc_attn_norm.weight");
        lw.hc_attn_down_inject = gguf.find(pre + "hc_attn_down_inject.weight");
        if (!lw.hc_attn_down_inject) {
            lw.hc_attn_down   = &gguf.require(pre + "hc_attn_down.weight");
            lw.hc_attn_inject = &gguf.require(pre + "hc_attn_inject.weight");
        }
        lw.hc_attn_up          = &gguf.require(pre + "hc_attn_up.weight");

        lw.hc_ffn_norm         = &gguf.require(pre + "hc_ffn_norm.weight");
        lw.hc_ffn_down_inject  = gguf.find(pre + "hc_ffn_down_inject.weight");
        if (!lw.hc_ffn_down_inject) {
            lw.hc_ffn_down    = &gguf.require(pre + "hc_ffn_down.weight");
            lw.hc_ffn_inject  = &gguf.require(pre + "hc_ffn_inject.weight");
        }
        lw.hc_ffn_up           = &gguf.require(pre + "hc_ffn_up.weight");

        if (lw.has_ple) {
            lw.ple_key        = &gguf.require(pre + "ple_key.weight");
            lw.ple_value      = &gguf.require(pre + "ple_value.weight");
            lw.ple_norm_key   = &gguf.require(pre + "ple_norm_key.weight");
            lw.ple_norm_query = &gguf.require(pre + "ple_norm_query.weight");
            lw.ple_norm_conv  = &gguf.require(pre + "ple_norm_conv.weight");
            lw.ple_conv1d     = &gguf.require(pre + "ple_conv1d.weight");
        }

        if (lw.is_recurrent) {
            layer_sub_idx_[il] = ssm_idx++;
            lw.attn_qkv_gate = gguf.find(pre + "attn_qkv_gate.weight");
            if (!lw.attn_qkv_gate) {
                lw.attn_qkv  = &gguf.require(pre + "attn_qkv.weight");
                lw.attn_gate = &gguf.require(pre + "attn_gate.weight");
            }
            lw.ssm_beta_alpha = gguf.find(pre + "ssm_beta_alpha.weight");
            if (!lw.ssm_beta_alpha) {
                lw.ssm_beta  = &gguf.require(pre + "ssm_beta.weight");
                lw.ssm_alpha = &gguf.require(pre + "ssm_alpha.weight");
            }
            lw.ssm_conv1d  = &gguf.require(pre + "ssm_conv1d.weight");
            lw.ssm_dt_bias = &gguf.require(pre + "ssm_dt.bias");
            lw.ssm_a       = &gguf.require(pre + "ssm_a");
            lw.ssm_norm    = &gguf.require(pre + "ssm_norm.weight");
            lw.ssm_out     = &gguf.require(pre + "ssm_out.weight");
        } else {
            layer_sub_idx_[il] = attn_idx++;
            lw.attn_q      = &gguf.require(pre + "attn_q.weight");
            lw.attn_k      = &gguf.require(pre + "attn_k.weight");
            lw.attn_v      = &gguf.require(pre + "attn_v.weight");
            lw.attn_q_norm = &gguf.require(pre + "attn_q_norm.weight");
            lw.attn_k_norm = &gguf.require(pre + "attn_k_norm.weight");
            lw.attn_output = &gguf.require(pre + "attn_output.weight");
            lw.index_q_proj = gguf.find(pre + "indexer.q_proj.weight");
            lw.index_k_proj = gguf.find(pre + "indexer.k_proj.weight");
            lw.index_q_norm = gguf.find(pre + "indexer.q_norm.weight");
            lw.index_k_norm = gguf.find(pre + "indexer.k_norm.weight");
        }

        lw.ffn_gate_inp       = &gguf.require(pre + "ffn_gate_inp.weight");
        lw.ffn_gate_exps      = &gguf.require(pre + "ffn_gate_exps.weight");
        lw.ffn_up_exps        = &gguf.require(pre + "ffn_up_exps.weight");
        lw.ffn_down_exps      = &gguf.require(pre + "ffn_down_exps.weight");
        lw.ffn_gate_inp_shexp = &gguf.require(pre + "ffn_gate_inp_shexp.weight");
        lw.ffn_gate_shexp     = &gguf.require(pre + "ffn_gate_shexp.weight");
        lw.ffn_up_shexp       = &gguf.require(pre + "ffn_up_shexp.weight");
        lw.ffn_down_shexp     = &gguf.require(pre + "ffn_down_shexp.weight");
    }

    if (enable_prefetch) prefetcher_.start(2);
    return true;
}

void Qwen4ExpModel::compute_ple_row_indices(const Qwen4State& state, const int32_t* tokens, int32_t n_tokens) {
    const auto& p = gguf_->params();
    const int n_gram   = static_cast<int>(p.ple_ngram_size);
    const int per_gram = static_cast<int>(p.ple_heads_per_ngram);
    const int n_heads  = (n_gram - 1) * per_gram; // 16
    const int32_t eos  = p.ple_eos_token_id;
    const size_t n_prev_cached = state.cached_tokens.size();

    ple_row_idx_.resize(static_cast<size_t>(n_tokens) * n_heads);
    for (int32_t i = 0; i < n_tokens; ++i) {
        int32_t ctx[8];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut) {
                const int32_t rel = i - s;
                if (rel >= 0) {
                    t = tokens[rel];
                } else {
                    const ptrdiff_t hist_idx = static_cast<ptrdiff_t>(n_prev_cached) + rel;
                    if (hist_idx >= 0) t = state.cached_tokens[static_cast<size_t>(hist_idx)];
                }
            }
            cut = cut || (t < 0) || (t == eos);
            ctx[s] = cut ? eos : t;
        }

        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * p.ple_layer_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * p.ple_layer_multipliers[j];
            }
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h_i = base + g;
                ple_row_idx_[static_cast<size_t>(i) * n_heads + h_i] =
                    (mixed % p.ple_head_vocab_sizes[h_i]) + p.ple_head_offsets[h_i];
            }
        }
    }
}

void Qwen4ExpModel::run_hc_mix(M4ThreadPool& pool,
                                const TensorInfo* w_norm,
                                const TensorInfo* w_down_inject,
                                const TensorInfo* w_down,
                                const TensorInfo* w_inject,
                                const TensorInfo* w_up,
                                const float* res_hc,
                                int32_t n_tokens,
                                float* out_mixed,
                                float* out_inject) {
    const auto& p = gguf_->params();
    const int n_embd = static_cast<int>(p.n_embd);
    const int hc     = static_cast<int>(p.hc_mult);
    const int hc_dim = hc * n_embd; // 8192
    const int hc_lr  = static_cast<int>(p.hc_low_rank); // 256
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float* norm_w = static_cast<const float*>(w_norm->data);

    hc_normed_.resize(static_cast<size_t>(n_tokens) * hc_dim);
    if (n_tokens == 1) {
        grouped_rms_norm(res_hc, norm_w, hc_normed_.data(), n_embd, hc, p.rms_eps);
    } else {
        pool.parallel_for(n_tokens, 4, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                grouped_rms_norm(res_hc + t * hc_dim, norm_w, hc_normed_.data() + t * hc_dim, n_embd, hc, p.rms_eps);
            }
        });
    }

    hc_lo_.resize(static_cast<size_t>(n_tokens) * hc_lr);
    auto needs_q8 = [](const TensorInfo* w) {
        return w && w->type != TensorType::BF16 && w->type != TensorType::F32;
    };
    const bool q8_hc_in = needs_q8(w_down_inject) || needs_q8(w_down) || needs_q8(w_inject);
    if (q8_hc_in) {
        x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (hc_dim / QK_K));
        for (int32_t t = 0; t < n_tokens; ++t) {
            quantize_row_q8_K(hc_normed_.data() + t * hc_dim, x_q8_buf_.data() + t * (hc_dim / QK_K), hc_dim);
        }
    }
    const BlockQ8_K* hc_in_q8 = q8_hc_in ? x_q8_buf_.data() : nullptr;

    if (w_down_inject) {
        const int n_out = static_cast<int>(w_down_inject->dims[1]); // 260
        hc_lo_inject_.resize(static_cast<size_t>(n_tokens) * n_out);
        matmul_quant(pool, *w_down_inject, hc_normed_.data(), hc_in_q8, hc_lo_inject_.data(), n_tokens, scratch_gemm_);
        hc_exp_tmp_.resize(static_cast<size_t>(n_tokens) * hc_lr);
        for (int32_t t = 0; t < n_tokens; ++t) {
            const float* src = hc_lo_inject_.data() + t * n_out;
            float* dst_lo = hc_lo_.data() + t * hc_lr;
            for (int i = 0; i < hc_lr; ++i) dst_lo[i] = src[i] * inv_hc;
            if (out_inject) {
                for (int c = 0; c < hc; ++c) out_inject[t * hc + c] = src[hc_lr + c] * inv_hc;
            }
        }
        vec_silu_f32(hc_lo_.data(), hc_lo_.data(), hc_exp_tmp_.data(), n_tokens * hc_lr);
    } else {
        matmul_quant(pool, *w_down, hc_normed_.data(), hc_in_q8, hc_lo_.data(), n_tokens, scratch_gemm_);
        hc_exp_tmp_.resize(static_cast<size_t>(n_tokens) * hc_lr);
        for (int32_t i = 0; i < n_tokens * hc_lr; ++i) hc_lo_[i] *= inv_hc;
        vec_silu_f32(hc_lo_.data(), hc_lo_.data(), hc_exp_tmp_.data(), n_tokens * hc_lr);
        if (out_inject && w_inject) {
            matmul_quant(pool, *w_inject, hc_normed_.data(), hc_in_q8, out_inject, n_tokens, scratch_gemm_);
            for (int32_t i = 0; i < n_tokens * hc; ++i) out_inject[i] *= inv_hc;
        }
    }

    const bool q8_hc_up = needs_q8(w_up);
    if (q8_hc_up) {
        x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (hc_lr / QK_K));
        for (int32_t t = 0; t < n_tokens; ++t) {
            quantize_row_q8_K(hc_lo_.data() + t * hc_lr, x_q8_buf_.data() + t * (hc_lr / QK_K), hc_lr);
        }
    }
    hc_gate_.resize(static_cast<size_t>(n_tokens) * hc_dim);
    matmul_quant(pool, *w_up, hc_lo_.data(), q8_hc_up ? x_q8_buf_.data() : nullptr, hc_gate_.data(), n_tokens, scratch_gemm_);

    hc_exp_tmp_.resize(static_cast<size_t>(n_tokens) * hc_dim);
    if (n_tokens == 1) {
        vec_sigmoid_f32(hc_gate_.data(), hc_gate_.data(), hc_exp_tmp_.data(), hc_dim);
        const float* xn = hc_normed_.data();
        const float* g  = hc_gate_.data();
        const float32x4_t vinv = vdupq_n_f32(inv_hc);
        for (int d = 0; d < n_embd; d += 4) {
            float32x4_t acc = vmulq_f32(vld1q_f32(xn + 0 * n_embd + d), vld1q_f32(g + 0 * n_embd + d));
            acc = vfmaq_f32(acc, vld1q_f32(xn + 1 * n_embd + d), vld1q_f32(g + 1 * n_embd + d));
            acc = vfmaq_f32(acc, vld1q_f32(xn + 2 * n_embd + d), vld1q_f32(g + 2 * n_embd + d));
            acc = vfmaq_f32(acc, vld1q_f32(xn + 3 * n_embd + d), vld1q_f32(g + 3 * n_embd + d));
            vst1q_f32(out_mixed + d, vmulq_f32(acc, vinv));
        }
    } else {
        pool.parallel_for(n_tokens, 4, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                float* g = hc_gate_.data() + t * hc_dim;
                vec_sigmoid_f32(g, g, hc_exp_tmp_.data() + t * hc_dim, hc_dim);
                const float* xn = hc_normed_.data() + t * hc_dim;
                float* om = out_mixed + t * n_embd;
                const float32x4_t vinv = vdupq_n_f32(inv_hc);
                for (int d = 0; d < n_embd; d += 4) {
                    float32x4_t acc = vmulq_f32(vld1q_f32(xn + 0 * n_embd + d), vld1q_f32(g + 0 * n_embd + d));
                    acc = vfmaq_f32(acc, vld1q_f32(xn + 1 * n_embd + d), vld1q_f32(g + 1 * n_embd + d));
                    acc = vfmaq_f32(acc, vld1q_f32(xn + 2 * n_embd + d), vld1q_f32(g + 2 * n_embd + d));
                    acc = vfmaq_f32(acc, vld1q_f32(xn + 3 * n_embd + d), vld1q_f32(g + 3 * n_embd + d));
                    vst1q_f32(om + d, vmulq_f32(acc, vinv));
                }
            }
        });
    }
}

void Qwen4ExpModel::run_hc_combine(const float* block_out, const float* inject, int32_t n_tokens, float* res_hc) {
    const auto& p = gguf_->params();
    const int n_embd = static_cast<int>(p.n_embd);
    const int hc     = static_cast<int>(p.hc_mult);
    const int hc_dim = hc * n_embd;
    for (int32_t t = 0; t < n_tokens; ++t) {
        const float* bo = block_out + t * n_embd;
        const float* in = inject + t * hc;
        float* rh       = res_hc + t * hc_dim;
        for (int c = 0; c < hc; ++c) {
            const float w = 2.0f * sigmoid_f32(in[c]);
            const float32x4_t vw = vdupq_n_f32(w);
            float* rc = rh + c * n_embd;
            for (int d = 0; d < n_embd; d += 4) {
                vst1q_f32(rc + d, vfmaq_f32(vld1q_f32(rc + d), vw, vld1q_f32(bo + d)));
            }
        }
    }
}

void Qwen4ExpModel::run_ple_module(M4ThreadPool& pool,
                                    const LayerWeights& lw,
                                    Qwen4State& state,
                                    int32_t n_tokens,
                                    float* res_hc) {
    if (!per_layer_token_embd_) return;
    const auto& p = gguf_->params();
    const int n_embd  = static_cast<int>(p.n_embd);      // 2048
    const int hc      = static_cast<int>(p.hc_mult);     // 4
    const int hc_dim  = hc * n_embd;                     // 8192
    const int ple_dim = static_cast<int>(p.ple_n_embd);  // 128
    const int n_heads = static_cast<int>((p.ple_ngram_size - 1) * p.ple_heads_per_ngram); // 16
    const int emb_w   = n_heads * ple_dim;               // 2048

    ple_emb_.resize(static_cast<size_t>(n_tokens) * emb_w);
    const uint8_t* ple_base = static_cast<const uint8_t*>(per_layer_token_embd_->data);
    const size_t ple_row_bytes = gguf_tensor_nbytes(per_layer_token_embd_->type, ple_dim, 1, 1, 1);

    if (n_tokens == 1) {
        for (int h = 0; h < n_heads; ++h) {
            const uint64_t row = ple_row_idx_[h];
            const uint8_t* ptr = ple_base + static_cast<size_t>(row) * ple_row_bytes;
            if (per_layer_token_embd_->type == TensorType::Q5_0) {
                dequant_row_q5_0(reinterpret_cast<const BlockQ5_0*>(ptr), ple_emb_.data() + h * ple_dim, ple_dim);
            } else if (per_layer_token_embd_->type == TensorType::Q4_K) {
                dequant_row_q4_K(reinterpret_cast<const BlockQ4_K*>(ptr), ple_emb_.data() + h * ple_dim, ple_dim);
            }
        }
    } else {
        pool.parallel_for(static_cast<int64_t>(n_tokens) * n_heads, 8, [&](int, int64_t i0, int64_t i1) {
            for (int64_t idx = i0; idx < i1; ++idx) {
                const uint64_t row = ple_row_idx_[idx];
                const uint8_t* ptr = ple_base + static_cast<size_t>(row) * ple_row_bytes;
                float* dst = ple_emb_.data() + idx * ple_dim;
                if (per_layer_token_embd_->type == TensorType::Q5_0) {
                    dequant_row_q5_0(reinterpret_cast<const BlockQ5_0*>(ptr), dst, ple_dim);
                } else if (per_layer_token_embd_->type == TensorType::Q4_K) {
                    dequant_row_q4_K(reinterpret_cast<const BlockQ4_K*>(ptr), dst, ple_dim);
                }
            }
        });
    }

    x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (emb_w / QK_K));
    for (int32_t t = 0; t < n_tokens; ++t) {
        quantize_row_q8_K(ple_emb_.data() + t * emb_w, x_q8_buf_.data() + t * (emb_w / QK_K), emb_w);
    }

    ple_key_.resize(static_cast<size_t>(n_tokens) * hc_dim);
    ple_val_.resize(static_cast<size_t>(n_tokens) * n_embd);
    if (n_tokens == 1) {
        MatVecTarget tgts[2] = {{lw.ple_key, ple_key_.data()}, {lw.ple_value, ple_val_.data()}};
        matvec_multi_quant(pool, tgts, 2, x_q8_buf_.data(), ple_emb_.data());
    } else {
        matmul_quant(pool, *lw.ple_key,   ple_emb_.data(), x_q8_buf_.data(), ple_key_.data(), n_tokens, scratch_gemm_);
        matmul_quant(pool, *lw.ple_value, ple_emb_.data(), x_q8_buf_.data(), ple_val_.data(), n_tokens, scratch_gemm_);
    }

    const float* w_nk = static_cast<const float*>(lw.ple_norm_key->data);
    const float* w_nq = static_cast<const float*>(lw.ple_norm_query->data);
    const float* w_nc = static_cast<const float*>(lw.ple_norm_conv->data);
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n_embd));

    ple_qnorm_.resize(static_cast<size_t>(n_tokens) * hc_dim);
    ple_gated_.resize(static_cast<size_t>(n_tokens) * hc_dim);
    ple_conv_in_.resize(static_cast<size_t>(n_tokens) * hc_dim);
    ple_conv_out_.resize(static_cast<size_t>(n_tokens) * hc_dim);

    for (int32_t t = 0; t < n_tokens; ++t) {
        float* k  = ple_key_.data() + t * hc_dim;
        float* q  = ple_qnorm_.data() + t * hc_dim;
        float* gt = ple_gated_.data() + t * hc_dim;
        float* ci = ple_conv_in_.data() + t * hc_dim;
        const float* val = ple_val_.data() + t * n_embd;

        grouped_rms_norm(k, w_nk, k, n_embd, hc, p.rms_eps);
        grouped_rms_norm(res_hc + t * hc_dim, w_nq, q, n_embd, hc, p.rms_eps);

        for (int c = 0; c < hc; ++c) {
            const float s = vec_dot_f32(k + c * n_embd, q + c * n_embd, n_embd) * inv_sqrt;
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            const float gate_c = sigmoid_f32(sgn * std::sqrt(std::max(std::fabs(s), 1e-6f)));
            const float32x4_t vg = vdupq_n_f32(gate_c);
            float* gc = gt + c * n_embd;
            for (int d = 0; d < n_embd; d += 4) {
                vst1q_f32(gc + d, vmulq_f32(vld1q_f32(val + d), vg));
            }
        }
        grouped_rms_norm(gt, w_nc, ci, n_embd, hc, p.rms_eps);
    }

    // Dilated causal conv1d: kernel=4, dilation=3 -> hist=9 slots of hc_dim=8192; weights BF16, F16, or F32 (4, 8192)
    const int kern = static_cast<int>(p.ple_conv_kernel); // 4
    const int dil  = static_cast<int>(p.ple_ngram_size);  // 3
    const int hist = (kern - 1) * dil;                    // 9
    const TensorType ple_conv_type = lw.ple_conv1d->type;
    const uint16_t* cw16 = static_cast<const uint16_t*>(lw.ple_conv1d->data);
    const float* cw32    = static_cast<const float*>(lw.ple_conv1d->data);
    float* pstate = state.ple_conv_state.data();
    hc_exp_tmp_.resize(hc_dim);

    for (int32_t t = 0; t < n_tokens; ++t) {
        const float* xn = ple_conv_in_.data() + t * hc_dim;
        const float* h0 = pstate + 0 * hc_dim; // t - 9
        const float* h1 = pstate + 3 * hc_dim; // t - 6
        const float* h2 = pstate + 6 * hc_dim; // t - 3
        float* co = ple_conv_out_.data() + t * hc_dim;

        if (ple_conv_type == TensorType::F16) {
            for (int c = 0; c < hc_dim; ++c) {
                const uint16_t* wc = cw16 + c * kern;
                co[c] = fp16_to_fp32(wc[0]) * h0[c] +
                        fp16_to_fp32(wc[1]) * h1[c] +
                        fp16_to_fp32(wc[2]) * h2[c] +
                        fp16_to_fp32(wc[3]) * xn[c];
            }
        } else if (ple_conv_type == TensorType::F32) {
            for (int c = 0; c < hc_dim; ++c) {
                const float* wc = cw32 + c * kern;
                co[c] = wc[0] * h0[c] + wc[1] * h1[c] + wc[2] * h2[c] + wc[3] * xn[c];
            }
        } else {
            for (int c = 0; c < hc_dim; ++c) {
                const uint16_t* wc = cw16 + c * kern;
                co[c] = bf16_to_fp32(wc[0]) * h0[c] +
                        bf16_to_fp32(wc[1]) * h1[c] +
                        bf16_to_fp32(wc[2]) * h2[c] +
                        bf16_to_fp32(wc[3]) * xn[c];
            }
        }
        vec_silu_f32(co, co, hc_exp_tmp_.data(), hc_dim);

        if (hist > 1) {
            std::memmove(pstate, pstate + hc_dim, static_cast<size_t>(hist - 1) * hc_dim * sizeof(float));
        }
        std::memcpy(pstate + static_cast<size_t>(hist - 1) * hc_dim, xn, static_cast<size_t>(hc_dim) * sizeof(float));
    }

    for (int32_t i = 0; i < n_tokens * hc_dim; i += 4) {
        float32x4_t v = vaddq_f32(vld1q_f32(res_hc + i),
                                  vaddq_f32(vld1q_f32(ple_gated_.data() + i), vld1q_f32(ple_conv_out_.data() + i)));
        vst1q_f32(res_hc + i, v);
    }
}

void Qwen4ExpModel::run_deltanet_layer(M4ThreadPool& pool,
                                        const LayerWeights& lw,
                                        DeltaState& dstate,
                                        const float* x_in,
                                        float* x_out,
                                        int32_t n_tokens) {
    const auto& p = gguf_->params();
    const int n_embd   = static_cast<int>(p.n_embd);      // 2048
    const int S_k      = static_cast<int>(p.ssm_d_state); // 128
    const int S_v      = static_cast<int>(p.ssm_d_state); // 128
    const int H_k      = static_cast<int>(p.ssm_n_group); // 16
    const int H_v      = static_cast<int>(p.ssm_dt_rank); // 32
    const int key_dim  = H_k * S_k;                       // 2048
    const int val_dim  = H_v * S_v;                       // 4096
    const int conv_dim = key_dim * 2 + val_dim;           // 8192
    const int d_conv   = static_cast<int>(p.ssm_d_conv);  // 4

    x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (n_embd / QK_K));
    for (int32_t t = 0; t < n_tokens; ++t) {
        quantize_row_q8_K(x_in + t * n_embd, x_q8_buf_.data() + t * (n_embd / QK_K), n_embd);
    }

    qkvz_buf_.resize(static_cast<size_t>(n_tokens) * (conv_dim + val_dim));
    ba_buf_.resize(static_cast<size_t>(n_tokens) * (2 * H_v));

    if (n_tokens == 1 && lw.attn_qkv_gate && lw.ssm_beta_alpha) {
        MatVecTarget tgts[2] = {
            {lw.attn_qkv_gate, qkvz_buf_.data()},
            {lw.ssm_beta_alpha, ba_buf_.data()},
        };
        matvec_multi_quant(pool, tgts, 2, x_q8_buf_.data(), x_in);
    } else {
        if (lw.attn_qkv_gate) {
            matmul_quant(pool, *lw.attn_qkv_gate, x_in, x_q8_buf_.data(), qkvz_buf_.data(), n_tokens, scratch_gemm_);
        } else {
            // Split fallback if ever unmerged
            z_buf_.resize(static_cast<size_t>(n_tokens) * val_dim);
            conv_out_.resize(static_cast<size_t>(n_tokens) * conv_dim);
            matmul_quant(pool, *lw.attn_qkv,  x_in, x_q8_buf_.data(), conv_out_.data(), n_tokens, scratch_gemm_);
            matmul_quant(pool, *lw.attn_gate, x_in, x_q8_buf_.data(), z_buf_.data(),    n_tokens, scratch_gemm_);
            for (int32_t t = 0; t < n_tokens; ++t) {
                std::memcpy(qkvz_buf_.data() + t * (conv_dim + val_dim), conv_out_.data() + t * conv_dim, conv_dim * sizeof(float));
                std::memcpy(qkvz_buf_.data() + t * (conv_dim + val_dim) + conv_dim, z_buf_.data() + t * val_dim, val_dim * sizeof(float));
            }
        }
        if (lw.ssm_beta_alpha) {
            matmul_quant(pool, *lw.ssm_beta_alpha, x_in, x_q8_buf_.data(), ba_buf_.data(), n_tokens, scratch_gemm_);
        }
    }

    conv_out_.resize(static_cast<size_t>(n_tokens) * conv_dim);
    hc_exp_tmp_.resize(conv_dim);

    const float* conv_w = static_cast<const float*>(lw.ssm_conv1d->data);
    float* cstate = dstate.conv_state.data();
    const int hist = d_conv - 1; // 3

    for (int32_t t = 0; t < n_tokens; ++t) {
        const float* x_qkv = qkvz_buf_.data() + t * (conv_dim + val_dim);
        float* co = conv_out_.data() + t * conv_dim;
        const float* h0 = cstate + 0 * conv_dim;
        const float* h1 = cstate + 1 * conv_dim;
        const float* h2 = cstate + 2 * conv_dim;

        for (int c = 0; c < conv_dim; ++c) {
            const float* wc = conv_w + c * d_conv;
            co[c] = wc[0] * h0[c] + wc[1] * h1[c] + wc[2] * h2[c] + wc[3] * x_qkv[c];
        }
        vec_silu_f32(co, co, hc_exp_tmp_.data(), conv_dim);

        // Shift conv state
        if (hist > 1) {
            std::memmove(cstate, cstate + conv_dim, static_cast<size_t>(hist - 1) * conv_dim * sizeof(float));
        }
        std::memcpy(cstate + static_cast<size_t>(hist - 1) * conv_dim, x_qkv, static_cast<size_t>(conv_dim) * sizeof(float));
    }

    // L2 normalize Q and K (each [H_k, S_k])
    pool.parallel_for(n_tokens, 4, [&](int, int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            float* co = conv_out_.data() + t * conv_dim;
            for (int hk = 0; hk < H_k; ++hk) {
                l2_norm_vec(co + hk * S_k, S_k, p.rms_eps);
                l2_norm_vec(co + key_dim + hk * S_k, S_k, p.rms_eps);
            }
        }
    });

    const float* dt_bias = static_cast<const float*>(lw.ssm_dt_bias->data);
    const float* ssm_a   = static_cast<const float*>(lw.ssm_a->data);
    const float  q_scale = 1.0f / std::sqrt(static_cast<float>(S_v));

    dn_out_.resize(static_cast<size_t>(n_tokens) * val_dim);

    // Parallelize across all 32 V-heads! Each head processes its 128x128 state (64 KB, fits L1/L2!).
    // 2-pass fused recurrence cuts state matrix traffic by 2x vs 4-pass naive GGML!
    pool.parallel_for(H_v, 2, [&](int, int64_t hv0, int64_t hv1) {
        float kdot[128];
        for (int64_t hv = hv0; hv < hv1; ++hv) {
            const int hk = static_cast<int>(hv % H_k); // EXACT ops.cpp mapping: iv1 % nek1
            float* s_mat = dstate.ssm_state.data() + hv * S_v * S_v;

            for (int32_t t = 0; t < n_tokens; ++t) {
                const float* co = conv_out_.data() + t * conv_dim;
                const float* qd = co + hk * S_k;
                const float* kd = co + key_dim + hk * S_k;
                const float* vd = co + 2 * key_dim + hv * S_v;

                const float* ba = ba_buf_.data() + t * (2 * H_v);
                const float beta_val  = sigmoid_f32(ba[hv]);
                const float decay_val = std::exp(softplus_f32(ba[H_v + hv] + dt_bias[hv]) * ssm_a[hv]);

                // Pass 1 (read-only over 64KB state): compute row_dot[j] = dot(s_old[j], k)
                for (int j = 0; j < S_v; j += 4) {
                    const float* r0 = s_mat + (j + 0) * S_v;
                    const float* r1 = s_mat + (j + 1) * S_v;
                    const float* r2 = s_mat + (j + 2) * S_v;
                    const float* r3 = s_mat + (j + 3) * S_v;
                    float32x4_t d0 = vdupq_n_f32(0), d1 = vdupq_n_f32(0), d2 = vdupq_n_f32(0), d3 = vdupq_n_f32(0);
                    for (int i = 0; i < S_v; i += 4) {
                        const float32x4_t vk = vld1q_f32(kd + i);
                        d0 = vfmaq_f32(d0, vld1q_f32(r0 + i), vk);
                        d1 = vfmaq_f32(d1, vld1q_f32(r1 + i), vk);
                        d2 = vfmaq_f32(d2, vld1q_f32(r2 + i), vk);
                        d3 = vfmaq_f32(d3, vld1q_f32(r3 + i), vk);
                    }
                    kdot[j + 0] = (vd[j + 0] - decay_val * vaddvq_f32(d0)) * beta_val;
                    kdot[j + 1] = (vd[j + 1] - decay_val * vaddvq_f32(d1)) * beta_val;
                    kdot[j + 2] = (vd[j + 2] - decay_val * vaddvq_f32(d2)) * beta_val;
                    kdot[j + 3] = (vd[j + 3] - decay_val * vaddvq_f32(d3)) * beta_val;
                }

                // Pass 2 (fused state update + query dot product in one pass!)
                float* out_t = dn_out_.data() + (static_cast<size_t>(t) * H_v + hv) * S_v;
                const float32x4_t vdec = vdupq_n_f32(decay_val);
                for (int j = 0; j < S_v; ++j) {
                    float* rj = s_mat + j * S_v;
                    const float32x4_t vdel = vdupq_n_f32(kdot[j]);
                    float32x4_t qacc0 = vdupq_n_f32(0.0f), qacc1 = vdupq_n_f32(0.0f);
                    for (int i = 0; i < S_v; i += 8) {
                        const float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(rj + i + 0), vdec), vdel, vld1q_f32(kd + i + 0));
                        const float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(rj + i + 4), vdec), vdel, vld1q_f32(kd + i + 4));
                        vst1q_f32(rj + i + 0, s0);
                        vst1q_f32(rj + i + 4, s1);
                        qacc0 = vfmaq_f32(qacc0, s0, vld1q_f32(qd + i + 0));
                        qacc1 = vfmaq_f32(qacc1, s1, vld1q_f32(qd + i + 4));
                    }
                    out_t[j] = vaddvq_f32(vaddq_f32(qacc0, qacc1)) * q_scale;
                }
            }
        }
    });

    // Gated RMSNorm with SIGMOID(z) [NOTE: Qwen4 uses sigmoid(z), unlike Qwen3.5's silu(z)!]
    const float* ssm_norm_w = static_cast<const float*>(lw.ssm_norm->data);
    pool.parallel_for(n_tokens, 4, [&](int, int64_t t0, int64_t t1) {
        float exp_tmp[128];
        for (int64_t t = t0; t < t1; ++t) {
            float* dt = dn_out_.data() + t * val_dim;
            const float* zt = qkvz_buf_.data() + t * (conv_dim + val_dim) + conv_dim;
            for (int hv = 0; hv < H_v; ++hv) {
                float* dh = dt + hv * S_v;
                const float* zh = zt + hv * S_v;
                rms_norm(dh, ssm_norm_w, dh, S_v, p.rms_eps);
                vec_sigmoid_f32(zh, exp_tmp, exp_tmp, S_v);
                for (int i = 0; i < S_v; i += 4) {
                    vst1q_f32(dh + i, vmulq_f32(vld1q_f32(dh + i), vld1q_f32(exp_tmp + i)));
                }
            }
        }
    });

    x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (val_dim / QK_K));
    for (int32_t t = 0; t < n_tokens; ++t) {
        quantize_row_q8_K(dn_out_.data() + t * val_dim, x_q8_buf_.data() + t * (val_dim / QK_K), val_dim);
    }
    matmul_quant(pool, *lw.ssm_out, dn_out_.data(), x_q8_buf_.data(), x_out, n_tokens, scratch_gemm_);
}

void Qwen4ExpModel::run_attention_layer(M4ThreadPool& pool,
                                         const LayerWeights& lw,
                                         AttnKVCache& kv,
                                         const float* x_in,
                                         float* x_out,
                                         int32_t n_tokens,
                                         int32_t pos_start) {
    const auto& p = gguf_->params();
    const int n_embd    = static_cast<int>(p.n_embd);        // 2048
    const int n_head    = static_cast<int>(p.n_head);        // 16
    const int n_head_kv = static_cast<int>(p.n_head_kv);     // 2
    const int hd        = static_cast<int>(p.n_embd_head_k); // 256
    const int n_rot     = static_cast<int>(p.n_rot);         // 64
    const int gqa_grp   = n_head / n_head_kv;                // 8
    const int idx_h     = static_cast<int>(p.indexer_n_head);// 4
    const int idx_d     = static_cast<int>(p.indexer_head_dim);// 128
    const int kpool     = static_cast<int>(lw.compress_ratio > 0 ? lw.compress_ratio : 4);
    const bool use_qsa  = (lw.index_q_proj != nullptr && lw.compress_ratio > 0);
    const int32_t top_k = static_cast<int32_t>(p.indexer_top_k);
    const int32_t top_pools = top_k / kpool;                 // 512

    x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (n_embd / QK_K));
    for (int32_t t = 0; t < n_tokens; ++t) {
        quantize_row_q8_K(x_in + t * n_embd, x_q8_buf_.data() + t * (n_embd / QK_K), n_embd);
    }

    q_full_buf_.resize(static_cast<size_t>(n_tokens) * n_head * hd * 2);
    k_buf_.resize(static_cast<size_t>(n_tokens) * n_head_kv * hd);
    v_buf_.resize(static_cast<size_t>(n_tokens) * n_head_kv * hd);
    if (use_qsa) {
        idx_q_buf_.resize(static_cast<size_t>(n_tokens) * idx_h * idx_d);
        idx_k_buf_.resize(static_cast<size_t>(n_tokens) * idx_d);
    }

    if (n_tokens == 1) {
        MatVecTarget tgts[5] = {
            {lw.attn_q, q_full_buf_.data()},
            {lw.attn_k, k_buf_.data()},
            {lw.attn_v, v_buf_.data()},
            {lw.index_q_proj, idx_q_buf_.data()},
            {lw.index_k_proj, idx_k_buf_.data()},
        };
        matvec_multi_quant(pool, tgts, use_qsa ? 5 : 3, x_q8_buf_.data(), x_in);
    } else {
        matmul_quant(pool, *lw.attn_q, x_in, x_q8_buf_.data(), q_full_buf_.data(), n_tokens, scratch_gemm_);
        matmul_quant(pool, *lw.attn_k, x_in, x_q8_buf_.data(), k_buf_.data(),      n_tokens, scratch_gemm_);
        matmul_quant(pool, *lw.attn_v, x_in, x_q8_buf_.data(), v_buf_.data(),      n_tokens, scratch_gemm_);
        if (use_qsa) {
            matmul_quant(pool, *lw.index_q_proj, x_in, x_q8_buf_.data(), idx_q_buf_.data(), n_tokens, scratch_gemm_);
            matmul_quant(pool, *lw.index_k_proj, x_in, x_q8_buf_.data(), idx_k_buf_.data(), n_tokens, scratch_gemm_);
        }
    }

    q_buf_.resize(static_cast<size_t>(n_tokens) * n_head * hd);
    gate_buf_.resize(static_cast<size_t>(n_tokens) * n_head * hd);

    const float* qn_w  = static_cast<const float*>(lw.attn_q_norm->data);
    const float* kn_w  = static_cast<const float*>(lw.attn_k_norm->data);
    const float* iqn_w = use_qsa ? static_cast<const float*>(lw.index_q_norm->data) : nullptr;
    const float* ikn_w = use_qsa ? static_cast<const float*>(lw.index_k_norm->data) : nullptr;
    const size_t kv_tok_elems = static_cast<size_t>(n_head_kv) * hd;

    // De-interleave [q|gate], normalize Q/K/indexer-Q, apply RoPE, store F16 KV & raw idx keys
    for (int32_t t = 0; t < n_tokens; ++t) {
        const int32_t pos = pos_start + t;
        const float* qf = q_full_buf_.data() + static_cast<size_t>(t) * n_head * hd * 2;
        float* q_tok = q_buf_.data() + static_cast<size_t>(t) * n_head * hd;
        float* g_tok = gate_buf_.data() + static_cast<size_t>(t) * n_head * hd;
        for (int h = 0; h < n_head; ++h) {
            rms_norm(qf + h * (2 * hd), qn_w, q_tok + h * hd, hd, p.rms_eps);
            std::memcpy(g_tok + h * hd, qf + h * (2 * hd) + hd, static_cast<size_t>(hd) * sizeof(float));
        }
        apply_partial_neox_rope(q_tok, n_head, hd, n_rot, pos, p.rope_freq_base);

        float* k_tok = k_buf_.data() + static_cast<size_t>(t) * kv_tok_elems;
        float* v_tok = v_buf_.data() + static_cast<size_t>(t) * kv_tok_elems;
        for (int hk = 0; hk < n_head_kv; ++hk) {
            rms_norm(k_tok + hk * hd, kn_w, k_tok + hk * hd, hd, p.rms_eps);
        }
        apply_partial_neox_rope(k_tok, n_head_kv, hd, n_rot, pos, p.rope_freq_base);

        quantize_row_f16(k_tok, kv.k_cache.data() + static_cast<size_t>(pos) * kv_tok_elems, static_cast<int64_t>(kv_tok_elems));
        quantize_row_f16(v_tok, kv.v_cache.data() + static_cast<size_t>(pos) * kv_tok_elems, static_cast<int64_t>(kv_tok_elems));

        if (use_qsa) {
            float* iq_tok = idx_q_buf_.data() + static_cast<size_t>(t) * idx_h * idx_d;
            for (int ih = 0; ih < idx_h; ++ih) rms_norm(iq_tok + ih * idx_d, iqn_w, iq_tok + ih * idx_d, idx_d, p.rms_eps);
            apply_partial_neox_rope(iq_tok, idx_h, idx_d, n_rot, pos, p.rope_freq_base);

            std::memcpy(kv.idx_k_raw.data() + static_cast<size_t>(pos) * idx_d,
                        idx_k_buf_.data() + static_cast<size_t>(t) * idx_d,
                        static_cast<size_t>(idx_d) * sizeof(float));

            if ((pos + 1) % kpool == 0) {
                const int32_t b = pos / kpool;
                const int32_t base_pos = b * kpool;
                float* kpool_dst = kv.idx_k_pool.data() + static_cast<size_t>(b) * idx_d;
                const float inv_kp = 1.0f / static_cast<float>(kpool);
                const float* kr0 = kv.idx_k_raw.data() + static_cast<size_t>(base_pos + 0) * idx_d;
                const float* kr1 = kv.idx_k_raw.data() + static_cast<size_t>(base_pos + 1) * idx_d;
                const float* kr2 = kv.idx_k_raw.data() + static_cast<size_t>(base_pos + 2) * idx_d;
                const float* kr3 = kv.idx_k_raw.data() + static_cast<size_t>(base_pos + 3) * idx_d;
                for (int i = 0; i < idx_d; ++i) kpool_dst[i] = (kr0[i] + kr1[i] + kr2[i] + kr3[i]) * inv_kp;
                rms_norm(kpool_dst, ikn_w, kpool_dst, idx_d, p.rms_eps);
                // Pooled block key rotates to position of its FIRST token (4 * b)
                apply_partial_neox_rope(kpool_dst, 1, idx_d, n_rot, base_pos, p.rope_freq_base);
            }
        }
    }

    const float scale     = 1.0f / std::sqrt(static_cast<float>(hd));
    const float idx_scale = 1.0f / std::sqrt(static_cast<float>(idx_d));
    const int32_t kv_end  = pos_start + n_tokens;

    attn_out_.assign(static_cast<size_t>(n_tokens) * n_head * hd, 0.0f);

    if (n_tokens == 1) {
        const int32_t n_pool_vis = use_qsa ? (kv_end / kpool) : 0;
        const bool is_sparse = use_qsa && (n_pool_vis > top_pools);
        int32_t n_attended = kv_end;

        if (is_sparse) {
            idx_scores_.resize(static_cast<size_t>(n_pool_vis));
            const float* iq = idx_q_buf_.data();
            const float* kp = kv.idx_k_pool.data();
            pool.parallel_for(n_pool_vis, 64, [&](int, int64_t b0, int64_t b1) {
                for (int64_t b = b0; b < b1; ++b) {
                    const float* kb = kp + b * idx_d;
                    float sum_relu = 0.0f;
                    for (int ih = 0; ih < idx_h; ++ih) {
                        const float d = vec_dot_f32(iq + ih * idx_d, kb, idx_d);
                        if (d > 0.0f) sum_relu += d;
                    }
                    idx_scores_[b] = sum_relu * idx_scale;
                }
            });

            idx_order_.resize(static_cast<size_t>(n_pool_vis));
            std::iota(idx_order_.begin(), idx_order_.end(), 0);
            std::nth_element(idx_order_.begin(), idx_order_.begin() + top_pools, idx_order_.end(), [&](int32_t a, int32_t b) {
                return idx_scores_[a] > idx_scores_[b];
            });
            idx_order_.resize(static_cast<size_t>(top_pools));
            std::sort(idx_order_.begin(), idx_order_.end());

            const int32_t tail_start = n_pool_vis * kpool;
            const int32_t n_tail = kv_end - tail_start;
            idx_sel_.resize(static_cast<size_t>(top_pools) * kpool + n_tail);
            int32_t ptr = 0;
            for (int32_t b : idx_order_) {
                for (int k = 0; k < kpool; ++k) idx_sel_[ptr++] = b * kpool + k;
            }
            for (int k = 0; k < n_tail; ++k) idx_sel_[ptr++] = tail_start + k;
            n_attended = ptr;
        }

        // Parallelize across (n_head_kv * n_splits) where EVERY split processes ALL 8 GQA query heads ONCE per KV row!
        constexpr int32_t kSplitTok = 128;
        const int32_t n_splits = (n_attended + kSplitTok - 1) / kSplitTok;
        const int32_t total_jobs = n_head_kv * n_splits;
        const int n_threads = pool.num_threads();

        attn_split_m_.resize(static_cast<size_t>(total_jobs) * gqa_grp);
        attn_split_l_.resize(static_cast<size_t>(total_jobs) * gqa_grp);
        attn_split_o_.assign(static_cast<size_t>(total_jobs) * gqa_grp * hd, 0.0f);
        attn_split_sc_.resize(static_cast<size_t>(n_threads) * gqa_grp * kSplitTok);
        attn_split_ex_.resize(static_cast<size_t>(n_threads) * kSplitTok);

        pool.parallel_for(total_jobs, 1, [&](int tid, int64_t j0, int64_t j1) {
            float* t_sc = attn_split_sc_.data() + static_cast<size_t>(tid) * gqa_grp * kSplitTok;
            float* t_ex = attn_split_ex_.data() + static_cast<size_t>(tid) * kSplitTok;

            for (int64_t job = j0; job < j1; ++job) {
                const int hk = static_cast<int>(job / n_splits);
                const int sp = static_cast<int>(job % n_splits);
                const int32_t i0 = sp * kSplitTok;
                const int32_t len = std::min(kSplitTok, n_attended - i0);
                const float* q8_base = q_buf_.data() + hk * gqa_grp * hd;
                const uint16_t* k_base = kv.k_cache.data() + static_cast<size_t>(hk) * hd;
                const uint16_t* v_base = kv.v_cache.data() + static_cast<size_t>(hk) * hd;

                float r_max[8];
                for (int g = 0; g < gqa_grp; ++g) r_max[g] = -INFINITY;

                for (int32_t ii = 0; ii < len; ++ii) {
                    const int32_t tok_pos = is_sparse ? idx_sel_[i0 + ii] : (i0 + ii);
                    float dots[8];
                    k_dot_8q_f16(k_base + static_cast<size_t>(tok_pos) * kv_tok_elems, q8_base, hd, hd, dots);
                    for (int g = 0; g < gqa_grp; ++g) {
                        const float s = dots[g] * scale;
                        t_sc[g * kSplitTok + ii] = s;
                        if (s > r_max[g]) r_max[g] = s;
                    }
                }

                float r_sum[8] = {};
                for (int g = 0; g < gqa_grp; ++g) {
                    const float mv = r_max[g];
                    float* srow = t_sc + g * kSplitTok;
                    for (int32_t ii = 0; ii < len; ++ii) t_ex[ii] = srow[ii] - mv;
                    vec_exp_f32(t_ex, srow, len);
                    float sm = 0.0f;
                    for (int32_t ii = 0; ii < len; ++ii) sm += srow[ii];
                    r_sum[g] = sm;
                    attn_split_m_[job * gqa_grp + g] = mv;
                    attn_split_l_[job * gqa_grp + g] = sm;
                }

                float* o8 = attn_split_o_.data() + job * gqa_grp * hd;
                for (int32_t ii = 0; ii < len; ++ii) {
                    const int32_t tok_pos = is_sparse ? idx_sel_[i0 + ii] : (i0 + ii);
                    float w8[8];
                    for (int g = 0; g < gqa_grp; ++g) w8[g] = t_sc[g * kSplitTok + ii];
                    v_mad_8q_f16(o8, hd, w8, v_base + static_cast<size_t>(tok_pos) * kv_tok_elems, hd);
                }
            }
        });

        // Merge splits per head
        for (int h = 0; h < n_head; ++h) {
            const int hk = h / gqa_grp;
            const int g  = h % gqa_grp;
            float g_max = -INFINITY;
            for (int32_t sp = 0; sp < n_splits; ++sp) {
                g_max = std::max(g_max, attn_split_m_[(hk * n_splits + sp) * gqa_grp + g]);
            }
            float g_sum = 0.0f;
            float* dst = attn_out_.data() + h * hd;
            for (int32_t sp = 0; sp < n_splits; ++sp) {
                const int32_t job = hk * n_splits + sp;
                const float fac = std::exp(attn_split_m_[job * gqa_grp + g] - g_max);
                g_sum += attn_split_l_[job * gqa_grp + g] * fac;
                const float* src = attn_split_o_.data() + (job * gqa_grp + g) * hd;
                const float32x4_t vf = vdupq_n_f32(fac);
                for (int d = 0; d < hd; d += 4) {
                    vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vf, vld1q_f32(src + d)));
                }
            }
            const float inv = 1.0f / g_sum;
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (int d = 0; d < hd; d += 4) vst1q_f32(dst + d, vmulq_f32(vld1q_f32(dst + d), vinv));
        }
    } else if (!use_qsa || (kv_end / kpool) <= top_pools) {
        // Batched dense prefill with AMX cblas_sgemm per KV head!
        const bool use_amx = (n_tokens >= 8);
        if (use_amx) {
            kv_f32_k_.resize(static_cast<size_t>(kv_end) * hd);
            kv_f32_v_.resize(static_cast<size_t>(kv_end) * hd);
            const int M = gqa_grp * n_tokens;
            amx_q_grp_.resize(static_cast<size_t>(M) * hd);
            amx_o_grp_.resize(static_cast<size_t>(M) * hd);
            amx_scores_.resize(static_cast<size_t>(M) * kv_end);

            for (int hk = 0; hk < n_head_kv; ++hk) {
                const uint16_t* k_base = kv.k_cache.data() + static_cast<size_t>(hk) * hd;
                const uint16_t* v_base = kv.v_cache.data() + static_cast<size_t>(hk) * hd;
                pool.parallel_for(kv_end, 32, [&](int, int64_t j0, int64_t j1) {
                    for (int64_t j = j0; j < j1; ++j) {
                        dequant_row_f16(k_base + static_cast<size_t>(j) * kv_tok_elems, kv_f32_k_.data() + j * hd, hd);
                        dequant_row_f16(v_base + static_cast<size_t>(j) * kv_tok_elems, kv_f32_v_.data() + j * hd, hd);
                    }
                });

                for (int32_t t = 0; t < n_tokens; ++t) {
                    const float* qs = q_buf_.data() + (static_cast<size_t>(t) * n_head + hk * gqa_grp) * hd;
                    std::memcpy(amx_q_grp_.data() + static_cast<size_t>(t * gqa_grp) * hd, qs,
                                static_cast<size_t>(gqa_grp) * hd * sizeof(float));
                }

                // Scores [gqa_grp*n_tokens, kv_end] = Q_grp @ K^T
                sgemm_nt(M, kv_end, hd, amx_q_grp_.data(), hd, kv_f32_k_.data(), hd, amx_scores_.data(), kv_end, scale, 0.0f);

                // Vectorized causal masked softmax across M rows using vvexpf!
                pool.parallel_for(M, 8, [&](int, int64_t r0, int64_t r1) {
                    for (int64_t r = r0; r < r1; ++r) {
                        const int32_t t = static_cast<int32_t>(r / gqa_grp);
                        const int32_t valid = pos_start + t + 1;
                        float* row = amx_scores_.data() + r * kv_end;
                        float mv = row[0];
                        for (int32_t j = 1; j < valid; ++j) {
                            if (row[j] > mv) mv = row[j];
                        }
                        for (int32_t j = 0; j < valid; ++j) row[j] -= mv;
                        vec_exp_f32(row, row, valid);
                        float sm = 0.0f;
                        for (int32_t j = 0; j < valid; ++j) sm += row[j];
                        const float inv = 1.0f / sm;
                        for (int32_t j = 0; j < valid; ++j) row[j] *= inv;
                        if (valid < kv_end) std::fill(row + valid, row + kv_end, 0.0f);
                    }
                });

                // O_grp [gqa_grp*n_tokens, hd] = P @ V
                sgemm_nn(M, hd, kv_end, amx_scores_.data(), kv_end, kv_f32_v_.data(), hd, amx_o_grp_.data(), hd, 1.0f, 0.0f);
                for (int32_t t = 0; t < n_tokens; ++t) {
                    float* dst = attn_out_.data() + (static_cast<size_t>(t) * n_head + hk * gqa_grp) * hd;
                    std::memcpy(dst, amx_o_grp_.data() + static_cast<size_t>(t * gqa_grp) * hd,
                                static_cast<size_t>(gqa_grp) * hd * sizeof(float));
                }
            }
        } else {
            // 2..7 token prefill: shared-KV-head Flash-GQA
            pool.parallel_for(static_cast<int64_t>(n_tokens) * n_head_kv, 1, [&](int, int64_t j0, int64_t j1) {
                std::vector<float> sc_buf(static_cast<size_t>(gqa_grp) * kv_end);
                std::vector<float> ex_buf(static_cast<size_t>(kv_end));
                for (int64_t job = j0; job < j1; ++job) {
                    const int32_t t = static_cast<int32_t>(job / n_head_kv);
                    const int hk    = static_cast<int>(job % n_head_kv);
                    const int32_t valid = pos_start + t + 1;
                    const float* q8_base = q_buf_.data() + (static_cast<size_t>(t) * n_head + hk * gqa_grp) * hd;
                    const uint16_t* k_base = kv.k_cache.data() + static_cast<size_t>(hk) * hd;
                    const uint16_t* v_base = kv.v_cache.data() + static_cast<size_t>(hk) * hd;
                    float r_max[8];
                    for (int g = 0; g < gqa_grp; ++g) r_max[g] = -INFINITY;
                    for (int32_t j = 0; j < valid; ++j) {
                        float dots[8];
                        k_dot_8q_f16(k_base + static_cast<size_t>(j) * kv_tok_elems, q8_base, hd, hd, dots);
                        for (int g = 0; g < gqa_grp; ++g) {
                            const float s = dots[g] * scale;
                            sc_buf[g * kv_end + j] = s;
                            if (s > r_max[g]) r_max[g] = s;
                        }
                    }
                    for (int g = 0; g < gqa_grp; ++g) {
                        float* sr = sc_buf.data() + g * kv_end;
                        for (int32_t j = 0; j < valid; ++j) ex_buf[j] = sr[j] - r_max[g];
                        vec_exp_f32(ex_buf.data(), sr, valid);
                        float sm = 0.0f;
                        for (int32_t j = 0; j < valid; ++j) sm += sr[j];
                        const float inv = 1.0f / sm;
                        for (int32_t j = 0; j < valid; ++j) sr[j] *= inv;
                    }
                    float* o8 = attn_out_.data() + (static_cast<size_t>(t) * n_head + hk * gqa_grp) * hd;
                    for (int32_t j = 0; j < valid; ++j) {
                        float w8[8];
                        for (int g = 0; g < gqa_grp; ++g) w8[g] = sc_buf[g * kv_end + j];
                        v_mad_8q_f16(o8, hd, w8, v_base + static_cast<size_t>(j) * kv_tok_elems, hd);
                    }
                }
            });
        }
    } else {
        // Large-context prefill (kv_end / kpool > 512): Batched AMX QSA Indexer + cache-hot F16 GQA!
        constexpr int32_t kIdxTile = 256;
        const int32_t max_att = top_pools * kpool + kpool;

        auto fill_sel_from_amx = [&](int32_t dt, int32_t pos, int32_t n_pv_max,
                                     std::vector<float>& scores,
                                     std::vector<int32_t>& order,
                                     int32_t* dst_sel) -> int32_t {
            const int32_t n_pv = (pos + 1) / kpool;
            const int32_t tail_s = n_pv * kpool;
            const int32_t n_tail = (pos + 1) - tail_s;
            if (n_pv > top_pools) {
                scores.resize(n_pv);
                const float* amx_t = amx_scores_.data() + static_cast<size_t>(dt) * idx_h * n_pv_max;
                if (idx_h == 4) {
                    const float* r0 = amx_t + 0 * static_cast<size_t>(n_pv_max);
                    const float* r1 = amx_t + 1 * static_cast<size_t>(n_pv_max);
                    const float* r2 = amx_t + 2 * static_cast<size_t>(n_pv_max);
                    const float* r3 = amx_t + 3 * static_cast<size_t>(n_pv_max);
                    const float32x4_t vzero = vdupq_n_f32(0.0f);
                    const float32x4_t vsc   = vdupq_n_f32(idx_scale);
                    int32_t b = 0;
                    for (; b + 4 <= n_pv; b += 4) {
                        float32x4_t s = vmaxq_f32(vld1q_f32(r0 + b), vzero);
                        s = vaddq_f32(s, vmaxq_f32(vld1q_f32(r1 + b), vzero));
                        s = vaddq_f32(s, vmaxq_f32(vld1q_f32(r2 + b), vzero));
                        s = vaddq_f32(s, vmaxq_f32(vld1q_f32(r3 + b), vzero));
                        vst1q_f32(scores.data() + b, vmulq_f32(s, vsc));
                    }
                    for (; b < n_pv; ++b) {
                        float s = 0.0f;
                        if (r0[b] > 0.0f) s += r0[b];
                        if (r1[b] > 0.0f) s += r1[b];
                        if (r2[b] > 0.0f) s += r2[b];
                        if (r3[b] > 0.0f) s += r3[b];
                        scores[b] = s * idx_scale;
                    }
                } else {
                    for (int32_t b = 0; b < n_pv; ++b) {
                        float s = 0.0f;
                        for (int ih = 0; ih < idx_h; ++ih) {
                            float d = amx_t[static_cast<size_t>(ih) * n_pv_max + b];
                            if (d > 0.0f) s += d;
                        }
                        scores[b] = s * idx_scale;
                    }
                }
                order.resize(n_pv);
                std::iota(order.begin(), order.end(), 0);
                std::nth_element(order.begin(), order.begin() + top_pools, order.end(), [&](int32_t a, int32_t b) {
                    return scores[a] > scores[b];
                });
                order.resize(top_pools);
                std::sort(order.begin(), order.end());
                int32_t ptr = 0;
                for (int32_t b : order) {
                    for (int k = 0; k < kpool; ++k) dst_sel[ptr++] = b * kpool + k;
                }
                for (int k = 0; k < n_tail; ++k) dst_sel[ptr++] = tail_s + k;
                return ptr;
            }
            for (int32_t p_i = 0; p_i <= pos; ++p_i) dst_sel[p_i] = p_i;
            return pos + 1;
        };

        auto run_sparse_head = [&](int32_t t, int hk, const int32_t* sel, int32_t n_att,
                                   std::vector<float>& sc_buf, std::vector<float>& ex_buf) {
            sc_buf.resize(static_cast<size_t>(gqa_grp) * n_att);
            ex_buf.resize(static_cast<size_t>(n_att));
            const float* q8_base = q_buf_.data() + (static_cast<size_t>(t) * n_head + hk * gqa_grp) * hd;
            const uint16_t* k_base = kv.k_cache.data() + static_cast<size_t>(hk) * hd;
            const uint16_t* v_base = kv.v_cache.data() + static_cast<size_t>(hk) * hd;
            float r_max[8];
            for (int g = 0; g < gqa_grp; ++g) r_max[g] = -INFINITY;
            for (int32_t ii = 0; ii < n_att; ++ii) {
                float dots[8];
                k_dot_8q_f16(k_base + static_cast<size_t>(sel[ii]) * kv_tok_elems, q8_base, hd, hd, dots);
                for (int g = 0; g < gqa_grp; ++g) {
                    const float s = dots[g] * scale;
                    sc_buf[g * n_att + ii] = s;
                    if (s > r_max[g]) r_max[g] = s;
                }
            }
            for (int g = 0; g < gqa_grp; ++g) {
                float* sr = sc_buf.data() + g * n_att;
                for (int32_t ii = 0; ii < n_att; ++ii) ex_buf[ii] = sr[ii] - r_max[g];
                vec_exp_f32(ex_buf.data(), sr, n_att);
                float sm = 0.0f;
                for (int32_t ii = 0; ii < n_att; ++ii) sm += sr[ii];
                const float inv = 1.0f / sm;
                for (int32_t ii = 0; ii < n_att; ++ii) sr[ii] *= inv;
            }
            float* o8 = attn_out_.data() + (static_cast<size_t>(t) * n_head + hk * gqa_grp) * hd;
            for (int32_t ii = 0; ii < n_att; ++ii) {
                float w8[8];
                for (int g = 0; g < gqa_grp; ++g) w8[g] = sc_buf[g * n_att + ii];
                v_mad_8q_f16(o8, hd, w8, v_base + static_cast<size_t>(sel[ii]) * kv_tok_elems, hd);
            }
        };

        for (int32_t t_base = 0; t_base < n_tokens; t_base += kIdxTile) {
            const int32_t nt = std::min(kIdxTile, n_tokens - t_base);
            const int32_t n_pv_max = (pos_start + t_base + nt) / kpool;
            if (n_pv_max > top_pools) {
                amx_scores_.resize(static_cast<size_t>(nt) * idx_h * n_pv_max);
                sgemm_nt(nt * idx_h, n_pv_max, idx_d,
                         idx_q_buf_.data() + static_cast<size_t>(t_base) * idx_h * idx_d, idx_d,
                         kv.idx_k_pool.data(), idx_d,
                         amx_scores_.data(), n_pv_max);
            }

            if (nt >= 8) {
                pool.parallel_for(nt, 1, [&](int, int64_t dt0, int64_t dt1) {
                    std::vector<float> scores, sc_buf, ex_buf;
                    std::vector<int32_t> order, sel_cells(static_cast<size_t>(max_att));
                    for (int64_t dt = dt0; dt < dt1; ++dt) {
                        const int32_t t = t_base + static_cast<int32_t>(dt);
                        const int32_t n_att = fill_sel_from_amx(static_cast<int32_t>(dt), pos_start + t, n_pv_max,
                                                                scores, order, sel_cells.data());
                        for (int hk = 0; hk < n_head_kv; ++hk) {
                            run_sparse_head(t, hk, sel_cells.data(), n_att, sc_buf, ex_buf);
                        }
                    }
                });
            } else {
                idx_sel_.resize(static_cast<size_t>(nt) * max_att);
                idx_order_.resize(nt);
                pool.parallel_for(nt, 1, [&](int, int64_t dt0, int64_t dt1) {
                    std::vector<float> scores;
                    std::vector<int32_t> order;
                    for (int64_t dt = dt0; dt < dt1; ++dt) {
                        const int32_t t = t_base + static_cast<int32_t>(dt);
                        idx_order_[dt] = fill_sel_from_amx(static_cast<int32_t>(dt), pos_start + t, n_pv_max,
                                                           scores, order, idx_sel_.data() + dt * max_att);
                    }
                });
                pool.parallel_for(static_cast<int64_t>(nt) * n_head_kv, 1, [&](int, int64_t j0, int64_t j1) {
                    std::vector<float> sc_buf, ex_buf;
                    for (int64_t job = j0; job < j1; ++job) {
                        const int32_t dt = static_cast<int32_t>(job / n_head_kv);
                        const int hk     = static_cast<int>(job % n_head_kv);
                        run_sparse_head(t_base + dt, hk, idx_sel_.data() + static_cast<size_t>(dt) * max_att,
                                        idx_order_[dt], sc_buf, ex_buf);
                    }
                });
            }
        }
    }

    // Apply sigmoid attention output gate (QKV -> [q|gate] -> cur * sigmoid(gate))
    const int attn_w = n_head * hd; // 4096
    hc_exp_tmp_.resize(static_cast<size_t>(n_tokens) * attn_w);
    for (int32_t t = 0; t < n_tokens; ++t) {
        float* gt = gate_buf_.data() + static_cast<size_t>(t) * attn_w;
        float* ao = attn_out_.data() + static_cast<size_t>(t) * attn_w;
        vec_sigmoid_f32(gt, gt, hc_exp_tmp_.data(), attn_w);
        for (int i = 0; i < attn_w; i += 4) {
            vst1q_f32(ao + i, vmulq_f32(vld1q_f32(ao + i), vld1q_f32(gt + i)));
        }
    }

    x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (attn_w / QK_K));
    for (int32_t t = 0; t < n_tokens; ++t) {
        quantize_row_q8_K(attn_out_.data() + static_cast<size_t>(t) * attn_w, x_q8_buf_.data() + static_cast<size_t>(t) * (attn_w / QK_K), attn_w);
    }
    matmul_quant(pool, *lw.attn_output, attn_out_.data(), x_q8_buf_.data(), x_out, n_tokens, scratch_gemm_);
}

void Qwen4ExpModel::run_moe_layer(M4ThreadPool& pool,
                                   const LayerWeights& lw,
                                   const float* x_in,
                                   float* x_out,
                                   int32_t n_tokens) {
    const auto& p = gguf_->params();
    const int n_embd   = static_cast<int>(p.n_embd);        // 2048
    const int n_exp    = static_cast<int>(p.n_expert);      // 256
    const int n_used   = static_cast<int>(p.n_expert_used); // 8
    const int n_ff_exp = static_cast<int>(p.n_ff_exp);      // 512
    const int n_ff_sh  = static_cast<int>(p.n_ff_shexp);    // 512

    x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (n_embd / QK_K));
    for (int32_t t = 0; t < n_tokens; ++t) {
        quantize_row_q8_K(x_in + t * n_embd, x_q8_buf_.data() + t * (n_embd / QK_K), n_embd);
    }

    router_logits_.resize(static_cast<size_t>(n_tokens) * n_exp);
    matmul_quant(pool, *lw.ffn_gate_inp, x_in, x_q8_buf_.data(), router_logits_.data(), n_tokens, scratch_gemm_);

    const size_t gate_exp_stride = lw.ffn_gate_exps->nbytes / n_exp;
    const size_t up_exp_stride   = lw.ffn_up_exps->nbytes   / n_exp;
    const size_t down_exp_stride = lw.ffn_down_exps->nbytes / n_exp;
    const int64_t nb_embd = n_embd / QK_K;
    const int64_t nb_ff   = n_ff_exp / QK_K;

    const uint8_t* gate_base = static_cast<const uint8_t*>(lw.ffn_gate_exps->data);
    const uint8_t* up_base   = static_cast<const uint8_t*>(lw.ffn_up_exps->data);
    const uint8_t* down_base = static_cast<const uint8_t*>(lw.ffn_down_exps->data);

    const size_t gate_row_bytes = gguf_tensor_nbytes(lw.ffn_gate_exps->type, n_embd, 1, 1, 1);
    const size_t up_row_bytes   = gguf_tensor_nbytes(lw.ffn_up_exps->type, n_embd, 1, 1, 1);
    const size_t down_row_bytes = gguf_tensor_nbytes(lw.ffn_down_exps->type, n_ff_exp, 1, 1, 1);
    const uint8_t* sg_base = static_cast<const uint8_t*>(lw.ffn_gate_shexp->data);
    const uint8_t* su_base = static_cast<const uint8_t*>(lw.ffn_up_shexp->data);
    const uint8_t* sd_base = static_cast<const uint8_t*>(lw.ffn_down_shexp->data);
    const size_t sg_rb = gguf_tensor_nbytes(lw.ffn_gate_shexp->type, n_embd, 1, 1, 1);
    const size_t su_rb = gguf_tensor_nbytes(lw.ffn_up_shexp->type,   n_embd, 1, 1, 1);
    const size_t sd_rb = gguf_tensor_nbytes(lw.ffn_down_shexp->type, n_ff_sh, 1, 1, 1);

    if (n_tokens == 1) {
        const float* rl = router_logits_.data();
        float rmax = rl[0];
        for (int e = 1; e < n_exp; ++e) rmax = std::max(rmax, rl[e]);
        float probs[256], ex_tmp[256];
        for (int e = 0; e < n_exp; ++e) ex_tmp[e] = rl[e] - rmax;
        vec_exp_f32(ex_tmp, probs, n_exp);
        float psum = 0.0f;
        for (int e = 0; e < n_exp; ++e) psum += probs[e];
        const float inv_psum = 1.0f / psum;
        for (int e = 0; e < n_exp; ++e) probs[e] *= inv_psum;

        int top_ids[8];
        float top_w[8];
        int order[256];
        for (int e = 0; e < n_exp; ++e) order[e] = e;
        std::partial_sort(order, order + n_used, order + n_exp, [&](int a, int b) {
            return probs[a] > probs[b];
        });
        float wsum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            top_ids[k] = order[k];
            top_w[k]   = probs[order[k]];
            wsum += top_w[k];
        }
        const float inv_wsum = 1.0f / wsum;
        for (int k = 0; k < n_used; ++k) top_w[k] *= inv_wsum;

        if (prefetcher_.enabled()) {
            const void* addrs[24];
            size_t lens[24];
            for (int k = 0; k < n_used; ++k) {
                addrs[3 * k + 0] = gate_base + top_ids[k] * gate_exp_stride; lens[3 * k + 0] = gate_exp_stride;
                addrs[3 * k + 1] = up_base   + top_ids[k] * up_exp_stride;   lens[3 * k + 1] = up_exp_stride;
                addrs[3 * k + 2] = down_base + top_ids[k] * down_exp_stride; lens[3 * k + 2] = down_exp_stride;
            }
            prefetcher_.prefetch_ranges(addrs, lens, 3 * n_used);
        }

        const BlockQ8_K* x_q8 = x_q8_buf_.data();
        shexp_gate_buf_.resize(n_ff_sh);
        exp_hidden_.resize(static_cast<size_t>(n_used) * n_ff_exp);
        exp_q8_buf_.resize(static_cast<size_t>(n_used) * nb_ff);
        shexp_q8_buf_.resize(n_ff_sh / QK_K);

        const int64_t n_tiles_exp = (n_ff_exp / 4);
        const int64_t n_tiles_sh  = (n_ff_sh / 4);
        const int64_t total_tiles = static_cast<int64_t>(n_used) * n_tiles_exp + n_tiles_sh;

        pool.parallel_for(total_tiles, 4, [&](int, int64_t ti0, int64_t ti1) {
            float g4[4], u4[4];
            for (int64_t tile = ti0; tile < ti1; ++tile) {
                if (tile < static_cast<int64_t>(n_used) * n_tiles_exp) {
                    const int k = static_cast<int>(tile / n_tiles_exp);
                    const int r = static_cast<int>((tile % n_tiles_exp) * 4);
                    const int e = top_ids[k];
                    dot_4rows_q8(lw.ffn_gate_exps->type, gate_base + e * gate_exp_stride + r * gate_row_bytes, x_q8, n_embd, g4);
                    dot_4rows_q8(lw.ffn_up_exps->type,   up_base   + e * up_exp_stride   + r * up_row_bytes,   x_q8, n_embd, u4);
                    float* dst = exp_hidden_.data() + static_cast<size_t>(k) * n_ff_exp + r;
                    for (int j = 0; j < 4; ++j) dst[j] = silu_f32(g4[j]) * u4[j];
                } else {
                    const int r = static_cast<int>((tile - static_cast<int64_t>(n_used) * n_tiles_exp) * 4);
                    dot_4rows_q8(lw.ffn_gate_shexp->type, sg_base + r * sg_rb, x_q8, n_embd, g4);
                    dot_4rows_q8(lw.ffn_up_shexp->type,   su_base + r * su_rb, x_q8, n_embd, u4);
                    for (int j = 0; j < 4; ++j) shexp_gate_buf_[r + j] = silu_f32(g4[j]) * u4[j];
                }
            }
        });

        for (int k = 0; k < n_used; ++k) {
            quantize_row_q8_K(exp_hidden_.data() + k * n_ff_exp, exp_q8_buf_.data() + k * nb_ff, n_ff_exp);
        }
        quantize_row_q8_K(shexp_gate_buf_.data(), shexp_q8_buf_.data(), n_ff_sh);

        const float shexp_gate_scalar = sigmoid_f32(
            vec_dot_f32(static_cast<const float*>(lw.ffn_gate_inp_shexp->data), x_in, n_embd));

        pool.parallel_for(n_embd / 4, 4, [&](int, int64_t ti0, int64_t ti1) {
            float d4[4];
            for (int64_t tile = ti0; tile < ti1; ++tile) {
                const int64_t r = tile * 4;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k = 0; k < n_used; ++k) {
                    const int e = top_ids[k];
                    dot_4rows_q8(lw.ffn_down_exps->type,
                                 down_base + e * down_exp_stride + r * down_row_bytes,
                                 exp_q8_buf_.data() + k * nb_ff, n_ff_exp, d4);
                    for (int j = 0; j < 4; ++j) acc[j] += top_w[k] * d4[j];
                }
                dot_4rows_q8(lw.ffn_down_shexp->type, sd_base + r * sd_rb, shexp_q8_buf_.data(), n_ff_sh, d4);
                for (int j = 0; j < 4; ++j) x_out[r + j] = acc[j] + shexp_gate_scalar * d4[j];
            }
        });
        return;
    }

    // Batched Prefill MoE
    if (static_cast<int>(exp_buckets_.size()) != n_exp) exp_buckets_.resize(n_exp);
    for (int e = 0; e < n_exp; ++e) exp_buckets_[e].clear();
    active_experts_.clear();

    const int64_t total_slots = static_cast<int64_t>(n_tokens) * n_used;
    exp_hidden_.resize(static_cast<size_t>(total_slots) * n_ff_exp);
    exp_q8_buf_.resize(static_cast<size_t>(total_slots) * nb_ff);

    for (int32_t t = 0; t < n_tokens; ++t) {
        const float* rl = router_logits_.data() + t * n_exp;
        float rmax = rl[0];
        for (int e = 1; e < n_exp; ++e) rmax = std::max(rmax, rl[e]);
        float probs[256], ex_tmp[256];
        for (int e = 0; e < n_exp; ++e) ex_tmp[e] = rl[e] - rmax;
        vec_exp_f32(ex_tmp, probs, n_exp);
        float psum = 0.0f;
        for (int e = 0; e < n_exp; ++e) psum += probs[e];
        const float inv_psum = 1.0f / psum;
        for (int e = 0; e < n_exp; ++e) probs[e] *= inv_psum;

        int order[256];
        for (int e = 0; e < n_exp; ++e) order[e] = e;
        std::partial_sort(order, order + n_used, order + n_exp, [&](int a, int b) {
            return probs[a] > probs[b];
        });
        float wsum = 0.0f;
        for (int k = 0; k < n_used; ++k) wsum += probs[order[k]];
        const float inv_wsum = 1.0f / wsum;

        for (int k = 0; k < n_used; ++k) {
            const int e = order[k];
            if (exp_buckets_[e].empty()) active_experts_.push_back(e);
            exp_buckets_[e].push_back({t, probs[e] * inv_wsum, t * n_used + k});
        }
    }

    if (prefetcher_.enabled() && !active_experts_.empty()) {
        std::vector<const void*> addrs;
        std::vector<size_t> lens;
        const size_t n_a = active_experts_.size();
        addrs.reserve(n_a * 3);
        lens.reserve(n_a * 3);
        for (int e : active_experts_) {
            addrs.push_back(gate_base + e * gate_exp_stride); lens.push_back(gate_exp_stride);
            addrs.push_back(up_base   + e * up_exp_stride);   lens.push_back(up_exp_stride);
            addrs.push_back(down_base + e * down_exp_stride); lens.push_back(down_exp_stride);
        }
        prefetcher_.prefetch_ranges(addrs.data(), lens.data(), static_cast<int>(addrs.size()));
    }

    shexp_gate_buf_.resize(static_cast<size_t>(n_tokens) * n_ff_sh);
    shexp_up_buf_.resize(static_cast<size_t>(n_tokens) * n_ff_sh);
    shexp_out_buf_.resize(static_cast<size_t>(n_tokens) * n_embd);
    shexp_q8_buf_.resize(static_cast<size_t>(n_tokens) * (n_ff_sh / QK_K));
    matmul_quant(pool, *lw.ffn_gate_shexp, x_in, x_q8_buf_.data(), shexp_gate_buf_.data(), n_tokens, scratch_gemm_);
    matmul_quant(pool, *lw.ffn_up_shexp,   x_in, x_q8_buf_.data(), shexp_up_buf_.data(),   n_tokens, scratch_gemm_);
    for (int32_t t = 0; t < n_tokens; ++t) {
        float* gb = shexp_gate_buf_.data() + t * n_ff_sh;
        const float* ub = shexp_up_buf_.data() + t * n_ff_sh;
        for (int r = 0; r < n_ff_sh; ++r) gb[r] = silu_f32(gb[r]) * ub[r];
        quantize_row_q8_K(gb, shexp_q8_buf_.data() + t * (n_ff_sh / QK_K), n_ff_sh);
    }
    matmul_quant(pool, *lw.ffn_down_shexp, shexp_gate_buf_.data(), shexp_q8_buf_.data(), shexp_out_buf_.data(), n_tokens, scratch_gemm_);

    const float* sh_gate_w = static_cast<const float*>(lw.ffn_gate_inp_shexp->data);
    for (int32_t t = 0; t < n_tokens; ++t) {
        const float g_sc = sigmoid_f32(vec_dot_f32(sh_gate_w, x_in + t * n_embd, n_embd));
        const float* sho = shexp_out_buf_.data() + t * n_embd;
        float* xout = x_out + t * n_embd;
        for (int r = 0; r < n_embd; ++r) xout[r] = g_sc * sho[r];
    }

    const int n_act = static_cast<int>(active_experts_.size());
    exp_slice_off_.resize(n_act + 1);
    exp_q8_ptrs_.resize(total_slots);
    int32_t cur_off = 0;
    for (int a = 0; a < n_act; ++a) {
        exp_slice_off_[a] = cur_off;
        for (const auto& item : exp_buckets_[active_experts_[a]]) {
            exp_q8_ptrs_[cur_off++] = x_q8_buf_.data() + item.tok * nb_embd;
        }
    }
    exp_slice_off_[n_act] = cur_off;

    constexpr int kExpTokTile = 64;
    const int64_t n_tiles_exp = n_ff_exp / 4;
    pool.parallel_for(static_cast<int64_t>(n_act) * n_tiles_exp, 2, [&](int, int64_t ti0, int64_t ti1) {
        float g_out[kExpTokTile * 4], u_out[kExpTokTile * 4];
        for (int64_t tile = ti0; tile < ti1; ++tile) {
            const int a = static_cast<int>(tile / n_tiles_exp);
            const int e = active_experts_[a];
            const int r = static_cast<int>((tile % n_tiles_exp) * 4);
            const auto& bucket = exp_buckets_[e];
            const int nbk = static_cast<int>(bucket.size());
            const BlockQ8_K* const* q8_slice = exp_q8_ptrs_.data() + exp_slice_off_[a];
            const uint8_t* g_ptr = gate_base + e * gate_exp_stride + r * gate_row_bytes;
            const uint8_t* u_ptr = up_base   + e * up_exp_stride   + r * up_row_bytes;
            for (int t0 = 0; t0 < nbk; t0 += kExpTokTile) {
                const int nt = std::min(kExpTokTile, nbk - t0);
                gemm_4rows_tokens(lw.ffn_gate_exps->type, g_ptr, q8_slice + t0, nt, n_embd, g_out);
                gemm_4rows_tokens(lw.ffn_up_exps->type,   u_ptr, q8_slice + t0, nt, n_embd, u_out);
                for (int b = 0; b < nt; ++b) {
                    float* dst = exp_hidden_.data() + static_cast<size_t>(bucket[t0 + b].slot) * n_ff_exp + r;
                    for (int j = 0; j < 4; ++j) dst[j] = silu_f32(g_out[b * 4 + j]) * u_out[b * 4 + j];
                }
            }
        }
    });

    pool.parallel_for(total_slots, 8, [&](int, int64_t s0, int64_t s1) {
        for (int64_t s = s0; s < s1; ++s) {
            quantize_row_q8_K(exp_hidden_.data() + s * n_ff_exp, exp_q8_buf_.data() + s * nb_ff, n_ff_exp);
        }
    });

    for (int a = 0; a < n_act; ++a) {
        int32_t off = exp_slice_off_[a];
        for (const auto& item : exp_buckets_[active_experts_[a]]) {
            exp_q8_ptrs_[off++] = exp_q8_buf_.data() + item.slot * nb_ff;
        }
    }

    exp_down_acc_.resize(static_cast<size_t>(total_slots) * n_embd);
    const int64_t n_tiles_down = n_embd / 4;
    pool.parallel_for(static_cast<int64_t>(n_act) * n_tiles_down, 2, [&](int, int64_t ti0, int64_t ti1) {
        float d_out[kExpTokTile * 4];
        for (int64_t tile = ti0; tile < ti1; ++tile) {
            const int a = static_cast<int>(tile / n_tiles_down);
            const int e = active_experts_[a];
            const int r = static_cast<int>((tile % n_tiles_down) * 4);
            const auto& bucket = exp_buckets_[e];
            const int nbk = static_cast<int>(bucket.size());
            const BlockQ8_K* const* q8_slice = exp_q8_ptrs_.data() + exp_slice_off_[a];
            const uint8_t* d_ptr = down_base + e * down_exp_stride + r * down_row_bytes;
            for (int t0 = 0; t0 < nbk; t0 += kExpTokTile) {
                const int nt = std::min(kExpTokTile, nbk - t0);
                gemm_4rows_tokens(lw.ffn_down_exps->type, d_ptr, q8_slice + t0, nt, n_ff_exp, d_out);
                for (int b = 0; b < nt; ++b) {
                    const float w = bucket[t0 + b].weight;
                    float* dst = exp_down_acc_.data() + static_cast<size_t>(bucket[t0 + b].slot) * n_embd + r;
                    for (int j = 0; j < 4; ++j) dst[j] = w * d_out[b * 4 + j];
                }
            }
        }
    });

    pool.parallel_for(n_tokens, 4, [&](int, int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            float* xo = x_out + t * n_embd;
            const float* base = exp_down_acc_.data() + static_cast<size_t>(t) * n_used * n_embd;
            int r = 0;
            for (; r + 4 <= n_embd; r += 4) {
                float32x4_t acc = vld1q_f32(xo + r);
                for (int k = 0; k < n_used; ++k) {
                    acc = vaddq_f32(acc, vld1q_f32(base + static_cast<size_t>(k) * n_embd + r));
                }
                vst1q_f32(xo + r, acc);
            }
            for (; r < n_embd; ++r) {
                float sum = xo[r];
                for (int k = 0; k < n_used; ++k) {
                    sum += base[static_cast<size_t>(k) * n_embd + r];
                }
                xo[r] = sum;
            }
        }
    });
}

void Qwen4ExpModel::forward(M4ThreadPool& pool,
                             Qwen4State& state,
                             const int32_t* tokens,
                             int32_t n_tokens,
                             std::vector<float>& out_logits) {
    if (n_tokens <= 0) return;
    const auto& p = gguf_->params();
    const int n_embd = static_cast<int>(p.n_embd);  // 2048
    const int hc     = static_cast<int>(p.hc_mult); // 4
    const int hc_dim = hc * n_embd;                 // 8192

    state.ensure_kv_capacity(state.n_past + n_tokens);

    // Precompute & async-prefetch cold Q5_0 PLE rows right now so layer 0 compute overlaps NVMe page-in!
    if (per_layer_token_embd_) {
        compute_ple_row_indices(state, tokens, n_tokens);
        if (prefetcher_.enabled() && n_tokens == 1) {
            const size_t ple_rb = gguf_tensor_nbytes(per_layer_token_embd_->type, p.ple_n_embd, 1, 1, 1);
            const uint8_t* base = static_cast<const uint8_t*>(per_layer_token_embd_->data);
            const void* addrs[32];
            size_t lens[32];
            const int cnt = std::min<int>(static_cast<int>(ple_row_idx_.size()), 32);
            for (int i = 0; i < cnt; ++i) {
                addrs[i] = base + static_cast<size_t>(ple_row_idx_[i]) * ple_rb;
                lens[i]  = ple_rb;
            }
            prefetcher_.prefetch_ranges(addrs, lens, cnt);
        }
    }

    res_hc_.resize(static_cast<size_t>(n_tokens) * hc_dim);
    layer_mixed_.resize(static_cast<size_t>(n_tokens) * n_embd);
    block_out_.resize(static_cast<size_t>(n_tokens) * n_embd);
    hc_inject_.resize(static_cast<size_t>(n_tokens) * hc);

    // Token embedding lookup + replicate across all 4 Hyper-Connection streams
    const size_t embd_row_bytes = gguf_tensor_nbytes(token_embd_->type, n_embd, 1, 1, 1);
    const uint8_t* embd_base = static_cast<const uint8_t*>(token_embd_->data);
    std::vector<float> tmp_tok(n_embd);
    for (int32_t t = 0; t < n_tokens; ++t) {
        const uint8_t* row = embd_base + static_cast<size_t>(tokens[t]) * embd_row_bytes;
        if (token_embd_->type == TensorType::Q4_K) {
            dequant_row_q4_K(reinterpret_cast<const BlockQ4_K*>(row), tmp_tok.data(), n_embd);
        } else if (token_embd_->type == TensorType::Q6_K) {
            dequant_row_q6_K(reinterpret_cast<const BlockQ6_K*>(row), tmp_tok.data(), n_embd);
        } else if (token_embd_->type == TensorType::F32) {
            std::memcpy(tmp_tok.data(), row, static_cast<size_t>(n_embd) * sizeof(float));
        }
        float* dst = res_hc_.data() + static_cast<size_t>(t) * hc_dim;
        for (int c = 0; c < hc; ++c) {
            std::memcpy(dst + c * n_embd, tmp_tok.data(), static_cast<size_t>(n_embd) * sizeof(float));
        }
    }

    const bool trace = (std::getenv("QWEN4_TRACE") != nullptr);
    auto trace_stats = [&](const char* tag, int il, const float* ptr, int n) {
        if (!trace) return;
        double s2 = 0.0;
        float mn = ptr[0], mx = ptr[0];
        int nans = 0;
        for (int i = 0; i < n; ++i) {
            float v = ptr[i];
            if (std::isnan(v) || std::isinf(v)) { ++nans; continue; }
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            s2 += static_cast<double>(v) * v;
        }
        std::fprintf(stderr, "TRACE %s il=%d n_tok=%d n=%d rms=%.4f min=%.4f max=%.4f nan=%d\n",
                     tag, il, n_tokens, n, std::sqrt(s2 / std::max(1, n - nans)), mn, mx, nans);
    };

    trace_stats("embd", -1, res_hc_.data(), hc_dim);

    const bool prof = (std::getenv("QWEN4_PROF") != nullptr);
    double t_ple = 0, t_hc = 0, t_dn = 0, t_attn = 0, t_moe = 0, t_lm = 0;
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    const int32_t pos_start = state.n_past;
    for (uint32_t il = 0; il < p.n_layer; ++il) {
        const auto& lw = layers_[il];
        const int sub = layer_sub_idx_[il];

        if (lw.has_ple) {
            double tp0 = prof ? now_ms() : 0;
            run_ple_module(pool, lw, state, n_tokens, res_hc_.data());
            if (prof) t_ple += now_ms() - tp0;
            trace_stats("after_ple", static_cast<int>(il), res_hc_.data(), hc_dim);
        }

        double th0 = prof ? now_ms() : 0;
        run_hc_mix(pool, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_down,
                   lw.hc_attn_inject, lw.hc_attn_up, res_hc_.data(), n_tokens,
                   layer_mixed_.data(), hc_inject_.data());
        if (prof) t_hc += now_ms() - th0;
        trace_stats("hc_attn_mix", static_cast<int>(il), layer_mixed_.data(), n_embd);

        double tm0 = prof ? now_ms() : 0;
        if (lw.is_recurrent) {
            run_deltanet_layer(pool, lw, state.delta[sub], layer_mixed_.data(), block_out_.data(), n_tokens);
            if (prof) t_dn += now_ms() - tm0;
        } else {
            run_attention_layer(pool, lw, state.kv[sub], layer_mixed_.data(), block_out_.data(), n_tokens, pos_start);
            if (prof) t_attn += now_ms() - tm0;
        }
        trace_stats("mixer_out", static_cast<int>(il), block_out_.data(), n_embd);

        double th1 = prof ? now_ms() : 0;
        run_hc_combine(block_out_.data(), hc_inject_.data(), n_tokens, res_hc_.data());
        run_hc_mix(pool, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_down,
                   lw.hc_ffn_inject, lw.hc_ffn_up, res_hc_.data(), n_tokens,
                   layer_mixed_.data(), hc_inject_.data());
        if (prof) t_hc += now_ms() - th1;
        trace_stats("hc_ffn_mix", static_cast<int>(il), layer_mixed_.data(), n_embd);

        double tf0 = prof ? now_ms() : 0;
        run_moe_layer(pool, lw, layer_mixed_.data(), block_out_.data(), n_tokens);
        if (prof) t_moe += now_ms() - tf0;
        trace_stats("moe_out", static_cast<int>(il), block_out_.data(), n_embd);

        double th2 = prof ? now_ms() : 0;
        run_hc_combine(block_out_.data(), hc_inject_.data(), n_tokens, res_hc_.data());
        if (prof) t_hc += now_ms() - th2;
        trace_stats("res_hc", static_cast<int>(il), res_hc_.data(), hc_dim);
    }

    state.n_past += n_tokens;
    for (int32_t t = 0; t < n_tokens; ++t) {
        state.cached_tokens.push_back(tokens[t]);
    }

    double tlm0 = prof ? now_ms() : 0;
    const float* last_hc = res_hc_.data() + static_cast<size_t>(n_tokens - 1) * hc_dim;
    run_hc_mix(pool, output_hc_norm_, nullptr, output_hc_down_, nullptr, output_hc_up_,
               last_hc, 1, layer_mixed_.data(), nullptr);

    x_q8_buf_.resize(n_embd / QK_K);
    quantize_row_q8_K(layer_mixed_.data(), x_q8_buf_.data(), n_embd);

    out_logits.resize(p.n_vocab);
    matvec_quant(pool, *output_, x_q8_buf_.data(), layer_mixed_.data(), out_logits.data());
    if (prof) {
        t_lm = now_ms() - tlm0;
        double tot = t_ple + t_hc + t_dn + t_attn + t_moe + t_lm;
        std::fprintf(stderr, "PROF n_tok=%d pos=%d total=%.1fms (hc=%.1f ple=%.1f dn=%.1f attn=%.1f moe=%.1f lm=%.1f)\n",
                     n_tokens, pos_start, tot, t_hc, t_ple, t_dn, t_attn, t_moe, t_lm);
    }
}

} // namespace qwen4m4
