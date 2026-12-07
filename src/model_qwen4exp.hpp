#pragma once

#include "gguf.hpp"
#include "m4_pool.hpp"
#include "quant_m4.hpp"

#include <cstdint>
#include <vector>

namespace qwen4m4 {

struct DeltaState {
    std::vector<float> conv_state; // [ssm_d_conv - 1, conv_channels]
    std::vector<float> ssm_state;  // [num_v_heads, head_v_dim, head_v_dim]
};

struct AttnKVCache {
    std::vector<uint16_t> k_cache;   // [max_seq, n_head_kv * head_dim] IEEE FP16
    std::vector<uint16_t> v_cache;   // [max_seq, n_head_kv * head_dim] IEEE FP16
    std::vector<float>    idx_k_raw; // [max_seq, idx_dim] unpooled indexer keys
    std::vector<float>    idx_k_pool;// [max_seq / kpool, idx_dim] pooled + normed + RoPEd keys
    int32_t capacity = 0;
};

struct CheckpointSnapshot {
    int32_t n_past = 0;
    std::vector<int32_t> tokens;
    std::vector<DeltaState> delta_states;
    std::vector<float> ple_conv_state;
};

struct Qwen4State {
    std::vector<DeltaState> delta;
    std::vector<AttnKVCache> kv;
    std::vector<float> ple_conv_state; // [(ple_conv_kernel - 1) * ple_ngram_size, hc_mult * n_embd] -> 9 * 8192 floats
    std::vector<int32_t> cached_tokens;
    std::vector<CheckpointSnapshot> checkpoints;

    int32_t n_past = 0;
    int32_t max_ctx = 131072;
    int32_t n_head_kv = 2;
    int32_t head_dim = 256;
    int32_t idx_dim = 128;
    int32_t kpool = 4;
    int32_t ple_hist = 9;
    int32_t hc_dim = 8192;
    int32_t max_checkpoints = 4;

    void init(const ModelParams& p, int32_t init_kv_cap = 4096, int32_t max_ctx_in = 131072);
    void reset();
    void ensure_kv_capacity(int32_t needed_len);
    void save_checkpoint(const std::vector<int32_t>& prompt_tokens);
    int32_t match_prefix_and_restore(const std::vector<int32_t>& prompt_tokens);
};

struct LayerWeights {
    bool is_recurrent = false;
    bool has_ple = false;
    uint32_t compress_ratio = 4;

    // Hyper-connections (attn & ffn)
    const TensorInfo* hc_attn_norm = nullptr;
    const TensorInfo* hc_attn_down_inject = nullptr;
    const TensorInfo* hc_attn_down = nullptr;
    const TensorInfo* hc_attn_inject = nullptr;
    const TensorInfo* hc_attn_up = nullptr;

    const TensorInfo* hc_ffn_norm = nullptr;
    const TensorInfo* hc_ffn_down_inject = nullptr;
    const TensorInfo* hc_ffn_down = nullptr;
    const TensorInfo* hc_ffn_inject = nullptr;
    const TensorInfo* hc_ffn_up = nullptr;

    // PLE (only blk.1)
    const TensorInfo* ple_key = nullptr;
    const TensorInfo* ple_value = nullptr;
    const TensorInfo* ple_norm_key = nullptr;
    const TensorInfo* ple_norm_query = nullptr;
    const TensorInfo* ple_norm_conv = nullptr;
    const TensorInfo* ple_conv1d = nullptr;

    // Recurrent (Gated DeltaNet)
    const TensorInfo* attn_qkv_gate = nullptr;
    const TensorInfo* attn_qkv = nullptr;
    const TensorInfo* attn_gate = nullptr;
    const TensorInfo* ssm_beta_alpha = nullptr;
    const TensorInfo* ssm_beta = nullptr;
    const TensorInfo* ssm_alpha = nullptr;
    const TensorInfo* ssm_conv1d = nullptr;
    const TensorInfo* ssm_dt_bias = nullptr;
    const TensorInfo* ssm_a = nullptr;
    const TensorInfo* ssm_norm = nullptr;
    const TensorInfo* ssm_out = nullptr;

    // Full QSA Attention + Indexer
    const TensorInfo* attn_q = nullptr;
    const TensorInfo* attn_k = nullptr;
    const TensorInfo* attn_v = nullptr;
    const TensorInfo* attn_q_norm = nullptr;
    const TensorInfo* attn_k_norm = nullptr;
    const TensorInfo* attn_output = nullptr;
    const TensorInfo* index_q_proj = nullptr;
    const TensorInfo* index_k_proj = nullptr;
    const TensorInfo* index_q_norm = nullptr;
    const TensorInfo* index_k_norm = nullptr;

    // MoE + Shared Expert
    const TensorInfo* ffn_gate_inp = nullptr;
    const TensorInfo* ffn_gate_exps = nullptr;
    const TensorInfo* ffn_up_exps = nullptr;
    const TensorInfo* ffn_down_exps = nullptr;
    const TensorInfo* ffn_gate_inp_shexp = nullptr;
    const TensorInfo* ffn_gate_shexp = nullptr;
    const TensorInfo* ffn_up_shexp = nullptr;
    const TensorInfo* ffn_down_shexp = nullptr;
};

class Qwen4ExpModel {
public:
    bool init(const GGUFFile& gguf, bool enable_prefetch = true);

    void forward(M4ThreadPool& pool,
                 Qwen4State& state,
                 const int32_t* tokens,
                 int32_t n_tokens,
                 std::vector<float>& out_logits);

    const ModelParams& params() const { return gguf_->params(); }

private:
    void compute_ple_row_indices(const Qwen4State& state, const int32_t* tokens, int32_t n_tokens);
    void run_hc_mix(M4ThreadPool& pool,
                    const TensorInfo* w_norm,
                    const TensorInfo* w_down_inject,
                    const TensorInfo* w_down,
                    const TensorInfo* w_inject,
                    const TensorInfo* w_up,
                    const float* res_hc,
                    int32_t n_tokens,
                    float* out_mixed,
                    float* out_inject);
    void run_hc_combine(const float* block_out, const float* inject, int32_t n_tokens, float* res_hc);
    void run_ple_module(M4ThreadPool& pool, const LayerWeights& lw, Qwen4State& state, int32_t n_tokens, float* res_hc);
    void run_deltanet_layer(M4ThreadPool& pool, const LayerWeights& lw, DeltaState& dstate,
                            const float* x_in, float* x_out, int32_t n_tokens);
    void run_attention_layer(M4ThreadPool& pool, const LayerWeights& lw, AttnKVCache& kv,
                             const float* x_in, float* x_out, int32_t n_tokens, int32_t pos_start);
    void run_moe_layer(M4ThreadPool& pool, const LayerWeights& lw,
                       const float* x_in, float* x_out, int32_t n_tokens);

    const GGUFFile* gguf_ = nullptr;
    AsyncExpertPrefetcher prefetcher_;

    const TensorInfo* token_embd_ = nullptr;
    const TensorInfo* per_layer_token_embd_ = nullptr;
    const TensorInfo* output_hc_norm_ = nullptr;
    const TensorInfo* output_hc_down_ = nullptr;
    const TensorInfo* output_hc_up_ = nullptr;
    const TensorInfo* output_ = nullptr;

    std::vector<LayerWeights> layers_;
    std::vector<int> layer_sub_idx_;

    // Pre-allocated scratch buffers (zero decode allocs)
    std::vector<float> res_hc_;
    std::vector<float> layer_mixed_;
    std::vector<float> block_out_;
    std::vector<float> hc_normed_;
    std::vector<float> hc_lo_inject_;
    std::vector<float> hc_lo_;
    std::vector<float> hc_inject_;
    std::vector<float> hc_gate_;
    std::vector<float> hc_exp_tmp_;

    std::vector<uint64_t> ple_row_idx_;
    std::vector<float> ple_emb_;
    std::vector<float> ple_key_;
    std::vector<float> ple_val_;
    std::vector<float> ple_qnorm_;
    std::vector<float> ple_gated_;
    std::vector<float> ple_conv_in_;
    std::vector<float> ple_conv_out_;

    std::vector<float> scratch_gemm_;
    std::vector<float> qkvz_buf_;
    std::vector<float> ba_buf_;
    std::vector<float> conv_out_;
    std::vector<float> dn_out_;
    std::vector<float> z_buf_;
    std::vector<float> q_full_buf_;
    std::vector<float> q_buf_;
    std::vector<float> gate_buf_;
    std::vector<float> k_buf_;
    std::vector<float> v_buf_;
    std::vector<float> attn_out_;
    std::vector<float> idx_q_buf_;
    std::vector<float> idx_k_buf_;
    std::vector<float> idx_scores_;
    std::vector<int32_t> idx_sel_;
    std::vector<int32_t> idx_order_;
    std::vector<float> kv_f32_k_;
    std::vector<float> kv_f32_v_;
    std::vector<float> amx_scores_;
    std::vector<float> amx_q_grp_;
    std::vector<float> amx_o_grp_;

    std::vector<float> attn_split_m_;
    std::vector<float> attn_split_l_;
    std::vector<float> attn_split_o_;
    std::vector<float> attn_split_sc_;
    std::vector<float> attn_split_ex_;

    std::vector<float> router_logits_;
    std::vector<float> exp_hidden_;
    std::vector<float> shexp_gate_buf_;
    std::vector<float> shexp_up_buf_;
    std::vector<float> shexp_out_buf_;
    std::vector<float> exp_down_acc_;
    std::vector<BlockQ8_K> x_q8_buf_;
    std::vector<BlockQ8_K> exp_q8_buf_;
    std::vector<BlockQ8_K> shexp_q8_buf_;

    struct ExpAssign {
        int32_t tok;
        float weight;
        int32_t slot;
    };
    std::vector<std::vector<ExpAssign>> exp_buckets_;
    std::vector<int32_t> active_experts_;
    std::vector<int32_t> exp_slice_off_;
    std::vector<const BlockQ8_K*> exp_q8_ptrs_;
};

} // namespace qwen4m4
