#include "gguf.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace qwen4m4 {

namespace {

enum class GGUFValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct Cursor {
    const uint8_t* ptr;
    const uint8_t* end;

    void require_bytes(size_t n) const {
        if (static_cast<size_t>(end - ptr) < n) {
            throw std::runtime_error("Unexpected EOF while parsing GGUF header");
        }
    }

    template <typename T>
    T read() {
        require_bytes(sizeof(T));
        T v;
        std::memcpy(&v, ptr, sizeof(T));
        ptr += sizeof(T);
        return v;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        require_bytes(static_cast<size_t>(len));
        std::string s(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
        ptr += len;
        return s;
    }

    uint64_t read_u_any(GGUFValType t) {
        switch (t) {
            case GGUFValType::UINT8:  return read<uint8_t>();
            case GGUFValType::INT8:   return static_cast<uint64_t>(read<int8_t>());
            case GGUFValType::UINT16: return read<uint16_t>();
            case GGUFValType::INT16:  return static_cast<uint64_t>(read<int16_t>());
            case GGUFValType::UINT32: return read<uint32_t>();
            case GGUFValType::INT32:  return static_cast<uint64_t>(read<int32_t>());
            case GGUFValType::UINT64: return read<uint64_t>();
            case GGUFValType::INT64:  return static_cast<uint64_t>(read<int64_t>());
            case GGUFValType::BOOL:   return read<uint8_t>() ? 1 : 0;
            default: throw std::runtime_error("Unexpected GGUF integer value type");
        }
    }

    float read_f_any(GGUFValType t) {
        switch (t) {
            case GGUFValType::FLOAT32: return read<float>();
            case GGUFValType::FLOAT64: return static_cast<float>(read<double>());
            case GGUFValType::UINT32:  return static_cast<float>(read<uint32_t>());
            case GGUFValType::INT32:   return static_cast<float>(read<int32_t>());
            default: throw std::runtime_error("Unexpected GGUF float value type");
        }
    }

    void skip_val(GGUFValType t) {
        switch (t) {
            case GGUFValType::UINT8:
            case GGUFValType::INT8:
            case GGUFValType::BOOL:    require_bytes(1); ptr += 1; break;
            case GGUFValType::UINT16:
            case GGUFValType::INT16:   require_bytes(2); ptr += 2; break;
            case GGUFValType::UINT32:
            case GGUFValType::INT32:
            case GGUFValType::FLOAT32: require_bytes(4); ptr += 4; break;
            case GGUFValType::UINT64:
            case GGUFValType::INT64:
            case GGUFValType::FLOAT64: require_bytes(8); ptr += 8; break;
            case GGUFValType::STRING: {
                uint64_t len = read<uint64_t>();
                require_bytes(static_cast<size_t>(len));
                ptr += len;
                break;
            }
            case GGUFValType::ARRAY: {
                auto et = static_cast<GGUFValType>(read<uint32_t>());
                uint64_t len = read<uint64_t>();
                if (et == GGUFValType::UINT8 || et == GGUFValType::INT8 || et == GGUFValType::BOOL) {
                    require_bytes(static_cast<size_t>(len));
                    ptr += len;
                } else if (et == GGUFValType::UINT16 || et == GGUFValType::INT16) {
                    require_bytes(static_cast<size_t>(len) * 2);
                    ptr += len * 2;
                } else if (et == GGUFValType::UINT32 || et == GGUFValType::INT32 || et == GGUFValType::FLOAT32) {
                    require_bytes(static_cast<size_t>(len) * 4);
                    ptr += len * 4;
                } else if (et == GGUFValType::UINT64 || et == GGUFValType::INT64 || et == GGUFValType::FLOAT64) {
                    require_bytes(static_cast<size_t>(len) * 8);
                    ptr += len * 8;
                } else {
                    for (uint64_t i = 0; i < len; ++i) skip_val(et);
                }
                break;
            }
        }
    }
};

std::pair<size_t, size_t> type_block_info(TensorType type) {
    switch (type) {
        case TensorType::F32:  return {1, 4};
        case TensorType::F16:  return {1, 2};
        case TensorType::BF16: return {1, 2};
        case TensorType::Q4_0: return {32, 18};
        case TensorType::Q5_0: return {32, 22};
        case TensorType::Q8_0: return {32, 34};
        case TensorType::Q6_0: return {32, 26};
        case TensorType::Q2_K: return {256, 84};
        case TensorType::Q3_K: return {256, 110};
        case TensorType::Q4_K: return {256, 144};
        case TensorType::Q5_K: return {256, 176};
        case TensorType::Q6_K: return {256, 210};
        case TensorType::Q8_K: return {256, 292};
    }
    throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(static_cast<uint32_t>(type)));
}

} // namespace

size_t gguf_tensor_nbytes(TensorType type, uint64_t ne0, uint64_t ne1, uint64_t ne2, uint64_t ne3) {
    auto [bs, tb] = type_block_info(type);
    const size_t row_bytes = (static_cast<size_t>(ne0) / bs) * tb;
    return row_bytes * static_cast<size_t>(ne1) * static_cast<size_t>(ne2) * static_cast<size_t>(ne3);
}

GGUFFile::~GGUFFile() {
    close();
}

void GGUFFile::close() {
    if (mmap_addr_ != nullptr && mmap_addr_ != MAP_FAILED) {
        munmap(mmap_addr_, file_size_);
    }
    mmap_addr_ = nullptr;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    tensors_.clear();
    index_.clear();
}

bool GGUFFile::load(const std::string& path, bool warm_hot, bool pin_hot) {
    close();

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        std::fprintf(stderr, "Local-Quen4-35B-Apple-M4-Engine: failed to open %s\n", path.c_str());
        return false;
    }

    struct stat st{};
    if (fstat(fd_, &st) != 0) {
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);

#ifdef __APPLE__
    // Disable global sequential readahead on the file descriptor so cold PLE & expert seeks read minimum pages;
    // hot backbone tensors explicitly request MADV_WILLNEED below.
    fcntl(fd_, F_RDAHEAD, 0);
#endif

    mmap_addr_ = mmap(nullptr, file_size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (mmap_addr_ == MAP_FAILED) {
        mmap_addr_ = nullptr;
        close();
        return false;
    }

    const uint8_t* base = static_cast<const uint8_t*>(mmap_addr_);
    Cursor cur{base, base + file_size_};

    uint8_t magic[4];
    for (int i = 0; i < 4; ++i) magic[i] = cur.read<uint8_t>();
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "Local-Quen4-35B-Apple-M4-Engine: invalid GGUF magic\n");
        close();
        return false;
    }

    uint32_t version = cur.read<uint32_t>();
    if (version != 3) {
        std::fprintf(stderr, "Local-Quen4-35B-Apple-M4-Engine: unsupported GGUF version %u\n", version);
        close();
        return false;
    }

    uint64_t n_tensors = cur.read<uint64_t>();
    uint64_t n_kv      = cur.read<uint64_t>();
    uint64_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = cur.read_str();
        auto vtype = static_cast<GGUFValType>(cur.read<uint32_t>());

        if (key == "general.alignment") {
            alignment = cur.read_u_any(vtype);
        } else if (key == "general.architecture") {
            std::string arch = cur.read_str();
            if (arch != "qwen4exp") {
                std::fprintf(stderr, "Local-Quen4-35B-Apple-M4-Engine: expected qwen4exp, got %s\n", arch.c_str());
                close();
                return false;
            }
        } else if (key == "general.sampling.temp") {
            params_.default_temp = cur.read_f_any(vtype);
        } else if (key == "general.sampling.top_p") {
            params_.default_top_p = cur.read_f_any(vtype);
        } else if (key == "general.sampling.top_k") {
            params_.default_top_k = static_cast<int32_t>(cur.read_u_any(vtype));
        } else if (key == "general.sampling.min_p") {
            params_.default_min_p = cur.read_f_any(vtype);
        } else if (key == "qwen4exp.block_count") {
            params_.n_layer = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.nextn_predict_layers") {
            params_.n_nextn = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.context_length") {
            params_.n_ctx_train = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.embedding_length") {
            params_.n_embd = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.attention.head_count") {
            params_.n_head = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.attention.head_count_kv") {
            params_.n_head_kv = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.attention.key_length") {
            params_.n_embd_head_k = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.attention.value_length") {
            params_.n_embd_head_v = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.attention.layer_norm_rms_epsilon") {
            params_.rms_eps = cur.read_f_any(vtype);
        } else if (key == "qwen4exp.expert_count") {
            params_.n_expert = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.expert_used_count") {
            params_.n_expert_used = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.expert_feed_forward_length") {
            params_.n_ff_exp = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.expert_shared_feed_forward_length") {
            params_.n_ff_shexp = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.ssm.conv_kernel") {
            params_.ssm_d_conv = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.ssm.state_size") {
            params_.ssm_d_state = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.ssm.group_count") {
            params_.ssm_n_group = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.ssm.time_step_rank") {
            params_.ssm_dt_rank = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.ssm.inner_size") {
            params_.ssm_d_inner = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.full_attention_interval") {
            params_.full_attn_interval = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if ((key == "qwen4exp.attention.recurrent_layers" || key == "qwen4exp.recurrent_layers") && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            params_.recurrent_layers.resize(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) params_.recurrent_layers[j] = (cur.read_u_any(et) != 0);
        } else if ((key == "qwen4exp.attention.compress_ratios" || key == "qwen4exp.compress_ratios") && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            params_.compress_ratios.resize(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) params_.compress_ratios[j] = static_cast<uint32_t>(cur.read_u_any(et));
        } else if (key == "qwen4exp.attention.indexer.head_count" || key == "qwen4exp.indexer.head_count") {
            params_.indexer_n_head = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.attention.indexer.key_length" || key == "qwen4exp.indexer.key_length") {
            params_.indexer_head_dim = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.attention.indexer.top_k" || key == "qwen4exp.indexer.top_k") {
            params_.indexer_top_k = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.hyper_connection.count") {
            params_.hc_mult = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.hyper_connection.low_rank") {
            params_.hc_low_rank = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.ple.layers" && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            params_.ple_layers.resize(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) params_.ple_layers[j] = static_cast<uint32_t>(cur.read_u_any(et));
        } else if (key == "qwen4exp.ple.ngram_size") {
            params_.ple_ngram_size = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.ple.heads_per_ngram") {
            params_.ple_heads_per_ngram = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.ple.conv_kernel") {
            params_.ple_conv_kernel = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.ple.eos_token_id") {
            params_.ple_eos_token_id = static_cast<int32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.ple.image_token_id") {
            params_.ple_image_token_id = static_cast<int32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.embedding_length_per_layer_input" || key == "qwen4exp.ple.embedding_length_per_layer_input") {
            params_.ple_n_embd = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.ple.head_offsets" && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            params_.ple_head_offsets.resize(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) params_.ple_head_offsets[j] = cur.read_u_any(et);
        } else if (key == "qwen4exp.ple.head_vocab_sizes" && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            params_.ple_head_vocab_sizes.resize(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) params_.ple_head_vocab_sizes[j] = cur.read_u_any(et);
        } else if (key == "qwen4exp.ple.layer_multipliers" && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            params_.ple_layer_multipliers.resize(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) params_.ple_layer_multipliers[j] = cur.read_u_any(et);
        } else if (key == "qwen4exp.rope.dimension_count") {
            params_.n_rot = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen4exp.rope.freq_base") {
            params_.rope_freq_base = cur.read_f_any(vtype);
        } else if (key == "qwen4exp.rope.dimension_sections" && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            for (uint64_t j = 0; j < n; ++j) {
                uint64_t val = cur.read_u_any(et);
                if (j < 4) params_.rope_sections[j] = static_cast<int32_t>(val);
            }
        } else if (key == "tokenizer.ggml.pre" && vtype == GGUFValType::STRING) {
            tok_.pre_type = cur.read_str();
        } else if (key == "tokenizer.ggml.eos_token_id") {
            params_.eos_token_id = static_cast<int32_t>(cur.read_u_any(vtype));
        } else if (key == "tokenizer.ggml.bos_token_id") {
            params_.bos_token_id = static_cast<int32_t>(cur.read_u_any(vtype));
        } else if (key == "tokenizer.ggml.padding_token_id") {
            params_.pad_token_id = static_cast<int32_t>(cur.read_u_any(vtype));
        } else if (key == "tokenizer.ggml.add_bos_token") {
            tok_.add_bos = (cur.read_u_any(vtype) != 0);
        } else if (key == "tokenizer.ggml.add_eos_token") {
            tok_.add_eos = (cur.read_u_any(vtype) != 0);
        } else if (key == "tokenizer.ggml.clean_spaces") {
            tok_.clean_spaces = (cur.read_u_any(vtype) != 0);
        } else if (key == "tokenizer.chat_template" && vtype == GGUFValType::STRING) {
            tok_.chat_template = cur.read_str();
        } else if (key == "tokenizer.ggml.tokens" && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            (void)et;
            tok_.tokens.reserve(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) tok_.tokens.push_back(cur.read_str());
            params_.n_vocab = static_cast<uint32_t>(n);
        } else if (key == "tokenizer.ggml.token_type" && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            tok_.token_types.reserve(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) tok_.token_types.push_back(static_cast<int32_t>(cur.read_u_any(et)));
        } else if (key == "tokenizer.ggml.merges" && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            (void)et;
            tok_.merges.reserve(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) tok_.merges.push_back(cur.read_str());
        } else {
            cur.skip_val(vtype);
        }
    }

    if (params_.n_nextn > 0 && params_.n_layer > params_.n_nextn) {
        params_.n_layer -= params_.n_nextn;
    }

    tensors_.reserve(static_cast<size_t>(n_tensors));
    index_.reserve(static_cast<size_t>(n_tensors));

    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo ti;
        ti.name = cur.read_str();
        ti.ndim = cur.read<uint32_t>();
        for (uint32_t d = 0; d < ti.ndim && d < 4; ++d) {
            ti.dims[d] = cur.read<uint64_t>();
        }
        for (uint32_t d = 4; d < ti.ndim; ++d) {
            (void)cur.read<uint64_t>();
        }
        ti.type = static_cast<TensorType>(cur.read<uint32_t>());
        ti.offset = cur.read<uint64_t>();
        ti.nbytes = gguf_tensor_nbytes(ti.type, ti.dims[0], ti.dims[1], ti.dims[2], ti.dims[3]);
        bool is_extra_layer = false;
        if (ti.name.rfind("blk.", 0) == 0) {
            const size_t dot = ti.name.find('.', 4);
            if (dot != std::string::npos) {
                char* endp = nullptr;
                const unsigned long blk_idx = std::strtoul(ti.name.c_str() + 4, &endp, 10);
                if (endp == ti.name.c_str() + dot && blk_idx >= params_.n_layer) {
                    is_extra_layer = true;
                }
            }
        }
        ti.is_expert = (ti.name.find("_exps.") != std::string::npos);
        ti.is_cold   = ti.is_expert || is_extra_layer ||
                       (ti.name.find("per_layer_token_embd.") != std::string::npos) ||
                       (ti.name.find("nextn.") != std::string::npos);

        index_[ti.name] = tensors_.size();
        tensors_.push_back(std::move(ti));
    }

    size_t hdr_bytes = static_cast<size_t>(cur.ptr - base);
    data_offset_ = ((hdr_bytes + alignment - 1) / alignment) * alignment;

    hot_bytes_ = 0;
    cold_bytes_ = 0;
    const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));

    std::vector<const TensorInfo*> hot_list;
    hot_list.reserve(tensors_.size());

    for (auto& ti : tensors_) {
        ti.data = base + data_offset_ + ti.offset;
        if (ti.is_cold) {
            cold_bytes_ += ti.nbytes;
            const uintptr_t p0 = reinterpret_cast<uintptr_t>(ti.data) & ~(page_sz - 1);
            const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ti.data) + ti.nbytes + page_sz - 1) & ~(page_sz - 1);
            madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_RANDOM);
        } else {
            hot_bytes_ += ti.nbytes;
            if (warm_hot) {
                const uintptr_t p0 = reinterpret_cast<uintptr_t>(ti.data) & ~(page_sz - 1);
                const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ti.data) + ti.nbytes + page_sz - 1) & ~(page_sz - 1);
                madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_WILLNEED);
                hot_list.push_back(&ti);
            }
        }
    }

    if (warm_hot && !hot_list.empty()) {
        // Parallelize cold NVMe page faults across 4 threads so 2.25 GiB hot backbone loads in <1s
        constexpr int kWarmThreads = 4;
        std::vector<std::thread> warmers;
        warmers.reserve(kWarmThreads);
        for (int wt = 0; wt < kWarmThreads; ++wt) {
            warmers.emplace_back([&, wt]() {
                volatile uint8_t sink = 0;
                for (size_t idx = wt; idx < hot_list.size(); idx += kWarmThreads) {
                    const TensorInfo* t = hot_list[idx];
                    const uintptr_t p0 = reinterpret_cast<uintptr_t>(t->data) & ~(page_sz - 1);
                    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(t->data) + t->nbytes + page_sz - 1) & ~(page_sz - 1);
                    const volatile uint8_t* vp = reinterpret_cast<const volatile uint8_t*>(p0);
                    for (size_t off = 0; off < (p1 - p0); off += page_sz) {
                        sink ^= vp[off];
                    }
                    if (pin_hot) {
                        mlock(reinterpret_cast<const void*>(p0), p1 - p0);
                    }
                }
                (void)sink;
            });
        }
        for (auto& th : warmers) th.join();
    }

    return true;
}

const TensorInfo* GGUFFile::find(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &tensors_[it->second];
}

const TensorInfo& GGUFFile::require(const std::string& name) const {
    const TensorInfo* t = find(name);
    if (!t) {
        throw std::runtime_error("Missing required tensor: " + name);
    }
    return *t;
}

} // namespace qwen4m4
