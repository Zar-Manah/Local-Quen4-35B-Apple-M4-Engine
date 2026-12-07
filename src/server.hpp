#pragma once

#include "m4_pool.hpp"
#include "model_qwen4exp.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace qwen4m4 {

struct SamplingParams {
    float temperature = 0.6f;
    float top_p = 0.95f;
    int32_t top_k = 20;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int32_t repeat_last_n = 64;
    int32_t max_tokens = -1;
    uint32_t seed = 0;
};

struct ParsedOutput {
    std::string reasoning_content;
    std::string content;
    std::vector<ChatToolCall> tool_calls;
};

int32_t sample_token(const std::vector<float>& logits,
                     const SamplingParams& sp,
                     std::mt19937& rng,
                     const int32_t* recent_tokens = nullptr,
                     size_t n_recent = 0);
ParsedOutput parse_qwen4_output(const std::string& raw, bool started_in_think);
std::vector<std::pair<std::string, std::string>> parse_json_object_fields(const std::string& json_str);
bool verify_server_and_sampler_logic();

class Qwen4Server {
public:
    Qwen4Server(Qwen4ExpModel& model,
                const Qwen4Tokenizer& tok,
                M4ThreadPool& pool,
                int32_t max_ctx = 131072,
                int32_t max_checkpoints = 4,
                bool inline_think = true,
                bool verbose_tokens = false);

    bool listen_and_serve(const std::string& host, int port);

private:
    void handle_client(int client_fd);

    Qwen4ExpModel& model_;
    const Qwen4Tokenizer& tok_;
    M4ThreadPool& pool_;
    Qwen4State state_;
    bool inline_think_ = true;
    bool verbose_tokens_ = false;
};

} // namespace qwen4m4
