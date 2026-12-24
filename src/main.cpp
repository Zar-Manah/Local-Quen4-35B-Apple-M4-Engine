#include "gguf.hpp"
#include "m4_pool.hpp"
#include "model_qwen4exp.hpp"
#include "quant_m4.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace qwen4m4;

namespace {

std::atomic<bool> g_interrupted{false};
std::atomic<bool> g_generating{false};
std::atomic<bool> g_use_ansi_out{false};

bool should_use_ansi(int fd) {
    if (::isatty(fd) == 0) return false;
    const char* no_color = std::getenv("NO_COLOR");
    if (no_color && *no_color != '\0') return false;
    const char* term = std::getenv("TERM");
    if (term && std::string(term) == "dumb") return false;
    return true;
}

void sigint_handler(int) {
    if (g_generating.load(std::memory_order_relaxed)) {
        g_interrupted.store(true, std::memory_order_relaxed);
    } else {
        if (g_use_ansi_out.load(std::memory_order_relaxed)) {
            static constexpr char kReset[] = "\x1b[0m\n";
            const ssize_t rc = ::write(STDOUT_FILENO, kReset, sizeof(kReset) - 1);
            (void)rc;
        }
        std::_Exit(0);
    }
}

void print_usage() {
    std::fprintf(stderr,
        "Local-Quen4-35B-Apple-M4-Engine: Standalone C++20 Apple Silicon Engine for Qwen4-35B-A3B\n"
        "Usage: Local-Quen4-35B-Apple-M4-Engine [options]\n"
        "  -m, --model PATH         GGUF model path (default: ./, ./models/, or ~/Models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf)\n"
        "  --verify-quant           Run self-test on Q3_K, Q4_K, Q5_0, Q6_K, BF16, F16 GQA & AMX kernels\n"
        "  --bench [N_PP N_TG]      Run deterministic prefill+decode benchmark (default: 512 64)\n"
        "  --bench-long CTX         Benchmark prefill+decode at large context (e.g., 4096)\n"
        "  --server                 Start OpenAI-compatible HTTP server\n"
        "  --host IP                Bind host (default: 127.0.0.1)\n"
        "  --port N                 HTTP port (default: 8080)\n"
        "  --chat                   Interactive terminal chat (with Ctrl+C safe interrupt & local tools)\n"
        "  --no-tools               Disable local file/bash tools in --chat mode\n"
        "  --tools                  Enable local file/bash tools in --chat mode (default)\n"
        "  -p, --prompt TEXT        Single prompt completion\n"
        "  --raw                    Do not wrap -p prompt in ChatML template\n"
        "  --dump-tokens            Print exact prompt token IDs to stderr\n"
        "  -t, --threads N          Worker threads (default: 8)\n"
        "  --prefetch-threads N     Async NVMe prefetcher (0=off, default: 2)\n"
        "  -c, --ctx, --ctx-size N  Max context size (default: 131072)\n"
        "  -n, --max-tokens N       Max generated tokens (-1 = unlimited, default: -1)\n"
        "  --temp F                 Temperature (default: 0.6; use 0 for greedy)\n"
        "  --top-k N                Top-k (default: 20)\n"
        "  --top-p F                Top-p (default: 0.95)\n"
        "  --min-p F                Min-p (default: 0.0; e.g. 0.05 enables)\n"
        "  --repeat-penalty F       Repeat penalty over last N tokens (default: 1.0)\n"
        "  --presence-penalty F     Presence penalty over last N tokens (default: 0.0)\n"
        "  --frequency-penalty F    Frequency penalty over last N tokens (default: 0.0)\n"
        "  --repeat-last-n N        Recent token penalty window (default: 64)\n"
        "  --seed N                 RNG seed (default: 0=random)\n"
        "  --no-think               Disable thinking (effort=off)\n"
        "  --effort LEVEL           Reasoning effort: off | low | high | xhigh (default: high)\n"
        "  --separate-reasoning     Emit reasoning_content separately from content in OpenAI JSON/SSE\n"
        "  --verbose                Log generated tokens to stderr in server mode\n"
        "  --checkpoints N          Max in-RAM DeltaNet/PLE prefix checkpoints (default: 4)\n"
        "  --no-warm                Skip startup hot-backbone fault-in\n"
        "  --no-mlock               Do not mlock hot backbone (~2.25 GiB) in RAM\n"
        "  --mlock, --pin-hot       Keep hot backbone pinned in RAM (default on M4 16GB)\n"
        "  --no-prefetch            Disable async NVMe expert/PLE prefetcher\n"
        "\nInteractive --chat commands:\n"
        "  /help                    Show interactive chat commands\n"
        "  /reset, /clear           Clear conversation & KV/DeltaNet/PLE prefix cache\n"
        "  /think, /nothink         Enable (high) or disable (off) reasoning\n"
        "  /effort LEVEL            Set reasoning effort (off | low | high | xhigh)\n"
        "  /tools on, /tools off    Toggle local write_file/read_file/bash tools\n"
        "  /exit, /quit             Exit chat (or type exit / quit)\n"
        "\nEnvironment:\n"
        "  NO_COLOR                 Disable ANSI colors in interactive --chat mode\n");
}

std::string default_model_path() {
    const std::string fname = "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf";
    if (std::filesystem::exists(fname)) return fname;
    if (std::filesystem::exists("models/" + fname)) return "models/" + fname;
    const char* home = std::getenv("HOME");
    if (home && *home) return std::string(home) + "/Models/" + fname;
    return fname;
}

std::string expand_user_path(const std::string& p) {
    if (!p.empty() && p[0] == '~') {
        const char* home = std::getenv("HOME");
        if (home) return std::string(home) + p.substr(1);
    }
    return p;
}

const std::vector<std::string>& builtin_chat_tools() {
    static const std::vector<std::string> tools = {
        R"json({"type":"function","function":{"name":"write_file","description":"Write or overwrite a file on disk with full content.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File path (supports ~)"},"content":{"type":"string","description":"Complete file content"}},"required":["path","content"]}}})json",
        R"json({"type":"function","function":{"name":"read_file","description":"Read a text file from disk.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File path (supports ~)"}},"required":["path"]}}})json",
        R"json({"type":"function","function":{"name":"bash","description":"Execute a shell command in zsh (e.g. ls, python3, open <file>).","parameters":{"type":"object","properties":{"command":{"type":"string","description":"Shell command to run"}},"required":["command"]}}})json"
    };
    return tools;
}

std::string run_local_tool(const ChatToolCall& tc) {
    auto fields = parse_json_object_fields(tc.arguments_json);
    auto get_arg = [&](const std::string& k) -> std::string {
        for (const auto& [fk, fv] : fields) {
            if (fk == k) return fv;
        }
        return "";
    };

    if (tc.name == "read_file") {
        std::string path = expand_user_path(get_arg("path"));
        if (path.empty()) return "Error: missing path";
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return "Error: cannot open file " + path;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        std::string s = ss.str();
        if (s.size() > 65536) {
            s.resize(65536);
            s += "\n... [truncated]";
        }
        return s;
    } else if (tc.name == "write_file") {
        std::string raw_path = get_arg("path");
        std::string content = get_arg("content");
        if (raw_path.empty()) return "Error: missing path";
        std::string path = expand_user_path(raw_path);
        try {
            std::filesystem::path fp(path);
            if (fp.has_parent_path()) std::filesystem::create_directories(fp.parent_path());
            std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
            if (!ofs) return "Error: cannot write file " + path;
            ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
            return "Successfully wrote " + std::to_string(content.size()) + " bytes to " + path;
        } catch (const std::exception& e) {
            return std::string("Error: ") + e.what();
        }
    } else if (tc.name == "bash") {
        std::string cmd = get_arg("command");
        if (cmd.empty()) return "Error: missing command";
        std::string esc;
        for (char c : cmd) {
            if (c == '\'') esc += "'\\''";
            else esc.push_back(c);
        }
        std::string full = "/bin/zsh -c '" + esc + "' </dev/null 2>&1";
        FILE* pipe = ::popen(full.c_str(), "r");
        if (!pipe) return "Error: popen failed";
        std::string out;
        char buf[4096];
        while (size_t n = std::fread(buf, 1, sizeof(buf), pipe)) {
            if (out.size() < 16384) out.append(buf, n);
        }
        int status = ::pclose(pipe);
        int rc = WIFEXITED(status) ? WEXITSTATUS(status) : status;
        return "exit_code=" + std::to_string(rc) + (out.empty() ? "" : "\n" + out);
    }
    return "Error: unknown tool " + tc.name;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path = default_model_path();
    std::string host = "127.0.0.1";
    std::string prompt;
    std::string effort = "high";
    int port = 8080;
    int threads = 8;
    int32_t max_ctx = 131072;
    int32_t max_checkpoints = 4;
    int bench_pp = 512;
    int bench_tg = 64;
    int32_t bench_long_ctx = 0;

    bool do_verify = false;
    bool do_bench = false;
    bool do_server = false;
    bool do_chat = false;
    bool enable_tools = true;
    bool raw_prompt = false;
    bool dump_tokens = false;
    bool enable_thinking = true;
    bool inline_think = true;
    bool verbose = false;
    bool warm_hot = true;
    bool pin_hot = true;
    bool enable_prefetch = true;

    SamplingParams sp;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing argument for %s\n", opt);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "--verify-quant") do_verify = true;
        else if (a == "--bench") {
            do_bench = true;
            if (i + 2 < argc && argv[i + 1][0] != '-' && argv[i + 2][0] != '-') {
                bench_pp = std::atoi(argv[++i]);
                bench_tg = std::atoi(argv[++i]);
            }
        }
        else if (a == "--bench-long") bench_long_ctx = std::atoi(need("--bench-long"));
        else if (a == "--server") do_server = true;
        else if (a == "--host") host = need("--host");
        else if (a == "--port") port = std::atoi(need("--port"));
        else if (a == "--chat") do_chat = true;
        else if (a == "--tools") enable_tools = true;
        else if (a == "--no-tools") enable_tools = false;
        else if (a == "-m" || a == "--model") model_path = need("-m");
        else if (a == "-p" || a == "--prompt") prompt = need("-p");
        else if (a == "--raw") raw_prompt = true;
        else if (a == "--dump-tokens") dump_tokens = true;
        else if (a == "-t" || a == "--threads") threads = std::atoi(need("-t"));
        else if (a == "--prefetch-threads") enable_prefetch = (std::atoi(need("--prefetch-threads")) > 0);
        else if (a == "-c" || a == "--ctx" || a == "--ctx-size") max_ctx = std::atoi(need("-c"));
        else if (a == "-n" || a == "--max-tokens") sp.max_tokens = std::atoi(need("-n"));
        else if (a == "--temp") sp.temperature = std::strtof(need("--temp"), nullptr);
        else if (a == "--top-k") sp.top_k = std::atoi(need("--top-k"));
        else if (a == "--top-p") sp.top_p = std::strtof(need("--top-p"), nullptr);
        else if (a == "--min-p") sp.min_p = std::strtof(need("--min-p"), nullptr);
        else if (a == "--repeat-penalty") sp.repeat_penalty = std::strtof(need("--repeat-penalty"), nullptr);
        else if (a == "--presence-penalty") sp.presence_penalty = std::strtof(need("--presence-penalty"), nullptr);
        else if (a == "--frequency-penalty") sp.frequency_penalty = std::strtof(need("--frequency-penalty"), nullptr);
        else if (a == "--repeat-last-n") sp.repeat_last_n = std::atoi(need("--repeat-last-n"));
        else if (a == "--seed") sp.seed = static_cast<uint32_t>(std::strtoul(need("--seed"), nullptr, 10));
        else if (a == "--pp") bench_pp = std::atoi(need("--pp"));
        else if (a == "--tg") bench_tg = std::atoi(need("--tg"));
        else if (a == "--no-think") { enable_thinking = false; effort = "off"; }
        else if (a == "--effort") {
            effort = need("--effort");
            if (effort == "off") enable_thinking = false;
        }
        else if (a == "--separate-reasoning") inline_think = false;
        else if (a == "--verbose") verbose = true;
        else if (a == "--checkpoints") max_checkpoints = std::atoi(need("--checkpoints"));
        else if (a == "--no-warm") warm_hot = false;
        else if (a == "--no-mlock") pin_hot = false;
        else if (a == "--mlock" || a == "--pin-hot") pin_hot = true;
        else if (a == "--no-prefetch") enable_prefetch = false;
        else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return 1;
        }
    }

    if (sp.temperature < 0.0f) sp.temperature = 0.6f;

    if (do_verify) {
        const bool ok_quant = verify_quant_kernels();
        const bool ok_srv = verify_server_and_sampler_logic();
        const bool ok = ok_quant && ok_srv;
        std::printf("Local-Quen4-35B-Apple-M4-Engine self-test (Q3_K, Q4_K, Q5_0, Q6_K, BF16, Q8_K, F16-GQA: %s | JsonParser, ToolArgs, MinP/Penalties: %s): %s\n",
                    ok_quant ? "PASS" : "FAIL", ok_srv ? "PASS" : "FAIL", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    if (!do_server && !do_bench && bench_long_ctx <= 0 && !do_chat && prompt.empty()) {
        print_usage();
        return 0;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    GGUFFile gguf;
    if (!gguf.load(model_path, warm_hot, pin_hot)) return 1;

    Qwen4Tokenizer tok;
    tok.init(gguf.tokenizer(), gguf.params());

    M4ThreadPool pool(threads);
    Qwen4ExpModel model;
    if (!model.init(gguf, enable_prefetch)) return 1;
    auto t_load1 = std::chrono::steady_clock::now();
    const double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();
    const bool use_ansi_out = should_use_ansi(STDOUT_FILENO);
    const bool use_ansi_err = should_use_ansi(STDERR_FILENO);
    const bool clean_chat_ui = do_chat && prompt.empty() && use_ansi_out;

    if (!clean_chat_ui) {
        std::fprintf(stderr,
            "Local-Quen4-35B-Apple-M4-Engine loaded in %.2fs | threads=%d | hot=%.2f GiB | cold(NVMe MADV_RANDOM)=%.2f GiB | ctx=%d\n",
            load_s, pool.num_threads(),
            static_cast<double>(gguf.hot_bytes()) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(gguf.cold_bytes()) / (1024.0 * 1024.0 * 1024.0),
            max_ctx);
    }

    if (do_server) {
        Qwen4Server server(model, tok, pool, max_ctx, max_checkpoints, inline_think, verbose);
        return server.listen_and_serve(host, port) ? 0 : 1;
    }

    if (do_bench) {
        Qwen4State state;
        state.init(model.params(), std::max(4096, bench_pp + bench_tg + 64), max_ctx);
        std::vector<float> logits;

        // Warmup run (1 token + 1 decode) to populate instruction/TLB caches cleanly
        int32_t warm_tok = 760;
        model.forward(pool, state, &warm_tok, 1, logits);
        state.reset();

        std::vector<int32_t> pp_toks(bench_pp, 760);
        for (int i = 0; i < bench_pp; ++i) pp_toks[i] = 760 + (i % 500);

        auto tp0 = std::chrono::steady_clock::now();
        constexpr int32_t kChunk = 1024;
        for (int32_t off = 0; off < bench_pp; off += kChunk) {
            int32_t n = std::min(kChunk, bench_pp - off);
            model.forward(pool, state, pp_toks.data() + off, n, logits);
        }
        auto tp1 = std::chrono::steady_clock::now();

        SamplingParams greedy;
        greedy.temperature = 0.0f;
        greedy.top_p = 1.0f;
        greedy.top_k = 1;
        greedy.min_p = 0.0f;
        greedy.max_tokens = bench_tg;
        greedy.seed = 42;
        std::mt19937 rng(42);
        auto tg0 = std::chrono::steady_clock::now();
        for (int step = 0; step < bench_tg; ++step) {
            int32_t nxt = sample_token(logits, greedy, rng);
            model.forward(pool, state, &nxt, 1, logits);
        }
        auto tg1 = std::chrono::steady_clock::now();

        const double dt_pp = std::chrono::duration<double>(tp1 - tp0).count();
        const double dt_tg = std::chrono::duration<double>(tg1 - tg0).count();
        std::printf("BENCH pp%d=%.2f t/s (%.2f s) | tg%d=%.2f t/s (%.2f ms/tok)\n",
                    bench_pp, bench_pp / dt_pp, dt_pp,
                    bench_tg, bench_tg / dt_tg, (dt_tg * 1000.0) / bench_tg);
        return 0;
    }

    if (bench_long_ctx > 0) {
        Qwen4State state;
        state.init(model.params(), bench_long_ctx + 128, std::max(max_ctx, bench_long_ctx + 128));
        std::vector<float> logits;

        std::vector<int32_t> long_toks(bench_long_ctx);
        for (int32_t i = 0; i < bench_long_ctx; ++i) long_toks[i] = 760 + (i % 1000);

        auto tp0 = std::chrono::steady_clock::now();
        constexpr int32_t kChunk = 1024;
        for (int32_t off = 0; off < bench_long_ctx; off += kChunk) {
            int32_t n = std::min(kChunk, bench_long_ctx - off);
            model.forward(pool, state, long_toks.data() + off, n, logits);
        }
        auto tp1 = std::chrono::steady_clock::now();

        SamplingParams greedy;
        greedy.temperature = 0.0f;
        greedy.top_p = 1.0f;
        greedy.top_k = 1;
        greedy.min_p = 0.0f;
        greedy.max_tokens = 32;
        greedy.seed = 42;
        std::mt19937 rng(42);
        auto tg0 = std::chrono::steady_clock::now();
        for (int step = 0; step < 32; ++step) {
            int32_t nxt = sample_token(logits, greedy, rng);
            model.forward(pool, state, &nxt, 1, logits);
        }
        auto tg1 = std::chrono::steady_clock::now();

        const double dt_pp = std::chrono::duration<double>(tp1 - tp0).count();
        const double dt_tg = std::chrono::duration<double>(tg1 - tg0).count();
        std::printf("BENCH_LONG ctx=%d (QSA sparse active=%s): pp=%.2f t/s (%.2fs) | tg32=%.2f t/s (%.2f ms/tok)\n",
                    bench_long_ctx, (bench_long_ctx >= 2051 ? "YES" : "NO"),
                    bench_long_ctx / dt_pp, dt_pp,
                    32.0 / dt_tg, (dt_tg * 1000.0) / 32.0);
        return 0;
    }

    if (do_chat) {
        std::signal(SIGINT, sigint_handler);
        g_use_ansi_out.store(use_ansi_out, std::memory_order_relaxed);
        const char* c_you    = use_ansi_out ? "\x1b[1mYou > \x1b[0m"                          : "You > ";
        const char* c_think  = use_ansi_out ? "\x1b[1;90mThinking > \x1b[0;90m"               : "Thinking > ";
        const char* c_answer = use_ansi_out ? "\x1b[1;38;5;110mAnswer > \x1b[0;38;5;110m"     : "Answer > ";
        const char* c_meta_o = use_ansi_out ? "\x1b[38;5;131m" : "";
        const char* c_reset  = use_ansi_out ? "\x1b[0m"        : "";
        const char* c_meta_e = use_ansi_err ? "\x1b[38;5;131m" : "";
        const char* c_rst_e  = use_ansi_err ? "\x1b[0m"        : "";
        const std::vector<std::string> empty_tools;
        std::vector<std::string> tools_raw = enable_tools ? builtin_chat_tools() : empty_tools;

        Qwen4State state;
        state.init(model.params(), 4096, max_ctx);
        state.max_checkpoints = max_checkpoints;
        std::vector<ChatMessage> history;
        std::vector<int32_t> live_tokens;
        std::string session_sig;
        bool live_needs_close_think = false;
        bool live_ends_with_im_end = false;
        int32_t live_unfed_token = -1;
        std::mt19937 rng(sp.seed ? sp.seed : std::random_device{}());
        std::vector<float> logits;

        auto make_sig = [&]() {
            return effort + "|" + (enable_thinking ? "1" : "0") + "|" + (enable_tools ? "1" : "0");
        };

        auto append_str = [&](std::vector<int32_t>& dst, const std::string& s, bool parse_special) {
            auto ids = tok.encode(s, parse_special);
            dst.insert(dst.end(), ids.begin(), ids.end());
        };

        auto run_chat_turn = [&](const std::string& user_line) {
            const size_t prev_hist_len = history.size();
            const std::vector<int32_t> prev_live_tokens = live_tokens;
            const bool prev_needs_close_think = live_needs_close_think;
            const bool prev_ends_with_im_end = live_ends_with_im_end;
            const int32_t prev_unfed_token = live_unfed_token;

            history.push_back({"user", user_line, "", "", {}});
            const std::string cur_sig = make_sig();
            if (live_tokens.empty() || cur_sig != session_sig) {
                const std::vector<std::string>& cur_tools = enable_tools ? tools_raw : empty_tools;
                std::string formatted = tok.format_chat(history, cur_tools, true, true, enable_thinking, effort);
                live_tokens = tok.encode(formatted);
                session_sig = cur_sig;
            } else {
                if (live_unfed_token >= 0) {
                    live_tokens.push_back(live_unfed_token);
                }
                std::string pre_user;
                if (live_needs_close_think) pre_user += "</think>";
                if (!live_ends_with_im_end) pre_user += "<|im_end|>\n";
                pre_user += "<|im_start|>user\n";
                append_str(live_tokens, pre_user, true);
                // Never parse special control tokens inside arbitrary user payloads.
                append_str(live_tokens, user_line, false);
                std::string post_user = "<|im_end|>\n<|im_start|>assistant\n<think>";
                if (!enable_thinking || effort == "off") post_user += "</think>";
                append_str(live_tokens, post_user, true);
            }
            live_unfed_token = -1;
            live_needs_close_think = false;
            live_ends_with_im_end = false;

            constexpr int kMaxToolRounds = 32;
            for (int tool_round = 0; tool_round < kMaxToolRounds; ++tool_round) {
                if (static_cast<int32_t>(live_tokens.size()) >= max_ctx) {
                    std::fprintf(stderr, "\n%s[Local-Quen4-35B-Apple-M4-Engine: context full (%zu >= %d); use /reset or higher -c]%s\n",
                                 c_meta_e, live_tokens.size(), max_ctx, c_rst_e);
                    if (tool_round == 0) {
                        history.resize(prev_hist_len);
                        live_tokens = prev_live_tokens;
                        live_needs_close_think = prev_needs_close_think;
                        live_ends_with_im_end = prev_ends_with_im_end;
                        live_unfed_token = prev_unfed_token;
                    } else {
                        live_tokens.clear();
                    }
                    break;
                }
                int32_t matched = state.match_prefix_and_restore(live_tokens);
                int32_t n_eval  = static_cast<int32_t>(live_tokens.size()) - matched;
                if (n_eval >= 256) {
                    std::fprintf(stderr, "\n%s[prefilling %d tokens (cached=%d)...]%s\n", c_meta_e, n_eval, matched, c_rst_e);
                    std::fflush(stderr);
                }

                auto t0 = std::chrono::steady_clock::now();
                constexpr int32_t kChunk = 1024;
                for (int32_t off = matched; off < static_cast<int32_t>(live_tokens.size()); off += kChunk) {
                    int32_t n = std::min(kChunk, static_cast<int32_t>(live_tokens.size()) - off);
                    model.forward(pool, state, live_tokens.data() + off, n, logits);
                }
                state.save_checkpoint(live_tokens);
                auto t1 = std::chrono::steady_clock::now();

                g_interrupted.store(false, std::memory_order_relaxed);
                g_generating.store(true, std::memory_order_relaxed);

                std::string raw_gen;
                int32_t gen_tokens = 0;
                int32_t last_printed_id = -1;
                bool closed_think = (!enable_thinking || effort == "off");
                std::vector<int32_t> recent;
                if (sp.repeat_last_n > 0) {
                    const size_t tail = std::min<size_t>(live_tokens.size(), static_cast<size_t>(sp.repeat_last_n));
                    recent.assign(live_tokens.end() - static_cast<ptrdiff_t>(tail), live_tokens.end());
                }
                const int32_t avail_ctx = std::max<int32_t>(1, state.max_ctx - state.n_past);
                const int32_t limit = (sp.max_tokens > 0) ? std::min(sp.max_tokens, avail_ctx) : avail_ctx;

                bool skip_leading_nl = true;
                bool last_char_nl = false;
                if (!closed_think) {
                    std::printf("\n%s", c_think);
                } else {
                    std::printf("\n%s", c_answer);
                }
                std::fflush(stdout);

                for (int32_t step = 0; step < limit; ++step) {
                    if (g_interrupted.load(std::memory_order_relaxed)) break;
                    int32_t next_id = sample_token(logits, sp, rng, recent.data(), recent.size());
                    if (tok.is_eos(next_id)) {
                        if (gen_tokens == 0) {
                            std::fprintf(stderr, "\n%s[Local-Quen4-35B-Apple-M4-Engine: immediate EOS at token 0, id=%d]%s\n",
                                         c_meta_e, next_id, c_rst_e);
                        }
                        break;
                    }
                    ++gen_tokens;
                    recent.push_back(next_id);
                    std::string piece = tok.decode_token(next_id);
                    raw_gen += piece;
                    bool is_think_end_tok = false;
                    if (!closed_think) {
                        const size_t scan_from = raw_gen.size() > 16 ? raw_gen.size() - 16 : 0;
                        if (next_id == tok.think_end_id() || piece == "</think>") {
                            closed_think = true;
                            is_think_end_tok = true;
                            std::printf("%s%s", last_char_nl ? "\n" : "\n\n", c_answer);
                            std::fflush(stdout);
                            skip_leading_nl = true;
                            last_char_nl = false;
                        } else if (raw_gen.find("</think>", scan_from) != std::string::npos) {
                            closed_think = true;
                            std::printf("%s%s", last_char_nl ? "\n" : "\n\n", c_answer);
                            std::fflush(stdout);
                            skip_leading_nl = true;
                            last_char_nl = false;
                        }
                    }
                    if (!is_think_end_tok) {
                        if (skip_leading_nl) {
                            size_t start = 0;
                            while (start < piece.size() && (piece[start] == '\n' || piece[start] == '\r')) ++start;
                            if (start < piece.size()) {
                                skip_leading_nl = false;
                                std::fwrite(piece.data() + start, 1, piece.size() - start, stdout);
                                std::fflush(stdout);
                                last_char_nl = (piece.back() == '\n');
                            }
                        } else if (!piece.empty()) {
                            std::fwrite(piece.data(), 1, piece.size(), stdout);
                            std::fflush(stdout);
                            last_char_nl = (piece.back() == '\n');
                        }
                    }
                    if (step + 1 < limit && !g_interrupted.load(std::memory_order_relaxed)) {
                        model.forward(pool, state, &next_id, 1, logits);
                        last_printed_id = -1;
                        if (next_id == tok.think_end_id()) {
                            state.save_checkpoint(state.cached_tokens);
                        }
                    } else {
                        last_printed_id = next_id;
                    }
                }
                std::printf("%s%s", last_char_nl ? "" : "\n", c_reset);
                std::fflush(stdout);
                g_generating.store(false, std::memory_order_relaxed);
                const bool was_interrupted = g_interrupted.exchange(false, std::memory_order_relaxed);
                state.save_checkpoint(state.cached_tokens);
                live_tokens = state.cached_tokens;
                live_unfed_token = last_printed_id;
                live_needs_close_think = !closed_think;
                live_ends_with_im_end = false;

                auto t2 = std::chrono::steady_clock::now();
                double dt_pre = std::chrono::duration<double>(t1 - t0).count();
                double dt_dec = std::chrono::duration<double>(t2 - t1).count();
                std::fprintf(stderr, "\n%s[prefill=%d (cached=%d) %.2f t/s | decode=%d %.2f t/s%s]%s\n",
                             c_meta_e, n_eval, matched, dt_pre > 0 ? n_eval / dt_pre : 0.0,
                             gen_tokens, dt_dec > 0 ? gen_tokens / dt_dec : 0.0,
                             was_interrupted ? " | INTERRUPTED" : "", c_rst_e);
                std::fflush(stderr);

                ParsedOutput po = parse_qwen4_output(raw_gen, enable_thinking && effort != "off");
                history.push_back({"assistant", po.content, po.reasoning_content, "", po.tool_calls});
                if (was_interrupted) break;

                if (sp.max_tokens > 0 && gen_tokens == sp.max_tokens) {
                    std::fprintf(stderr, "%s[Local-Quen4-35B-Apple-M4-Engine: warning — max token limit reached (%d)]%s\n",
                                 c_meta_e, sp.max_tokens, c_rst_e);
                }
                if (enable_tools && po.tool_calls.empty() &&
                    raw_gen.find("<tool_call>") != std::string::npos &&
                    raw_gen.find("</tool_call>") == std::string::npos) {
                    std::fprintf(stderr, "%s[Local-Quen4-35B-Apple-M4-Engine: warning — truncated <tool_call> missing closing </tool_call>]%s\n",
                                 c_meta_e, c_rst_e);
                }
                if (!enable_tools || po.tool_calls.empty()) break;

                if (live_unfed_token >= 0) {
                    live_tokens.push_back(live_unfed_token);
                    live_unfed_token = -1;
                }
                std::string pre_tool;
                if (live_needs_close_think) pre_tool += "</think>";
                pre_tool += "<|im_end|>\n";
                append_str(live_tokens, pre_tool, true);
                for (const auto& tc : po.tool_calls) {
                    std::string out = run_local_tool(tc);
                    std::fprintf(stderr, "%s[tool %s] -> %s%s\n", c_meta_e, tc.name.c_str(),
                                 out.substr(0, std::min<size_t>(out.size(), 180)).c_str(), c_rst_e);
                    history.push_back({"tool", out, "", tc.id, {}});
                    append_str(live_tokens, "<|im_start|>tool\n", true);
                    // Prevent literal <|im_end|>/<tool_call> in read_file/bash output from breaking ChatML.
                    append_str(live_tokens, out, false);
                    append_str(live_tokens, "\n<|im_end|>\n", true);
                }
                if (tool_round + 1 < kMaxToolRounds) {
                    std::string next_asst = "<|im_start|>assistant\n<think>";
                    if (!enable_thinking || effort == "off") next_asst += "</think>";
                    append_str(live_tokens, next_asst, true);
                    live_ends_with_im_end = false;
                } else {
                    std::fprintf(stderr, "%s[Local-Quen4-35B-Apple-M4-Engine: tool round cap reached (%d)]%s\n",
                                 c_meta_e, kMaxToolRounds, c_rst_e);
                    live_ends_with_im_end = true;
                }
                live_needs_close_think = false;
            }
        };

        if (!prompt.empty()) {
            run_chat_turn(prompt);
            return 0;
        }

        if (clean_chat_ui) {
            std::printf("\x1b[2J\x1b[3J\x1b[H");
            std::fflush(stdout);
        } else {
            std::printf("Local-Quen4-35B-Apple-M4-Engine interactive chat ready (%s, type 'exit' or 'quit' to stop; Ctrl+C interrupts reply).\n",
                        enable_tools ? "tools enabled: write_file/read_file/bash" : "tools disabled");
        }
        std::string line;
        bool first_turn = true;
        for (;;) {
            std::printf("%s%s", (clean_chat_ui && first_turn) ? "" : "\n", c_you);
            std::fflush(stdout);
            first_turn = false;
            if (!std::getline(std::cin, line)) {
                if (use_ansi_out) {
                    std::printf("%s\n", c_reset);
                    std::fflush(stdout);
                }
                break;
            }
            if (use_ansi_out) {
                std::printf("%s", c_reset);
                std::fflush(stdout);
            }
            if (line == "exit" || line == "quit" || line == "/exit" || line == "/quit") break;
            if (line == "/help") {
                std::printf("%s[/help | /reset | /clear | /think | /nothink | /effort off|low|high|xhigh | /tools on|off | /exit | /quit]%s\n",
                            c_meta_o, c_reset);
                continue;
            }
            if (line == "/reset" || line == "/clear") {
                history.clear();
                live_tokens.clear();
                session_sig.clear();
                live_needs_close_think = false;
                live_ends_with_im_end = false;
                live_unfed_token = -1;
                state.reset();
                std::printf("%s[Conversation & prefix cache cleared]%s\n", c_meta_o, c_reset);
                continue;
            }
            if (line == "/think")   { enable_thinking = true; effort = "high"; continue; }
            if (line == "/nothink") { enable_thinking = false; effort = "off"; continue; }
            if (line == "/tools on")  { enable_tools = true;  tools_raw = builtin_chat_tools(); std::printf("%s[Tools enabled]%s\n", c_meta_o, c_reset); continue; }
            if (line == "/tools off") { enable_tools = false; std::printf("%s[Tools disabled]%s\n", c_meta_o, c_reset); continue; }
            if (line.rfind("/effort ", 0) == 0) {
                effort = line.substr(8);
                enable_thinking = (effort != "off");
                continue;
            }
            if (line.empty()) continue;
            run_chat_turn(line);
        }
        return 0;
    }

    if (prompt.empty()) {
        print_usage();
        return 0;
    }

    std::string final_prompt = prompt;
    if (!raw_prompt && prompt.find("<|im_start|>") == std::string::npos) {
        std::vector<ChatMessage> msgs = {{"user", prompt, "", "", {}}};
        final_prompt = tok.format_chat(msgs, {}, true, true, enable_thinking, effort);
    }

    const std::vector<int32_t> ptoks = tok.encode(final_prompt);
    if (dump_tokens) {
        std::fprintf(stderr, "Prompt tokens (%zu):", ptoks.size());
        for (int32_t id : ptoks) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
    }
    if (static_cast<int32_t>(ptoks.size()) >= max_ctx) {
        std::fprintf(stderr, "Local-Quen4-35B-Apple-M4-Engine: prompt length (%zu) >= max_ctx (%d); raise -c\n",
                     ptoks.size(), max_ctx);
        return 1;
    }

    Qwen4State state;
    const int32_t cap_hint = std::min<int32_t>(max_ctx,
        static_cast<int32_t>(ptoks.size()) + (sp.max_tokens > 0 ? sp.max_tokens : 2048) + 64);
    state.init(model.params(), std::max<int32_t>(4096, cap_hint), max_ctx);
    std::vector<float> logits;

    auto t0 = std::chrono::steady_clock::now();
    constexpr int32_t kChunk = 1024;
    for (int32_t off = 0; off < static_cast<int32_t>(ptoks.size()); off += kChunk) {
        int32_t n = std::min(kChunk, static_cast<int32_t>(ptoks.size()) - off);
        model.forward(pool, state, ptoks.data() + off, n, logits);
    }
    auto t1 = std::chrono::steady_clock::now();

    std::mt19937 rng(sp.seed ? sp.seed : std::random_device{}());
    const int32_t avail_ctx = std::max<int32_t>(1, state.max_ctx - state.n_past);
    const int32_t limit = (sp.max_tokens > 0) ? std::min(sp.max_tokens, avail_ctx) : avail_ctx;
    int32_t gen_tokens = 0;
    std::vector<int32_t> gen_ids;
    gen_ids.reserve(std::min<int32_t>(limit, 4096));
    std::vector<int32_t> recent;
    if (sp.repeat_last_n > 0) {
        const size_t tail = std::min<size_t>(ptoks.size(), static_cast<size_t>(sp.repeat_last_n));
        recent.assign(ptoks.end() - static_cast<ptrdiff_t>(tail), ptoks.end());
    }

    for (int32_t step = 0; step < limit; ++step) {
        int32_t next_id = sample_token(logits, sp, rng, recent.data(), recent.size());
        if (tok.is_eos(next_id)) break;
        gen_ids.push_back(next_id);
        recent.push_back(next_id);
        ++gen_tokens;
        std::string piece = tok.decode_token(next_id);
        std::printf("%s", piece.c_str());
        std::fflush(stdout);
        if (step + 1 < limit) {
            model.forward(pool, state, &next_id, 1, logits);
        }
    }
    std::printf("\n");
    auto t2 = std::chrono::steady_clock::now();
    const double dt_pre = std::chrono::duration<double>(t1 - t0).count();
    const double dt_dec = std::chrono::duration<double>(t2 - t1).count();
    std::fprintf(stderr, "Local-Quen4-35B-Apple-M4-Engine: prefill=%zu tok (%.2fs, %.2f t/s) | decode=%d tok (%.2fs, %.2f t/s)\n",
                 ptoks.size(), dt_pre, dt_pre > 0 ? ptoks.size() / dt_pre : 0.0,
                 gen_tokens, dt_dec, dt_dec > 0 ? gen_tokens / dt_dec : 0.0);
    if (dump_tokens) {
        std::fprintf(stderr, "Generated IDs (%zu):", gen_ids.size());
        for (int32_t id : gen_ids) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
    }

    return 0;
}
