#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <sstream>

namespace qwen4m4 {

namespace {

std::string encode_utf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

uint32_t decode_utf8_at(const std::string& s, size_t pos, size_t& next_pos) {
    const uint8_t c = static_cast<uint8_t>(s[pos]);
    if (c < 0x80) {
        next_pos = pos + 1;
        return c;
    } else if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        next_pos = pos + 2;
        return ((c & 0x1F) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
    } else if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        next_pos = pos + 3;
        return ((c & 0x0F) << 12) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6) |
               (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
    } else if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        next_pos = pos + 4;
        return ((c & 0x07) << 18) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12) |
               ((static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6) |
               (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
    }
    next_pos = pos + 1;
    return c;
}

bool is_unicode_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0xA0;
}

bool is_unicode_digit(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

bool is_unicode_letter_or_mark(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
    if (cp >= 0xC0 && cp <= 0x2AF && cp != 0xD7 && cp != 0xF7) return true;
    if (cp >= 0x300 && cp <= 0x36F) return true;
    if (cp >= 0x370 && cp <= 0x1FFF) return true;
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
    if (cp >= 0x3040 && cp <= 0x30FF) return true;
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
    return false;
}

std::string trim_str(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

} // namespace

void Qwen4Tokenizer::init(const TokenizerData& data, const ModelParams& params) {
    id_to_token_ = data.tokens;
    token_types_ = data.token_types;
    eos_id_ = params.eos_token_id;
    pad_id_ = params.pad_token_id;
    ignore_merges_ = (data.pre_type == "qwen4" || data.pre_type == "qwen35");

    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(extra++);
        byte_to_gpt2_[b] = encode_utf8(cp);
        gpt2_to_byte_[byte_to_gpt2_[b]] = static_cast<uint8_t>(b);
    }

    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size());
    special_tokens_.clear();

    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        const auto& tk = id_to_token_[i];
        token_to_id_[tk] = static_cast<int32_t>(i);
        const int32_t tt = (i < token_types_.size()) ? token_types_[i] : 1;
        if (tt == 3 || tt == 4) {
            special_tokens_.emplace_back(tk, static_cast<int32_t>(i));
        }
        if (tk == "<|im_start|>") im_start_id_ = static_cast<int32_t>(i);
        else if (tk == "<|im_end|>") im_end_id_ = static_cast<int32_t>(i);
        else if (tk == "<think>") think_start_id_ = static_cast<int32_t>(i);
        else if (tk == "</think>") think_end_id_ = static_cast<int32_t>(i);
    }

    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    merge_ranks_.reserve(data.merges.size());
    for (size_t i = 0; i < data.merges.size(); ++i) {
        merge_ranks_[data.merges[i]] = static_cast<int32_t>(i);
    }
}

std::vector<std::string> Qwen4Tokenizer::pretokenize(const std::string& text) const {
    // Implements Qwen3.5 / Qwen4 regex:
    // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    std::vector<std::string> out;
    const size_t n = text.size();
    size_t i = 0;

    while (i < n) {
        if (text[i] == '\'' && i + 1 < n) {
            char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 1])));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                out.push_back(text.substr(i, 2));
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 2])));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    out.push_back(text.substr(i, 3));
                    i += 3;
                    continue;
                }
            }
        }

        size_t nx = i;
        uint32_t cp = decode_utf8_at(text, i, nx);

        if (is_unicode_letter_or_mark(cp)) {
            size_t j = nx;
            while (j < n) {
                size_t jn = j;
                uint32_t cp2 = decode_utf8_at(text, j, jn);
                if (!is_unicode_letter_or_mark(cp2)) break;
                j = jn;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (cp != '\r' && cp != '\n' && !is_unicode_digit(cp) && nx < n) {
            size_t nx2 = nx;
            uint32_t cp2 = decode_utf8_at(text, nx, nx2);
            if (is_unicode_letter_or_mark(cp2)) {
                size_t j = nx2;
                while (j < n) {
                    size_t jn = j;
                    uint32_t cp3 = decode_utf8_at(text, j, jn);
                    if (!is_unicode_letter_or_mark(cp3)) break;
                    j = jn;
                }
                out.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }

        if (is_unicode_digit(cp)) {
            out.push_back(text.substr(i, nx - i));
            i = nx;
            continue;
        }

        if (cp == ' ' && nx < n) {
            size_t nx2 = nx;
            uint32_t cp2 = decode_utf8_at(text, nx, nx2);
            if (!is_unicode_ws(cp2) && !is_unicode_letter_or_mark(cp2) && !is_unicode_digit(cp2)) {
                size_t j = nx2;
                while (j < n) {
                    size_t jn = j;
                    uint32_t cp3 = decode_utf8_at(text, j, jn);
                    if (is_unicode_ws(cp3) || is_unicode_letter_or_mark(cp3) || is_unicode_digit(cp3)) break;
                    j = jn;
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                out.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }
        if (!is_unicode_ws(cp) && !is_unicode_letter_or_mark(cp) && !is_unicode_digit(cp)) {
            size_t j = nx;
            while (j < n) {
                size_t jn = j;
                uint32_t cp3 = decode_utf8_at(text, j, jn);
                if (is_unicode_ws(cp3) || is_unicode_letter_or_mark(cp3) || is_unicode_digit(cp3)) break;
                j = jn;
            }
            while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        if (is_unicode_ws(cp)) {
            size_t j = nx;
            bool saw_nl = (cp == '\r' || cp == '\n');
            while (j < n) {
                size_t jn = j;
                uint32_t cp2 = decode_utf8_at(text, j, jn);
                if (!is_unicode_ws(cp2)) break;
                if (cp2 == '\r' || cp2 == '\n') saw_nl = true;
                else if (saw_nl) break;
                j = jn;
            }
            if (!saw_nl && j < n && (j - i) > 1) {
                --j;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        out.push_back(text.substr(i, nx - i));
        i = nx;
    }
    return out;
}

std::vector<int32_t> Qwen4Tokenizer::bpe_encode_piece(const std::string& piece) const {
    if (piece.empty()) return {};

    if (ignore_merges_) {
        std::string full_gpt2;
        full_gpt2.reserve(piece.size() * 2);
        for (unsigned char b : piece) full_gpt2 += byte_to_gpt2_[b];
        auto it = token_to_id_.find(full_gpt2);
        if (it != token_to_id_.end()) {
            return {it->second};
        }
    }

    std::vector<std::string> word;
    word.reserve(piece.size());
    for (unsigned char b : piece) {
        word.push_back(byte_to_gpt2_[b]);
    }

    while (word.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            std::string key = word[i] + " " + word[i + 1];
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank == std::numeric_limits<int32_t>::max()) break;

        const std::string first = word[best_idx];
        const std::string second = word[best_idx + 1];
        std::vector<std::string> next;
        next.reserve(word.size());
        size_t i = 0;
        while (i < word.size()) {
            if (i + 1 < word.size() && word[i] == first && word[i + 1] == second) {
                next.push_back(first + second);
                i += 2;
            } else {
                next.push_back(std::move(word[i]));
                ++i;
            }
        }
        word = std::move(next);
    }

    std::vector<int32_t> ids;
    ids.reserve(word.size());
    for (const auto& sym : word) {
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        }
    }
    return ids;
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    size_t pos = 0;
    size_t chunk_start = 0;

    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        if (parse_special && (text[pos] == '<' || text[pos] == '[')) {
            for (const auto& sp : special_tokens_) {
                if (pos + sp.first.size() <= text.size() &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    matched_id = sp.second;
                    matched_len = sp.first.size();
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > chunk_start) {
                for (const auto& piece : pretokenize(text.substr(chunk_start, pos - chunk_start))) {
                    auto ids = bpe_encode_piece(piece);
                    out.insert(out.end(), ids.begin(), ids.end());
                }
            }
            out.push_back(matched_id);
            pos += matched_len;
            chunk_start = pos;
        } else {
            ++pos;
        }
    }
    if (chunk_start < text.size()) {
        for (const auto& piece : pretokenize(text.substr(chunk_start))) {
            auto ids = bpe_encode_piece(piece);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    }
    return out;
}

std::string Qwen4Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
    const int32_t tt = (static_cast<size_t>(id) < token_types_.size()) ? token_types_[id] : 1;
    const std::string& tok = id_to_token_[id];
    if (tt == 3 || tt == 4) return tok;

    std::string bytes;
    bytes.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        size_t nx = i;
        (void)decode_utf8_at(tok, i, nx);
        std::string ch = tok.substr(i, nx - i);
        auto it = gpt2_to_byte_.find(ch);
        if (it != gpt2_to_byte_.end()) bytes.push_back(static_cast<char>(it->second));
        else bytes += ch;
        i = nx;
    }
    return bytes;
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string s;
    for (int32_t id : ids) s += decode_token(id);
    return s;
}

bool Qwen4Tokenizer::is_eos(int32_t id) const {
    return id == eos_id_ || id == im_end_id_ || id == pad_id_;
}

std::string Qwen4Tokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                        const std::vector<std::string>& tools_raw_json,
                                        bool add_generation_prompt,
                                        bool preserve_thinking,
                                        bool enable_thinking,
                                        const std::string& reasoning_effort) const {
    std::string effort = reasoning_effort;
    if (effort.empty()) {
        effort = enable_thinking ? "high" : "off";
    }
    if (!enable_thinking) effort = "off";

    // Reorder contiguous tool-result runs by matching explicit tool_call_id if possible
    std::vector<ChatMessage> ordered;
    ordered.reserve(messages.size());
    std::vector<std::string> call_ids;
    struct PendingTool { int pos; size_t orig; ChatMessage msg; };
    std::vector<PendingTool> pending;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (!unresolved) {
            std::stable_sort(pending.begin(), pending.end(), [](const PendingTool& a, const PendingTool& b) {
                return a.pos < b.pos;
            });
        }
        for (auto& pt : pending) ordered.push_back(std::move(pt.msg));
        pending.clear();
        unresolved = false;
    };

    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role != "tool") {
            flush_pending();
            if (m.role == "assistant") {
                call_ids.clear();
                for (const auto& tc : m.tool_calls) call_ids.push_back(tc.id);
            }
            ordered.push_back(m);
        } else {
            int match_pos = -1;
            if (!m.tool_call_id.empty()) {
                for (size_t k = 0; k < call_ids.size(); ++k) {
                    if (call_ids[k] == m.tool_call_id) { match_pos = static_cast<int>(k); break; }
                }
            }
            if (match_pos < 0) unresolved = true;
            pending.push_back({match_pos, pending.size(), m});
        }
    }
    flush_pending();

    int last_user_idx = -1;
    if (!preserve_thinking) {
        for (int i = 0; i < static_cast<int>(ordered.size()); ++i) {
            if (ordered[i].role == "user") last_user_idx = i;
        }
    }

    std::ostringstream oss;
    oss << "<|im_start|>system\nReasoning effort is set to " << effort << ".";
    if (!tools_raw_json.empty()) {
        oss << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto& tj : tools_raw_json) oss << tj << "\n";
        oss << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
               "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    oss << "<|im_end|>\n";

    auto append_json_esc = [](std::string& dst, const std::string& src, size_t& pos) {
        char e = src[pos + 1];
        if (e == 'n') { dst.push_back('\n'); pos += 2; return; }
        if (e == 't') { dst.push_back('\t'); pos += 2; return; }
        if (e == 'r') { dst.push_back('\r'); pos += 2; return; }
        if (e == 'b') { dst.push_back('\b'); pos += 2; return; }
        if (e == 'f') { dst.push_back('\f'); pos += 2; return; }
        if (e == 'u' && pos + 5 < src.size()) {
            auto parse_hex4 = [&](size_t at, uint32_t& out) -> bool {
                uint32_t v = 0;
                for (size_t d = 0; d < 4; ++d) {
                    char ch = src[at + d];
                    v <<= 4;
                    if (ch >= '0' && ch <= '9') v |= static_cast<uint32_t>(ch - '0');
                    else if (ch >= 'a' && ch <= 'f') v |= static_cast<uint32_t>(ch - 'a' + 10);
                    else if (ch >= 'A' && ch <= 'F') v |= static_cast<uint32_t>(ch - 'A' + 10);
                    else return false;
                }
                out = v;
                return true;
            };
            uint32_t cp = 0;
            if (parse_hex4(pos + 2, cp)) {
                pos += 6;
                if (cp >= 0xD800 && cp <= 0xDBFF && pos + 5 < src.size() &&
                    src[pos] == '\\' && src[pos + 1] == 'u') {
                    uint32_t lo = 0;
                    if (parse_hex4(pos + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        pos += 6;
                    }
                }
                dst += encode_utf8(cp);
                return;
            }
        }
        dst.push_back(e);
        pos += 2;
    };

    for (size_t i = 0; i < ordered.size(); ++i) {
        const auto& m = ordered[i];
        std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            oss << "<|im_start|>" << role << "\n" << m.content << "<|im_end|>\n";
        } else if (role == "tool") {
            oss << "<|im_start|>tool\n" << m.content << "\n<|im_end|>\n";
        } else if (role == "assistant") {
            std::string rc = (!preserve_thinking && static_cast<int>(i) < last_user_idx) ? "" : trim_str(m.reasoning_content);
            std::string c  = trim_str(m.content);
            if (rc.empty()) {
                size_t end_th = c.find("</think>");
                if (end_th != std::string::npos) {
                    std::string before = c.substr(0, end_th);
                    size_t st_th = before.rfind("<think>");
                    std::string extracted = trim_str(st_th != std::string::npos ? before.substr(st_th + 7) : before);
                    if (preserve_thinking || static_cast<int>(i) >= last_user_idx) rc = extracted;
                    c = trim_str(c.substr(end_th + 8));
                }
            }
            oss << "<|im_start|>assistant\n<think>";
            if (effort == "off" && rc.empty()) {
                oss << "</think>";
            } else {
                oss << rc << "</think>";
            }
            oss << c;
            for (const auto& tc : m.tool_calls) {
                oss << "<tool_call>\n<function=" << tc.name << ">\n";
                if (!tc.arguments_json.empty()) {
                    std::string aj = trim_str(tc.arguments_json);
                    bool emitted_kv = false;
                    if (aj.size() >= 2 && aj.front() == '{' && aj.back() == '}') {
                        size_t p = 1;
                        auto skip_sp = [&]() {
                            while (p < aj.size() - 1 && (aj[p] == ' ' || aj[p] == '\t' || aj[p] == '\n' || aj[p] == '\r')) ++p;
                        };
                        while (p < aj.size() - 1) {
                            skip_sp();
                            if (aj[p] == ',') { ++p; continue; }
                            if (aj[p] != '"') break;
                            ++p;
                            std::string k;
                            while (p < aj.size() && aj[p] != '"') {
                                if (aj[p] == '\\' && p + 1 < aj.size()) append_json_esc(k, aj, p);
                                else k.push_back(aj[p++]);
                            }
                            if (p >= aj.size()) break;
                            ++p;
                            skip_sp();
                            if (p >= aj.size() || aj[p] != ':') break;
                            ++p;
                            skip_sp();
                            std::string v;
                            if (p < aj.size() && aj[p] == '"') {
                                ++p;
                                while (p < aj.size() && aj[p] != '"') {
                                    if (aj[p] == '\\' && p + 1 < aj.size()) append_json_esc(v, aj, p);
                                    else v.push_back(aj[p++]);
                                }
                                if (p < aj.size()) ++p;
                            } else {
                                int depth = 0;
                                bool in_s = false;
                                size_t vs = p;
                                while (p < aj.size() - 1) {
                                    char ch = aj[p];
                                    if (ch == '"' && (p == 0 || aj[p - 1] != '\\')) in_s = !in_s;
                                    else if (!in_s) {
                                        if (ch == '{' || ch == '[') ++depth;
                                        else if (ch == '}' || ch == ']') { if (depth == 0) break; --depth; }
                                        else if (ch == ',' && depth == 0) break;
                                    }
                                    ++p;
                                }
                                v = trim_str(aj.substr(vs, p - vs));
                            }
                            oss << "<parameter=" << k << ">\n" << v << "\n</parameter>\n";
                            emitted_kv = true;
                        }
                    }
                    if (!emitted_kv && aj != "{}") {
                        oss << "<parameter=arguments>\n" << aj << "\n</parameter>\n";
                    }
                }
                oss << "</function>\n</tool_call>";
            }
            oss << "<|im_end|>\n";
        }
    }

    if (add_generation_prompt) {
        oss << "<|im_start|>assistant\n<think>";
        if (effort == "off") oss << "</think>";
    }

    return oss.str();
}

} // namespace qwen4m4
