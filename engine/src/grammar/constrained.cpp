// src/grammar/constrained.cpp - XGrammar C++17 integration for Strata.
#include "strata/grammar/constrained.hpp"
#include "vocab_json_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <sstream>
#include <unordered_map>

#if defined(STRATA_HAVE_XGRAMMAR)
#include <dlpack/dlpack.h>
#include <xgrammar/xgrammar.h>
#endif

namespace strata::grammar {
namespace {

#if defined(STRATA_HAVE_XGRAMMAR)

std::string sanitize_line(std::string s) {
    for (char& c : s) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    while (!s.empty() && std::isspace((unsigned char) s.back())) s.pop_back();
    return s;
}

xgrammar::VocabType detect_vocab_type(const std::vector<std::string>& vocab) {
    bool has_byte_fallback = false;
    for (const auto& tok : vocab) {
        if (tok.find("\xC4\xA0") != std::string::npos) {
            return xgrammar::VocabType::BYTE_LEVEL;
        }
        if (tok == "<0x0A>") {
            has_byte_fallback = true;
        }
    }
    return has_byte_fallback ? xgrammar::VocabType::BYTE_FALLBACK : xgrammar::VocabType::RAW;
}

bool bitmask_any_set(const uint32_t* words, int n_words, int n_vocab) {
    if (n_words <= 0 || n_vocab <= 0) return false;
    for (int i = 0; i < n_words - 1; ++i) {
        if (words[i] != 0u) return true;
    }
    const int rem = n_vocab & 31;
    const uint32_t tail_mask = (rem == 0) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
    return (words[n_words - 1] & tail_mask) != 0u;
}

bool bitmask_test(const uint32_t* words, int n_words, int n_vocab, int32_t tok) {
    if (tok < 0 || tok >= n_vocab) return false;
    const int wi = tok >> 5;
    if (wi >= n_words) return false;
    return ((words[wi] >> (tok & 31)) & 1u) != 0u;
}

bool is_eos_token(int32_t tok, const std::vector<int64_t>& eos_ids) {
    return std::find(eos_ids.begin(), eos_ids.end(), (int64_t) tok) != eos_ids.end();
}

bool fill_eos_only_mask(
    uint32_t* dst,
    int n_words,
    int n_vocab,
    const std::vector<int64_t>& eos_ids,
    std::string& err) {
    if (!dst || n_words <= 0 || n_vocab <= 0) {
        err = "empty EOS token set";
        return false;
    }
    std::memset(dst, 0, (size_t) n_words * sizeof(uint32_t));
    bool any = false;
    for (int64_t id : eos_ids) {
        if (id >= 0 && id < (int64_t) n_vocab && (id >> 5) < n_words) {
            dst[(size_t) (id >> 5)] |= (1u << (id & 31));
            any = true;
        }
    }
    if (!any) {
        err = "empty EOS token set";
        return false;
    }
    return true;
}

#endif  // STRATA_HAVE_XGRAMMAR

}  // namespace

struct RequestGrammar::Impl {
#if defined(STRATA_HAVE_XGRAMMAR)
    enum class Phase { WaitingTrigger, Active };
    struct Pending {
        bool active = false;
        bool merged = false;
        int spec_pushed = 0;
        int trigger_row = -1;
    };
    xgrammar::GrammarMatcher matcher;
    Phase phase = Phase::Active;
    int32_t trigger_id = -1;
    int n_vocab = 0;
    int n_words = 0;
    std::vector<int64_t> eos_ids;
    Pending pending;

    Impl(const xgrammar::CompiledGrammar& cg, int32_t trig, int nv, int nw, std::vector<int64_t> eos)
        : matcher(cg),
          phase(trig >= 0 ? Phase::WaitingTrigger : Phase::Active),
          trigger_id(trig),
          n_vocab(nv),
          n_words(nw),
          eos_ids(std::move(eos)) {}
#endif
};

RequestGrammar::RequestGrammar(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
RequestGrammar::~RequestGrammar() = default;

bool RequestGrammar::replay_tokens(const int32_t* tokens, int64_t n, std::string& err) {
#if !defined(STRATA_HAVE_XGRAMMAR)
    (void) tokens; (void) n; (void) err;
    return true;
#else
    if (!impl_ || n <= 0 || tokens == nullptr) return true;
    try {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t tok = tokens[i];
            if (impl_->phase == Impl::Phase::WaitingTrigger) {
                if (tok == impl_->trigger_id) {
                    impl_->phase = Impl::Phase::Active;
                }
            } else {
                if (impl_->matcher.IsTerminated()) continue;
                if (is_eos_token(tok, impl_->eos_ids)) {
                    (void) impl_->matcher.AcceptToken(tok);
                    continue;
                }
                if (!impl_->matcher.AcceptToken(tok)) {
                    err = "grammar replay failed at continued token " + std::to_string(tok);
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = sanitize_line(std::string("grammar replay exception: ") + e.what());
        return false;
    }
#endif
}

bool RequestGrammar::prepare_window(
    const int32_t* window,
    int& T,
    bool merged,
    bool allow_truncate,
    uint32_t* out_masks,
    int& out_n_masks,
    int32_t* out_row_mask_idx,
    std::string& err) {
    out_n_masks = 0;
#if !defined(STRATA_HAVE_XGRAMMAR)
    (void) window; (void) merged; (void) allow_truncate; (void) out_masks; (void) err;
    for (int t = 0; t < T; ++t) out_row_mask_idx[t] = -1;
    return true;
#else
    if (!impl_ || T <= 0 || window == nullptr || out_masks == nullptr || out_row_mask_idx == nullptr) {
        return true;
    }
    rollback_window();
    for (int t = 0; t < T; ++t) out_row_mask_idx[t] = -1;

    auto fill_row = [&](uint32_t* dst, bool& all_allowed) -> bool {
        int64_t shape[1] = { (int64_t) impl_->n_words };
        DLTensor tensor{};
        tensor.data = dst;
        tensor.device = DLDevice{kDLCPU, 0};
        tensor.ndim = 1;
        tensor.dtype = DLDataType{kDLInt, 32, 1};
        tensor.shape = shape;
        tensor.strides = nullptr;
        tensor.byte_offset = 0;
        const bool needs_mask = impl_->matcher.FillNextTokenBitmask(&tensor, 0, false);
        if (!needs_mask) {
            all_allowed = true;
            return true;
        }
        if (!bitmask_any_set(dst, impl_->n_words, impl_->n_vocab)) {
            err = "empty allowed token set";
            return false;
        }
        all_allowed = false;
        return true;
    };

    int spec_pushed = 0;
    int trigger_row = -1;
    try {
        if (merged) {
            if (impl_->phase == Impl::Phase::Active) {
                if (impl_->matcher.IsTerminated()) {
                    if (!fill_eos_only_mask(out_masks, impl_->n_words, impl_->n_vocab, impl_->eos_ids, err)) {
                        return false;
                    }
                    out_row_mask_idx[T - 1] = 0;
                    out_n_masks = 1;
                } else {
                    bool all_allowed = false;
                    if (!fill_row(out_masks, all_allowed)) return false;
                    if (!all_allowed) {
                        out_row_mask_idx[T - 1] = 0;
                        out_n_masks = 1;
                    }
                }
            }
            impl_->pending = {true, true, 0, -1};
            return true;
        }

        bool sim_active = (impl_->phase == Impl::Phase::Active);
        for (int t = 0; t < T; ++t) {
            if (!sim_active) {
                out_row_mask_idx[t] = -1;
                if (t + 1 < T && window[t + 1] == impl_->trigger_id) {
                    trigger_row = t + 1;
                    sim_active = true;
                }
                continue;
            }
            if (impl_->matcher.IsTerminated()) {
                uint32_t* dst = out_masks + (size_t) out_n_masks * (size_t) impl_->n_words;
                if (!fill_eos_only_mask(dst, impl_->n_words, impl_->n_vocab, impl_->eos_ids, err)) {
                    if (spec_pushed > 0) impl_->matcher.Rollback(spec_pushed);
                    return false;
                }
                out_row_mask_idx[t] = out_n_masks++;
                if (allow_truncate) T = t + 1;
                break;
            }
            bool all_allowed = false;
            uint32_t* dst = out_masks + (size_t) out_n_masks * (size_t) impl_->n_words;
            if (!fill_row(dst, all_allowed)) {
                if (spec_pushed > 0) impl_->matcher.Rollback(spec_pushed);
                return false;
            }
            const int midx = all_allowed ? -1 : out_n_masks++;
            out_row_mask_idx[t] = midx;

            if (t + 1 < T) {
                const int32_t d = window[t + 1];
                const bool legal = (d >= 0 && d < impl_->n_vocab) &&
                                   (all_allowed || bitmask_test(dst, impl_->n_words, impl_->n_vocab, d));
                if (!legal) {
                    if (allow_truncate) T = t + 1;
                    break;
                }
                if (is_eos_token(d, impl_->eos_ids)) {
                    // If row t predicts EOS, generation terminates at row t and row t+1 is never emitted.
                    if (allow_truncate) T = t + 1;
                    break;
                }
                if (!impl_->matcher.AcceptToken(d)) {
                    if (allow_truncate) T = t + 1;
                    break;
                }
                ++spec_pushed;
                // If d terminated the grammar, let iteration t+1 emit the EOS-only mask on row t+1.
            }
        }
        impl_->pending = {true, false, spec_pushed, trigger_row};
        return true;
    } catch (const std::exception& e) {
        if (spec_pushed > 0) {
            try { impl_->matcher.Rollback(spec_pushed); } catch (...) {}
        }
        impl_->pending = {};
        err = sanitize_line(std::string("grammar prepare_window failed: ") + e.what());
        return false;
    }
#endif
}

bool RequestGrammar::commit_window(const int32_t* outv, int a, std::string& err) {
#if !defined(STRATA_HAVE_XGRAMMAR)
    (void) outv; (void) a; (void) err;
    return true;
#else
    if (!impl_) return true;
    if (outv == nullptr || a < 0) {
        err = "invalid commit_window arguments";
        return false;
    }
    const Impl::Pending pend = impl_->pending;
    impl_->pending = {};
    try {
        int kept_active_drafts = 0;
        if (pend.merged) {
            kept_active_drafts = 0;
        } else if (pend.trigger_row < 0) {
            kept_active_drafts = (impl_->phase == Impl::Phase::Active) ? std::max(0, a) : 0;
        } else {
            if (a >= pend.trigger_row) {
                kept_active_drafts = a - pend.trigger_row;
                impl_->phase = Impl::Phase::Active;
            } else {
                kept_active_drafts = 0;
            }
        }
        const int rb = pend.spec_pushed - kept_active_drafts;
        if (rb > 0) {
            impl_->matcher.Rollback(rb);
        }
        const int32_t y = outv[a];
        const bool is_eos = is_eos_token(y, impl_->eos_ids);
        if (impl_->phase == Impl::Phase::Active) {
            if (impl_->matcher.IsTerminated()) {
                if (!is_eos) {
                    err = "non-EOS token " + std::to_string(y) + " emitted after grammar termination";
                    return false;
                }
            } else if (is_eos) {
                (void) impl_->matcher.AcceptToken(y);
            } else {
                if (!impl_->matcher.AcceptToken(y)) {
                    err = "accepted token " + std::to_string(y) + " rejected by grammar matcher";
                    return false;
                }
            }
        } else {
            if (y == impl_->trigger_id) {
                impl_->phase = Impl::Phase::Active;
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = sanitize_line(std::string("grammar commit_window failed: ") + e.what());
        return false;
    }
#endif
}

void RequestGrammar::rollback_window() {
#if defined(STRATA_HAVE_XGRAMMAR)
    if (impl_ && impl_->pending.active) {
        if (impl_->pending.spec_pushed > 0) {
            try { impl_->matcher.Rollback(impl_->pending.spec_pushed); } catch (...) {}
        }
        impl_->pending = {};
    }
#endif
}

bool RequestGrammar::prepare_step(uint32_t* out_mask, bool& out_all_allowed, std::string& err) {
    out_all_allowed = true;
    if (!out_mask) {
        err = "null out_mask";
        return false;
    }
    int T = 1;
    int n_masks = 0;
    int32_t dummy = 0;
    int32_t ridx = -1;
    if (!prepare_window(&dummy, T, /*merged=*/false, /*allow_truncate=*/false, out_mask, n_masks, &ridx, err)) {
        return false;
    }
    out_all_allowed = (ridx < 0 || n_masks == 0);
    return true;
}

bool RequestGrammar::commit_step(int32_t tok, std::string& err) {
    return commit_window(&tok, 0, err);
}

bool RequestGrammar::is_active() const {
#if defined(STRATA_HAVE_XGRAMMAR)
    return impl_ && impl_->phase == Impl::Phase::Active;
#else
    return false;
#endif
}

bool RequestGrammar::is_terminated() const {
#if defined(STRATA_HAVE_XGRAMMAR)
    return impl_ && impl_->matcher.IsTerminated();
#else
    return false;
#endif
}

int RequestGrammar::n_words() const {
#if defined(STRATA_HAVE_XGRAMMAR)
    return impl_ ? impl_->n_words : 0;
#else
    return 0;
#endif
}

struct GrammarEngine::Impl {
    std::atomic<bool> ready{false};
    int n_vocab = 0;
    int n_words = 0;
    std::vector<int64_t> eos_ids;
#if defined(STRATA_HAVE_XGRAMMAR)
    struct CacheEntry {
        std::string key;
        xgrammar::CompiledGrammar cg;
    };
    static constexpr size_t kMaxCompiledCache = 256;
    std::unique_ptr<xgrammar::TokenizerInfo> tok_info;
    std::unique_ptr<xgrammar::GrammarCompiler> compiler;
    std::list<CacheEntry> cg_lru;
    std::unordered_map<std::string, std::list<CacheEntry>::iterator> cg_map;
    std::mutex compile_mu;
#endif
};

GrammarEngine::GrammarEngine() : impl_(std::make_unique<Impl>()) {}
GrammarEngine::~GrammarEngine() = default;

bool GrammarEngine::init(
    const std::string& tokenizer_dir,
    int n_vocab,
    const std::vector<int64_t>& eos_ids,
    std::string& err) {
#if !defined(STRATA_HAVE_XGRAMMAR)
    (void) tokenizer_dir; (void) n_vocab; (void) eos_ids;
    err = "strata was built without XGrammar support (-DSTRATA_WITH_XGRAMMAR=OFF)";
    return false;
#else
    if (tokenizer_dir.empty() || n_vocab <= 0) {
        err = "invalid tokenizer_dir or n_vocab";
        return false;
    }
    std::string vocab_text;
    if (!detail::read_file_bytes(tokenizer_dir + "/vocab.json", vocab_text, err)) {
        return false;
    }
    std::vector<std::string> vocab;
    if (!detail::parse_vocab_json(vocab_text, n_vocab, vocab, err)) {
        return false;
    }
    std::string ttype_text;
    std::string ig_err;
    if (detail::read_file_bytes(tokenizer_dir + "/token_type.json", ttype_text, ig_err)) {
        std::vector<int> ttypes;
        if (detail::parse_token_type_json(ttype_text, ttypes)) {
            const size_t m = std::min(vocab.size(), ttypes.size());
            for (size_t i = 0; i < m; ++i) {
                if (ttypes[i] == 5) vocab[i].clear(); // unused vocab slots
            }
        }
    }
    const xgrammar::VocabType vtype = detect_vocab_type(vocab);
    std::vector<int32_t> stop_ids;
    for (int64_t id : eos_ids) {
        if (id >= 0 && id < n_vocab) stop_ids.push_back((int32_t) id);
    }
    try {
        std::lock_guard<std::mutex> lock(impl_->compile_mu);
        auto ti = std::make_unique<xgrammar::TokenizerInfo>(
            vocab, vtype, n_vocab, stop_ids.empty() ? std::nullopt : std::optional<std::vector<int32_t>>(stop_ids), false);
        auto comp = std::make_unique<xgrammar::GrammarCompiler>(*ti, 4, true, 256LL * 1024 * 1024, false);
        impl_->tok_info = std::move(ti);
        impl_->compiler = std::move(comp);
        impl_->cg_map.clear();
        impl_->cg_lru.clear();
        impl_->n_vocab = n_vocab;
        impl_->n_words = (int) xgrammar::GetBitmaskSize(n_vocab);
        impl_->eos_ids = eos_ids;
        impl_->ready.store(true, std::memory_order_release);
        return true;
    } catch (const std::exception& e) {
        err = sanitize_line(std::string("xgrammar init failed: ") + e.what());
        return false;
    }
#endif
}

bool GrammarEngine::ready() const { return impl_->ready.load(std::memory_order_acquire); }
int GrammarEngine::n_vocab() const { return impl_->n_vocab; }
int GrammarEngine::n_words() const { return impl_->n_words; }

bool GrammarEngine::compile_spec(const GrammarSpec& spec, std::string& err) {
    if (spec.kind == GrammarKind::None) return true;
    auto req = create_request(spec, err);
    return req != nullptr;
}

std::unique_ptr<RequestGrammar> GrammarEngine::create_request(const GrammarSpec& spec, std::string& err) {
    if (spec.kind == GrammarKind::None) return nullptr;
#if !defined(STRATA_HAVE_XGRAMMAR)
    err = "strata was built without XGrammar support";
    return nullptr;
#else
    if (!impl_->ready.load(std::memory_order_acquire)) {
        err = "grammar engine is not initialized (missing --tokenizer-dir)";
        return nullptr;
    }
    try {
        std::lock_guard<std::mutex> lock(impl_->compile_mu);
        if (!impl_->compiler) {
            err = "grammar engine is not initialized";
            return nullptr;
        }
        std::string cache_key;
        cache_key.reserve(4 + spec.payload.size());
        cache_key.push_back((char) ('0' + (int) spec.kind));
        cache_key.push_back(':');
        cache_key.append(spec.payload);

        std::optional<xgrammar::CompiledGrammar> cached_cg;
        if (auto it = impl_->cg_map.find(cache_key); it != impl_->cg_map.end()) {
            impl_->cg_lru.splice(impl_->cg_lru.begin(), impl_->cg_lru, it->second);
            cached_cg.emplace(it->second->cg);
        }
        if (!cached_cg.has_value()) {
            auto max_ws_opt = []() -> std::optional<int> {
                const char* e = std::getenv("STRATA_GRAMMAR_MAX_WS");
                if (!e || e[0] == '\0') return 16;
                char* endp = nullptr;
                errno = 0;
                const long v = std::strtol(e, &endp, 10);
                if (errno != 0 || endp == e || *endp != '\0' || v > std::numeric_limits<int>::max()) return 16;
                return v > 0 ? std::optional<int>((int) v) : std::nullopt;
            }();
            auto compile_json_with_ws = [&](const std::string& schema_str) {
                auto lead_ws = xgrammar::Grammar::FromRegex("[ \\t\\n\\r]{0,4}");
                auto jg = xgrammar::Grammar::FromJSONSchema(
                    schema_str,
                    /*any_whitespace=*/true,
                    /*indent=*/std::nullopt,
                    /*separators=*/std::nullopt,
                    /*strict_mode=*/true,
                    /*max_whitespace_cnt=*/max_ws_opt);
                return impl_->compiler->CompileGrammar(xgrammar::Grammar::Concat({lead_ws, jg}));
            };
            xgrammar::CompiledGrammar compiled = [&]() {
                switch (spec.kind) {
                    case GrammarKind::JsonObject:
                        return compile_json_with_ws("{\"type\":\"object\"}");
                    case GrammarKind::JsonSchema:
                        return compile_json_with_ws(spec.payload);
                    case GrammarKind::StructuralTag:
                        return impl_->compiler->CompileStructuralTag(spec.payload);
                    default:
                        return impl_->compiler->CompileBuiltinJSONGrammar();
                }
            }();
            impl_->cg_lru.push_front(Impl::CacheEntry{std::move(cache_key), compiled});
            impl_->cg_map[impl_->cg_lru.front().key] = impl_->cg_lru.begin();
            if (impl_->cg_lru.size() > Impl::kMaxCompiledCache) {
                impl_->cg_map.erase(impl_->cg_lru.back().key);
                impl_->cg_lru.pop_back();
            }
            cached_cg.emplace(std::move(compiled));
        }
        auto req_impl = std::make_unique<RequestGrammar::Impl>(
            *cached_cg, spec.after_token, impl_->n_vocab, impl_->n_words, impl_->eos_ids);
        return std::unique_ptr<RequestGrammar>(new RequestGrammar(std::move(req_impl)));
    } catch (const std::exception& e) {
        err = sanitize_line(e.what());
        return nullptr;
    }
#endif
}

bool GrammarEngine::decode_base64url(const std::string& in, std::string& out) {
    out.clear();
    if (in.empty()) return true;
    auto dec_char = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '-') return 62;
        if (c == '_') return 63;
        return -1;
    };
    uint32_t val = 0;
    int valb = -8;
    int pad_count = 0;
    int non_pad = 0;
    for (unsigned char c : in) {
        if (c == '=') {
            if (++pad_count > 2) return false;
            continue;
        }
        if (pad_count > 0) return false;
        const int d = dec_char(c);
        if (d < 0) return false;
        ++non_pad;
        val = (val << 6) + (uint32_t) d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((char) ((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    if ((non_pad % 4) == 1) return false;
    return true;
}

bool parse_grammar_kv(const std::string& key, const std::string& val, GrammarKvState& st) {
    auto parse_strict_i64 = [](const std::string& s, int64_t& out) -> bool {
        if (s.empty() || std::isspace((unsigned char) s[0])) return false;
        char* endp = nullptr;
        errno = 0;
        const long long v = std::strtoll(s.c_str(), &endp, 10);
        if (errno != 0 || endp == s.c_str() || *endp != '\0') return false;
        out = (int64_t) v;
        return true;
    };
    if (key == "grammar_mode") {
        st.mode = val;
        return true;
    }
    if (key == "grammar_schema") {
        st.schema_b64 = val;
        return true;
    }
    if (key == "grammar_tag") {
        st.tag_b64 = val;
        return true;
    }
    if (key == "grammar_after") {
        int64_t v = -1;
        if (!parse_strict_i64(val, v) || v < -1 || v > std::numeric_limits<int32_t>::max()) {
            st.parse_err = "invalid grammar_after integer '" + val + "'";
        } else {
            st.after_token = (int32_t) v;
        }
        return true;
    }
    if (key == "grammar_from") {
        int64_t v = -1;
        if (!parse_strict_i64(val, v) || v < -1) {
            st.parse_err = "invalid grammar_from integer '" + val + "'";
        } else {
            st.replay_from = v;
        }
        return true;
    }
    return false;
}

bool finalize_grammar_spec(const GrammarKvState& st, GrammarSpec& out, std::string& err) {
    out = GrammarSpec{};
    if (!st.parse_err.empty()) {
        err = st.parse_err;
        return false;
    }
    out.after_token = st.after_token;
    out.replay_from = st.replay_from;
    constexpr size_t kMaxGrammarPayloadBytes = 1024u * 1024u;
    constexpr size_t kMaxGrammarB64Bytes = (kMaxGrammarPayloadBytes * 4u) / 3u + 8u;
    const int n_specs = (!st.tag_b64.empty() ? 1 : 0) + (!st.schema_b64.empty() ? 1 : 0) + (!st.mode.empty() ? 1 : 0);
    if (n_specs > 1) {
        err = "conflicting grammar keys (specify at most one of grammar_mode, grammar_schema, grammar_tag)";
        return false;
    }
    if (!st.tag_b64.empty()) {
        if (st.tag_b64.size() > kMaxGrammarB64Bytes) {
            err = "grammar_tag exceeds maximum payload size";
            return false;
        }
        out.kind = GrammarKind::StructuralTag;
        if (!GrammarEngine::decode_base64url(st.tag_b64, out.payload) || out.payload.size() > kMaxGrammarPayloadBytes) {
            err = "invalid base64url grammar_tag";
            return false;
        }
        return true;
    }
    if (!st.schema_b64.empty()) {
        if (st.schema_b64.size() > kMaxGrammarB64Bytes) {
            err = "grammar_schema exceeds maximum payload size";
            return false;
        }
        out.kind = GrammarKind::JsonSchema;
        if (!GrammarEngine::decode_base64url(st.schema_b64, out.payload) || out.payload.size() > kMaxGrammarPayloadBytes) {
            err = "invalid base64url grammar_schema";
            return false;
        }
        return true;
    }
    if (st.mode == "json_object") {
        out.kind = GrammarKind::JsonObject;
        return true;
    }
    if (st.mode.empty()) {
        out.kind = GrammarKind::None;
        return true;
    }
    err = "unknown grammar_mode '" + st.mode + "'";
    return false;
}

void apply_token_bitmask_host(
    float* logits,
    const uint32_t* bitmasks,
    const int32_t* row_mask_idx,
    int n_rows,
    int n_vocab,
    int n_words,
    int n_masks) {
    if (!logits || !bitmasks || !row_mask_idx || n_rows <= 0 || n_vocab <= 0 || n_words <= 0) {
        return;
    }
    const float neg_inf = -INFINITY;
    for (int r = 0; r < n_rows; ++r) {
        const int32_t idx = row_mask_idx[r];
        if (idx < 0 || (n_masks >= 0 && idx >= n_masks)) continue;
        float* row_logits = logits + (size_t) r * (size_t) n_vocab;
        const uint32_t* mask = bitmasks + (size_t) idx * (size_t) n_words;
        for (int w = 0; w < n_words; ++w) {
            const uint32_t bits = mask[w];
            if (bits == 0xFFFFFFFFu) continue;
            const int base = w << 5;
            if (base >= n_vocab) break;
            const int end = std::min(32, n_vocab - base);
            if (bits == 0u) {
                for (int b = 0; b < end; ++b) {
                    row_logits[base + b] = neg_inf;
                }
                continue;
            }
            for (int b = 0; b < end; ++b) {
                if (((bits >> b) & 1u) == 0u) {
                    row_logits[base + b] = neg_inf;
                }
            }
        }
    }
}

}  // namespace strata::grammar
