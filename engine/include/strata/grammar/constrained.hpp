// include/strata/grammar/constrained.hpp - XGrammar C++17 constrained decoding wrapper for Strata.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::grammar {

enum class GrammarKind {
    None = 0,
    JsonObject = 1,
    JsonSchema = 2,
    StructuralTag = 3,
};

struct GrammarSpec {
    GrammarKind kind = GrammarKind::None;
    std::string payload;      // raw JSON schema or StructuralTag JSON (empty for JsonObject)
    int32_t after_token = -1; // >= 0: delay activation until after this token id (e.g., </think>) is emitted
    int64_t replay_from = -1; // >= 0: replay prompt[replay_from..n) on continuation legs
};

// Raw key/value fields parsed from GEN / BGEN requests before base64url decoding.
struct GrammarKvState {
    std::string mode;
    std::string schema_b64;
    std::string tag_b64;
    int32_t after_token = -1;
    int64_t replay_from = -1;
    std::string parse_err;

    bool empty() const {
        return mode.empty() && schema_b64.empty() && tag_b64.empty() && parse_err.empty();
    }
};

// Parse one `key=val` pair into `st`. Returns true if `key` is a recognized `grammar_*` key.
bool parse_grammar_kv(const std::string& key, const std::string& val, GrammarKvState& st);

// Decode base64url fields and validate `st` into `out`.
bool finalize_grammar_spec(const GrammarKvState& st, GrammarSpec& out, std::string& err);

// Pure C++ host-side bitmask application matching CUDA `apply_token_bitmask_inplace` bit-for-bit.
// Suitable for unified-memory backends (e.g. Metal) and CPU/host fallback paths.
// If `n_masks >= 0`, out-of-range `row_mask_idx[r] >= n_masks` entries are safely skipped.
void apply_token_bitmask_host(
    float* logits,
    const uint32_t* bitmasks,
    const int32_t* row_mask_idx,
    int n_rows,
    int n_vocab,
    int n_words,
    int n_masks = -1);

class RequestGrammar {
public:
    ~RequestGrammar();
    RequestGrammar(const RequestGrammar&) = delete;
    RequestGrammar& operator=(const RequestGrammar&) = delete;

    // Replay already-emitted reply tokens when continuing a request across solo/slot legs.
    bool replay_tokens(const int32_t* tokens, int64_t n, std::string& err);

    // Prepare bitmasks for a verify window `window[0..T-1]`.
    // Transaction state (`merged`, `spec_pushed`, `trigger_row`) is held internally until
    // commit_window() or rollback_window(). Calling prepare_window() while a previous window is
    // still pending rolls back the previous speculative state automatically.
    // - `merged`: true on merged prompt-tail first window (rows 0..T-2 are prompt rows -> skipped).
    // - `allow_truncate`: true to truncate `T` at the first grammar-illegal draft token;
    //                     false (e.g., --batch-mtp fixed 2-row slots) to keep `T` and mark post-rejection rows -1.
    // - `out_masks`: caller buffer of size at least T * n_words() uint32_t.
    // - `out_row_mask_idx`: caller buffer of size at least T int32_t (<0 means unmasked row).
    bool prepare_window(
        const int32_t* window,
        int& T,
        bool merged,
        bool allow_truncate,
        uint32_t* out_masks,
        int& out_n_masks,
        int32_t* out_row_mask_idx,
        std::string& err);

    // Commit accepted window prefix `0..a` and absorb newly sampled token `outv[a]`.
    bool commit_window(
        const int32_t* outv,
        int a,
        std::string& err);

    // Idempotently roll back speculative draft tokens pushed by the last uncommitted prepare_window().
    void rollback_window();

    // Single-step convenience API for non-speculative / standalone engine loops.
    bool prepare_step(uint32_t* out_mask, bool& out_all_allowed, std::string& err);
    bool commit_step(int32_t tok, std::string& err);

    bool is_active() const;
    bool is_terminated() const;
    int n_words() const;

private:
    friend class GrammarEngine;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit RequestGrammar(std::unique_ptr<Impl> impl);
};

class GrammarEngine {
public:
    GrammarEngine();
    ~GrammarEngine();
    GrammarEngine(const GrammarEngine&) = delete;
    GrammarEngine& operator=(const GrammarEngine&) = delete;

    bool init(const std::string& tokenizer_dir, int n_vocab, const std::vector<int64_t>& eos_ids, std::string& err);

    bool ready() const;
    int n_vocab() const;
    int n_words() const;

    // Thread-safe validation and cache warm-up without retaining a matcher instance.
    bool compile_spec(const GrammarSpec& spec, std::string& err);

    std::unique_ptr<RequestGrammar> create_request(const GrammarSpec& spec, std::string& err);

    static bool decode_base64url(const std::string& in, std::string& out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::grammar
