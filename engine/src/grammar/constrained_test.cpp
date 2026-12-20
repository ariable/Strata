// src/grammar/constrained_test.cpp - CPU unit tests and optional real-tokenizer benchmark for Strata XGrammar.
#include "constrained_bench_internal.hpp"
#include "strata/grammar/constrained.hpp"
#include "vocab_json_internal.hpp"

#include <cassert>

#define TEST_CHECK(cond)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "TEST_CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, \
                         #cond);                                                           \
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

namespace {

bool bit_is_set(const uint32_t* mask, int32_t tid) {
    return ((mask[tid >> 5] >> (tid & 31)) & 1u) != 0u;
}

int count_set_bits(const uint32_t* mask, int n_words, int n_vocab) {
    int cnt = 0;
    for (int i = 0; i < n_words; ++i) {
        uint32_t w = mask[i];
        if (i == n_words - 1 && (n_vocab & 31) != 0) {
            w &= (1u << (n_vocab & 31)) - 1u;
        }
        w -= (w >> 1) & 0x55555555u;
        w = (w & 0x33333333u) + ((w >> 2) & 0x33333333u);
        cnt += (int) ((((w + (w >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
    }
    return cnt;
}

void run_core_cpu_tests() {
    using namespace strata::grammar;

    // 1. Base64url round-trip & malformed rejection
    {
        std::string dec;
        TEST_CHECK(GrammarEngine::decode_base64url("eyJ0eXBlIjoib2JqZWN0In0", dec));
        TEST_CHECK(dec == "{\"type\":\"object\"}");
        TEST_CHECK(GrammarEngine::decode_base64url("eyJhIjoxfQ==", dec));
        TEST_CHECK(dec == "{\"a\":1}");
        TEST_CHECK(!GrammarEngine::decode_base64url("abc*def", dec));
        TEST_CHECK(!GrammarEngine::decode_base64url("ab=cd", dec));
    }

    // 2. parse_grammar_kv & finalize_grammar_spec
    {
        GrammarKvState kv;
        TEST_CHECK(kv.empty());
        TEST_CHECK(!parse_grammar_kv("temp", "0.7", kv));
        TEST_CHECK(parse_grammar_kv("grammar_mode", "json_object", kv));
        TEST_CHECK(parse_grammar_kv("grammar_after", "248069", kv));
        TEST_CHECK(parse_grammar_kv("grammar_from", "42", kv));
        TEST_CHECK(!kv.empty());
        GrammarSpec sp;
        std::string err;
        TEST_CHECK(finalize_grammar_spec(kv, sp, err));
        TEST_CHECK(sp.kind == GrammarKind::JsonObject);
        TEST_CHECK(sp.after_token == 248069);
        TEST_CHECK(sp.replay_from == 42);

        GrammarKvState kv_schema;
        TEST_CHECK(parse_grammar_kv("grammar_schema", "eyJ0eXBlIjoiYXJyYXkifQ", kv_schema));
        TEST_CHECK(finalize_grammar_spec(kv_schema, sp, err));
        TEST_CHECK(sp.kind == GrammarKind::JsonSchema && sp.payload == "{\"type\":\"array\"}");

        GrammarKvState kv_tag;
        TEST_CHECK(parse_grammar_kv("grammar_tag", "eyJhIjoxfQ==", kv_tag));
        TEST_CHECK(finalize_grammar_spec(kv_tag, sp, err));
        TEST_CHECK(sp.kind == GrammarKind::StructuralTag && sp.payload == "{\"a\":1}");

        GrammarKvState kv_bad;
        TEST_CHECK(parse_grammar_kv("grammar_schema", "abc*def", kv_bad));
        TEST_CHECK(!finalize_grammar_spec(kv_bad, sp, err));

        GrammarKvState kv_unk;
        TEST_CHECK(parse_grammar_kv("grammar_mode", "bogus", kv_unk));
        TEST_CHECK(!finalize_grammar_spec(kv_unk, sp, err));

        GrammarKvState kv_bad_after;
        TEST_CHECK(parse_grammar_kv("grammar_mode", "json_object", kv_bad_after));
        TEST_CHECK(parse_grammar_kv("grammar_after", "bad", kv_bad_after));
        TEST_CHECK(!finalize_grammar_spec(kv_bad_after, sp, err));
        TEST_CHECK(!err.empty());

        GrammarKvState kv_bad_from;
        TEST_CHECK(parse_grammar_kv("grammar_mode", "json_object", kv_bad_from));
        TEST_CHECK(parse_grammar_kv("grammar_from", "12abc", kv_bad_from));
        TEST_CHECK(!finalize_grammar_spec(kv_bad_from, sp, err));
        TEST_CHECK(!err.empty());
    }

    // 3. apply_token_bitmask_host across aligned and unaligned vocab sizes
    {
        const int vocabs[] = {31, 248320, 248321, 248323};
        for (int nv : vocabs) {
            const int nw = (nv + 31) / 32;
            const int n_rows = 4;
            std::vector<float> logits((size_t) n_rows * (size_t) nv);
            for (int r = 0; r < n_rows; ++r) {
                for (int v = 0; v < nv; ++v) {
                    logits[(size_t) r * (size_t) nv + (size_t) v] = (float) ((v % 17) - 8) * 0.25f + (float) r;
                }
            }
            const std::vector<float> orig = logits;
            std::vector<uint32_t> masks((size_t) 3 * (size_t) nw, 0u);
            std::fill(masks.begin() + (size_t) nw, masks.begin() + 2 * (size_t) nw, 0xFFFFFFFFu);
            std::fill(masks.begin() + 2 * (size_t) nw, masks.begin() + 3 * (size_t) nw, 0x55AA55AAu);
            const int32_t ridx[4] = {0, -1, 1, 2};
            apply_token_bitmask_host(logits.data(), masks.data(), ridx, n_rows, nv, nw, 3);

            // Out-of-range row_mask_idx (>= n_masks) must be safely skipped when n_masks is bounded.
            std::vector<float> bounded_logits = orig;
            const int32_t oob_ridx[4] = {-1, 3, 99, 1};
            apply_token_bitmask_host(bounded_logits.data(), masks.data(), oob_ridx, n_rows, nv, nw, 3);
            for (int v = 0; v < nv; ++v) {
                TEST_CHECK(bounded_logits[(size_t) 1 * (size_t) nv + (size_t) v] == orig[(size_t) 1 * (size_t) nv + (size_t) v]);
                TEST_CHECK(bounded_logits[(size_t) 2 * (size_t) nv + (size_t) v] == orig[(size_t) 2 * (size_t) nv + (size_t) v]);
            }

            for (int v = 0; v < nv; ++v) {
                TEST_CHECK(logits[(size_t) 0 * (size_t) nv + (size_t) v] == -INFINITY);
                TEST_CHECK(logits[(size_t) 1 * (size_t) nv + (size_t) v] == orig[(size_t) 1 * (size_t) nv + (size_t) v]);
                TEST_CHECK(logits[(size_t) 2 * (size_t) nv + (size_t) v] == orig[(size_t) 2 * (size_t) nv + (size_t) v]);
                const bool allowed = ((0x55AA55AAu >> (v & 31)) & 1u) != 0u;
                if (allowed) {
                    TEST_CHECK(logits[(size_t) 3 * (size_t) nv + (size_t) v] == orig[(size_t) 3 * (size_t) nv + (size_t) v]);
                } else {
                    TEST_CHECK(logits[(size_t) 3 * (size_t) nv + (size_t) v] == -INFINITY);
                }
            }
        }
    }

    // 4. vocab_json hardening: trailing garbage rejection and unpaired UTF-16 surrogate -> U+FFFD
    {
        std::vector<std::string> vocab;
        std::string err;
        TEST_CHECK(!detail::parse_vocab_json("{\"a\":0} trailing", 4, vocab, err));
        TEST_CHECK(err.find("trailing") != std::string::npos);

        TEST_CHECK(detail::parse_vocab_json("{\"\\uD800\":0,\"ok\":1,\"\\uDC00x\":2}", 4, vocab, err));
        TEST_CHECK(vocab[0] == "\xEF\xBF\xBD");
        TEST_CHECK(vocab[1] == "ok");
        TEST_CHECK(vocab[2] == "\xEF\xBF\xBDx");
    }

#if !defined(STRATA_HAVE_XGRAMMAR)
    {
        GrammarEngine eng;
        std::string err;
        TEST_CHECK(!eng.init("/nonexistent", 1024, {1}, err));
        TEST_CHECK(err.find("STRATA_WITH_XGRAMMAR=OFF") != std::string::npos);
        std::printf("constrained_test (no-xgrammar core): ALL PASSED\n");
    }
#endif
}

#if defined(STRATA_HAVE_XGRAMMAR)

std::string write_temp_tokenizer() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("strata_grammar_test_tok_" + std::to_string((long long) getpid()));
    fs::create_directories(dir);

    std::ofstream vf(dir / "vocab.json");
    vf << "{";
    auto write_json_str = [&](const std::string& s) {
        vf << "\"";
        for (unsigned char c : s) {
            if (c == '"') vf << "\\\"";
            else if (c == '\\') vf << "\\\\";
            else vf << (char) c;
        }
        vf << "\"";
    };
    for (int i = 0; i < 95; ++i) {
        if (i > 0) vf << ",";
        if (i == 0) {
            vf << "\"\\u0120\":0";
        } else {
            std::string ch(1, (char) (0x20 + i));
            write_json_str(ch);
            vf << ":" << i;
        }
    }
    vf << ",\"\\u010a\":95";
    vf << ",\"<think>\":96";
    vf << ",\"</think>\":97";
    vf << ",\"<tool_call>\":98";
    vf << ",\"</tool_call>\":99";
    vf << ",\"<|im_end|>\":100";
    vf << ",\"<|endoftext|>\":101";
    vf << "}\n";
    vf.close();

    std::ofstream tf(dir / "token_type.json");
    tf << "[";
    for (int i = 0; i < 102; ++i) {
        if (i > 0) tf << ",";
        tf << (i >= 96 ? 3 : 1);
    }
    tf << "]\n";
    tf.close();
    return dir.string();
}

int32_t tok_of(char c) {
    if (c == '\n') return 95;
    TEST_CHECK(c >= 0x20 && c <= 0x7e);
    return (int32_t) (c - 0x20);
}

std::vector<int32_t> encode_ascii(const std::string& s) {
    std::vector<int32_t> out;
    out.reserve(s.size());
    for (char c : s) out.push_back(tok_of(c));
    return out;
}

std::vector<int32_t> legal_tokens_in(const uint32_t* mask, int n_vocab) {
    std::vector<int32_t> out;
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (bit_is_set(mask, i)) out.push_back(i);
    }
    return out;
}

void run_synthetic_tests() {
    using namespace strata::grammar;
    namespace fs = std::filesystem;

    const std::string tok_dir = write_temp_tokenizer();
    struct DirCleanup {
        std::string p;
        ~DirCleanup() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } cleanup{tok_dir};

    // Empty {} vocab.json must be rejected loudly
    {
        const fs::path empty_dir = fs::temp_directory_path() / ("strata_grammar_empty_" + std::to_string((long long) getpid()));
        fs::create_directories(empty_dir);
        {
            std::ofstream ef(empty_dir / "vocab.json");
            ef << "{}";
        }
        GrammarEngine bad_eng;
        std::string berr;
        TEST_CHECK(!bad_eng.init(empty_dir.string(), 16, {1}, berr));
        TEST_CHECK(berr.find("empty") != std::string::npos);
        std::error_code ec;
        fs::remove_all(empty_dir, ec);
    }

    const int n_vocab = 102;
    const std::vector<int64_t> eos_ids = {100, 101};

    GrammarEngine eng;
    std::string err;
    if (!eng.init(tok_dir, n_vocab, eos_ids, err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        std::exit(1);
    }
    TEST_CHECK(eng.ready());
    TEST_CHECK(eng.n_words() == 4);

    // 2. Non-object root schema (array of ints) + bounded leading ws {0,4}, zero trailing ws -> exact EOS-only on termination
    {
        GrammarSpec sp;
        sp.kind = GrammarKind::JsonSchema;
        sp.payload = R"({"type":"array","items":{"type":"integer"}})";
        auto g = eng.create_request(sp, err);
        TEST_CHECK(g != nullptr);
        std::vector<uint32_t> masks((size_t) 8 * eng.n_words());
        int32_t ridx[8];
        int T = 1, n_masks = 0;
        int32_t win[1] = {0};
        TEST_CHECK(g->prepare_window(win, T, false, true, masks.data(), n_masks, ridx, err));
        TEST_CHECK(n_masks == 1 && ridx[0] == 0);
        // Leading whitespace '\n' and '[' allowed, '{' forbidden
        TEST_CHECK(bit_is_set(masks.data(), tok_of('\n')));
        TEST_CHECK(bit_is_set(masks.data(), tok_of('[')));
        TEST_CHECK(!bit_is_set(masks.data(), tok_of('{')));

        // Feed "\n[1,2]" token-by-token -> after ']', ONLY EOS (100, 101) is allowed; trailing '\n'/' '/'1' MUST be forbidden
        const std::vector<int32_t> seq = encode_ascii("\n[1,2]");
        for (int32_t y : seq) {
            T = 1;
            int32_t w[1] = {0};
            TEST_CHECK(g->prepare_window(w, T, false, true, masks.data(), n_masks, ridx, err));
            TEST_CHECK(g->commit_window(&y, 0, err));
        }
        T = 1;
        int32_t w_end[1] = {0};
        TEST_CHECK(g->prepare_window(w_end, T, false, true, masks.data(), n_masks, ridx, err));
        TEST_CHECK(ridx[0] >= 0);
        const uint32_t* m_eos = masks.data() + (size_t) ridx[0] * eng.n_words();
        TEST_CHECK(bit_is_set(m_eos, 100) && bit_is_set(m_eos, 101));
        TEST_CHECK(!bit_is_set(m_eos, tok_of('\n')));
        TEST_CHECK(!bit_is_set(m_eos, tok_of(' ')));
        TEST_CHECK(!bit_is_set(m_eos, tok_of('1')));

        // 2b. Leading whitespace capped at {0,4}, and internal whitespace capped by max_whitespace_cnt=16
        auto g_cap = eng.create_request(sp, err);
        TEST_CHECK(g_cap != nullptr);
        for (int s = 0; s < 4; ++s) {
            T = 1; int32_t w[1] = {0}; int32_t sp_tok = tok_of(' ');
            TEST_CHECK(g_cap->prepare_window(w, T, false, true, masks.data(), n_masks, ridx, err));
            TEST_CHECK(bit_is_set(masks.data() + (size_t) ridx[0] * eng.n_words(), sp_tok));
            TEST_CHECK(g_cap->commit_window(&sp_tok, 0, err));
        }
        T = 1; int32_t w_5th[1] = {0};
        TEST_CHECK(g_cap->prepare_window(w_5th, T, false, true, masks.data(), n_masks, ridx, err));
        const uint32_t* m_after4 = masks.data() + (size_t) ridx[0] * eng.n_words();
        TEST_CHECK(!bit_is_set(m_after4, tok_of(' ')));
        TEST_CHECK(bit_is_set(m_after4, tok_of('[')));

        // Internal whitespace cap check: '{"a":' + 16 spaces allows '1', forbids 17th space
        GrammarSpec sp_obj;
        sp_obj.kind = GrammarKind::JsonSchema;
        sp_obj.payload = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false})";
        auto g_ws = eng.create_request(sp_obj, err);
        TEST_CHECK(g_ws != nullptr);
        for (int32_t y : encode_ascii("{\"a\":")) {
            T = 1; int32_t w[1] = {0};
            TEST_CHECK(g_ws->prepare_window(w, T, false, true, masks.data(), n_masks, ridx, err));
            TEST_CHECK(g_ws->commit_window(&y, 0, err));
        }
        for (int s = 0; s < 16; ++s) {
            T = 1; int32_t w[1] = {0}; int32_t sp_tok = tok_of(' ');
            TEST_CHECK(g_ws->prepare_window(w, T, false, true, masks.data(), n_masks, ridx, err));
            TEST_CHECK(bit_is_set(masks.data() + (size_t) ridx[0] * eng.n_words(), sp_tok));
            TEST_CHECK(g_ws->commit_window(&sp_tok, 0, err));
        }
        T = 1; int32_t w17[1] = {0};
        TEST_CHECK(g_ws->prepare_window(w17, T, false, true, masks.data(), n_masks, ridx, err));
        const uint32_t* m17 = masks.data() + (size_t) ridx[0] * eng.n_words();
        TEST_CHECK(!bit_is_set(m17, tok_of(' ')));
        TEST_CHECK(bit_is_set(m17, tok_of('1')));
    }

    // 3. Think trigger (WaitingTrigger -> Active mid-window & rejected trigger rollback) + T=4 truncation & rollback
    {
        GrammarSpec sp;
        sp.kind = GrammarKind::JsonObject;
        sp.after_token = 97; // </think>
        auto g_spec = eng.create_request(sp, err);
        auto g_ref = eng.create_request(sp, err);
        TEST_CHECK(g_spec && g_ref);

        std::vector<uint32_t> masks_s((size_t) 8 * eng.n_words());
        std::vector<uint32_t> masks_r((size_t) 8 * eng.n_words());
        int32_t ridx_s[8], ridx_r[8];

        // 3a. Rejected trigger: anchor=0, draft=[97, '{'], verifier rejects draft 0 (a=0, emits 'x') -> stays WaitingTrigger
        {
            int32_t w_rej[3] = {0, 97, tok_of('{')};
            int T = 3, nm = 0;
            TEST_CHECK(g_spec->prepare_window(w_rej, T, false, true, masks_s.data(), nm, ridx_s, err));
            TEST_CHECK(!g_spec->is_active());
            int32_t out_rej[3] = {tok_of('x'), 0, 0};
            TEST_CHECK(g_spec->commit_window(out_rej, 0, err));
            TEST_CHECK(!g_spec->is_active());
        }

        // 3b. Window 1: anchor='x' (still thinking), drafts=[97 (</think>), tok('{'), tok('X' - illegal after '{')]
        int32_t w1[4] = {tok_of('x'), 97, tok_of('{'), tok_of('X')};
        int T = 4, nm = 0;
        TEST_CHECK(g_spec->prepare_window(w1, T, false, true, masks_s.data(), nm, ridx_s, err));
        TEST_CHECK(T == 3); // truncated before illegal draft 'X' at index 3!
        TEST_CHECK(ridx_s[0] == -1 && ridx_s[1] >= 0 && ridx_s[2] >= 0);

        // Test explicit rollback_window() restores matcher before committing
        g_spec->rollback_window();
        T = 4;
        TEST_CHECK(g_spec->prepare_window(w1, T, false, true, masks_s.data(), nm, ridx_s, err));
        TEST_CHECK(T == 3);

        // Verifier accepts </think> and '{', and emits '"' at row 2 (a=2)
        int32_t outv1[3] = {97, tok_of('{'), tok_of('"')};
        TEST_CHECK(g_spec->commit_window(outv1, 2, err));
        TEST_CHECK(g_spec->is_active());

        // Step reference T=1 through 97 -> '{' -> '"'
        for (int32_t y : outv1) {
            int T1 = 1, nm1 = 0;
            int32_t wref[1] = {0};
            TEST_CHECK(g_ref->prepare_window(wref, T1, false, true, masks_r.data(), nm1, ridx_r, err));
            TEST_CHECK(g_ref->commit_window(&y, 0, err));
        }

        int32_t w2[4] = {tok_of('"'), tok_of('a'), tok_of('"'), tok_of(':')};
        int Ts = 4, Tr = 1, nms = 0, nmr = 0;
        TEST_CHECK(g_spec->prepare_window(w2, Ts, false, true, masks_s.data(), nms, ridx_s, err));
        TEST_CHECK(g_ref->prepare_window(w2, Tr, false, true, masks_r.data(), nmr, ridx_r, err));
        TEST_CHECK(ridx_s[0] >= 0 && ridx_r[0] >= 0);
        TEST_CHECK(std::memcmp(masks_s.data() + (size_t) ridx_s[0] * eng.n_words(),
                           masks_r.data() + (size_t) ridx_r[0] * eng.n_words(),
                           (size_t) eng.n_words() * sizeof(uint32_t)) == 0);

        // Reject ALL drafts (a = 0, emits 'b' instead of 'a') -> rolls back pushed drafts
        int32_t outv2[4] = {tok_of('b'), 0, 0, 0};
        TEST_CHECK(g_spec->commit_window(outv2, 0, err));
        int32_t yr = tok_of('b');
        TEST_CHECK(g_ref->commit_window(&yr, 0, err));

        int32_t w3[1] = {tok_of('b')};
        Ts = 1; Tr = 1;
        TEST_CHECK(g_spec->prepare_window(w3, Ts, false, true, masks_s.data(), nms, ridx_s, err));
        TEST_CHECK(g_ref->prepare_window(w3, Tr, false, true, masks_r.data(), nmr, ridx_r, err));
        TEST_CHECK(std::memcmp(masks_s.data() + (size_t) ridx_s[0] * eng.n_words(),
                           masks_r.data() + (size_t) ridx_r[0] * eng.n_words(),
                           (size_t) eng.n_words() * sizeof(uint32_t)) == 0);
    }

    // 4. Merged prompt-tail window (WaitingTrigger + Active)
    {
        GrammarSpec sp;
        sp.kind = GrammarKind::JsonObject;
        sp.after_token = 97;
        auto g_wait = eng.create_request(sp, err);
        sp.after_token = -1;
        auto g_act = eng.create_request(sp, err);
        TEST_CHECK(g_wait && g_act);

        std::vector<uint32_t> masks((size_t) 4 * eng.n_words());
        int32_t ridx[4];
        int T = 4, nm = 0;
        int32_t w[4] = {0, 1, 2, 3};
        TEST_CHECK(g_wait->prepare_window(w, T, /*merged=*/true, true, masks.data(), nm, ridx, err));
        TEST_CHECK(nm == 0 && ridx[3] == -1);
        int32_t trig_out[4] = {0, 0, 0, 97};
        TEST_CHECK(g_wait->commit_window(trig_out, 3, err));
        TEST_CHECK(g_wait->is_active());

        T = 4; nm = 0;
        TEST_CHECK(g_act->prepare_window(w, T, /*merged=*/true, true, masks.data(), nm, ridx, err));
        TEST_CHECK(nm == 1 && ridx[0] == -1 && ridx[1] == -1 && ridx[2] == -1 && ridx[3] == 0);
        TEST_CHECK(bit_is_set(masks.data(), tok_of('{')));
        TEST_CHECK(!bit_is_set(masks.data(), tok_of('A')));
    }

    // 5. Fixed-shape batch_mtp (allow_truncate = false) & strict EOS-only on IsTerminated
    {
        GrammarSpec sp;
        sp.kind = GrammarKind::JsonSchema;
        sp.payload = R"({"type":"object","properties":{"x":{"type":"integer"}},"additionalProperties":false})";
        auto g = eng.create_request(sp, err);
        TEST_CHECK(g != nullptr);
        std::vector<uint32_t> masks((size_t) 4 * eng.n_words());
        int32_t ridx[4];

        // 5a. Illegal draft 0 preserves T=2 shape and leaves row 1 unmasked (-1)
        int32_t w[2] = {0, tok_of('Z')};
        int T = 2, nm = 0;
        TEST_CHECK(g->prepare_window(w, T, false, false, masks.data(), nm, ridx, err));
        TEST_CHECK(T == 2 && ridx[0] >= 0 && ridx[1] == -1);
        int32_t outv[2] = {tok_of('{'), 0};
        TEST_CHECK(g->commit_window(outv, 0, err));

        // 5b. Terminating draft '}' in JsonSchema batch-mtp T=2 forbids trailing ws and allows EOS only
        int32_t w_term[2] = {tok_of('{'), tok_of('}')};
        T = 2; nm = 0;
        TEST_CHECK(g->prepare_window(w_term, T, false, false, masks.data(), nm, ridx, err));
        TEST_CHECK(T == 2 && ridx[0] >= 0 && ridx[1] >= 0);
        const uint32_t* m1 = masks.data() + (size_t) ridx[1] * eng.n_words();
        TEST_CHECK(bit_is_set(m1, 100) && bit_is_set(m1, 101));
        TEST_CHECK(!bit_is_set(m1, tok_of('\n')));
        TEST_CHECK(!bit_is_set(m1, tok_of(' ')));
        TEST_CHECK(!bit_is_set(m1, tok_of('a')));
        TEST_CHECK(!bit_is_set(m1, tok_of('{')));
        int32_t out_term[2] = {tok_of('}'), 100};
        TEST_CHECK(g->commit_window(out_term, 1, err));

        // 5c. Strict StructuralTag without trailing ws exercises immediate IsTerminated() == true -> exact 2-bit EOS-only mask
        GrammarSpec sp2;
        sp2.kind = GrammarKind::StructuralTag;
        sp2.payload = R"({"type":"structural_tag","format":{"type":"const_string","value":"{}"}})";
        auto g_exact = eng.create_request(sp2, err);
        TEST_CHECK(g_exact != nullptr);
        T = 1; nm = 0;
        int32_t w_open[1] = {0}, y_open = tok_of('{');
        TEST_CHECK(g_exact->prepare_window(w_open, T, false, true, masks.data(), nm, ridx, err));
        TEST_CHECK(g_exact->commit_window(&y_open, 0, err));
        T = 2; nm = 0;
        int32_t w_close[2] = {tok_of('{'), tok_of('}')};
        TEST_CHECK(g_exact->prepare_window(w_close, T, false, false, masks.data(), nm, ridx, err));
        TEST_CHECK(T == 2 && ridx[0] >= 0 && ridx[1] >= 0);
        const uint32_t* m_exact_eos = masks.data() + (size_t) ridx[1] * eng.n_words();
        TEST_CHECK(count_set_bits(m_exact_eos, eng.n_words(), n_vocab) == 2);
        TEST_CHECK(bit_is_set(m_exact_eos, 100) && bit_is_set(m_exact_eos, 101));
        int32_t out_exact[2] = {tok_of('}'), 100};
        TEST_CHECK(g_exact->commit_window(out_exact, 1, err));
        TEST_CHECK(g_exact->is_terminated());

        int32_t w_after[2] = {tok_of('}'), tok_of('X')};
        T = 2; nm = 0;
        TEST_CHECK(g_exact->prepare_window(w_after, T, false, true, masks.data(), nm, ridx, err));
        TEST_CHECK(T == 1 && ridx[0] >= 0);
        const uint32_t* m_eos = masks.data() + (size_t) ridx[0] * eng.n_words();
        TEST_CHECK(count_set_bits(m_eos, eng.n_words(), n_vocab) == 2);
        TEST_CHECK(bit_is_set(m_eos, 100) && bit_is_set(m_eos, 101));
    }

    // 6. Randomized T=2..8 vs T=1 equivalence fuzz (25 windows with varying accept counts)
    {
        GrammarSpec sp;
        sp.kind = GrammarKind::JsonSchema;
        sp.payload = R"({"type":"object","properties":{"k":{"type":"integer"},"s":{"type":"string"}},"required":["k","s"],"additionalProperties":false})";
        sp.after_token = 97;
        auto g_spec = eng.create_request(sp, err);
        auto g_ref = eng.create_request(sp, err);
        TEST_CHECK(g_spec && g_ref);

        const std::vector<int32_t> target_stream = [&]() {
            std::vector<int32_t> v = {0, 0, 97};
            for (int32_t t : encode_ascii("{\"k\":123,\"s\":\"ok\"}")) v.push_back(t);
            v.push_back(100);
            return v;
        }();

        std::mt19937 rng(42);
        size_t cursor = 1;
        int rounds = 0;
        std::vector<uint32_t> ms((size_t) 8 * eng.n_words()), mr((size_t) eng.n_words());
        int32_t rs[8], rr[1];

        while (cursor < target_stream.size() && rounds < 40) {
            ++rounds;
            int T = (int) std::min<size_t>(2 + (rounds % 7), 8);
            std::vector<int32_t> win((size_t) T, 0);
            win[0] = target_stream[cursor - 1];
            for (int i = 1; i < T; ++i) {
                if ((rounds + i) % 5 == 0 && cursor + (size_t) i < target_stream.size()) {
                    // inject plausible draft perturbation
                    win[(size_t) i] = tok_of(i % 2 ? 'Z' : ',');
                } else if (cursor + (size_t) (i - 1) < target_stream.size()) {
                    win[(size_t) i] = target_stream[cursor + (size_t) (i - 1)];
                }
            }
            int Ts = T, nms = 0;
            TEST_CHECK(g_spec->prepare_window(win.data(), Ts, false, true, ms.data(), nms, rs, err));
            TEST_CHECK(Ts >= 1 && Ts <= T);

            int Tr = 1, nmr = 0;
            int32_t wref[1] = {win[0]};
            TEST_CHECK(g_ref->prepare_window(wref, Tr, false, true, mr.data(), nmr, rr, err));
            TEST_CHECK((rs[0] < 0) == (rr[0] < 0));
            if (rs[0] >= 0) {
                TEST_CHECK(std::memcmp(ms.data() + (size_t) rs[0] * eng.n_words(),
                                   mr.data() + (size_t) rr[0] * eng.n_words(),
                                   (size_t) eng.n_words() * sizeof(uint32_t)) == 0);
            }

            // Pick a valid acceptance index a in [0, Ts - 1]
            int max_a = 0;
            while (max_a + 1 < Ts && cursor + (size_t) max_a < target_stream.size() &&
                   win[(size_t) (max_a + 1)] == target_stream[cursor + (size_t) max_a] &&
                   target_stream[cursor + (size_t) max_a] != 100) {
                ++max_a;
            }
            const int a = (max_a > 0 && (rounds % 3) != 0) ? (1 + (int) (rng() % (unsigned) max_a)) : 0;
            std::vector<int32_t> outv((size_t) Ts, 0);
            for (int j = 0; j < a; ++j) outv[(size_t) j] = win[(size_t) (j + 1)];
            int32_t chosen = target_stream[cursor + (size_t) a];
            if (rs[a] >= 0 && !bit_is_set(ms.data() + (size_t) rs[a] * eng.n_words(), chosen)) {
                auto legal = legal_tokens_in(ms.data() + (size_t) rs[a] * eng.n_words(), n_vocab);
                TEST_CHECK(!legal.empty());
                chosen = legal[0];
            }
            outv[(size_t) a] = chosen;

            TEST_CHECK(g_spec->commit_window(outv.data(), a, err));
            for (int j = 0; j <= a; ++j) {
                if (j > 0) {
                    Tr = 1; nmr = 0;
                    TEST_CHECK(g_ref->prepare_window(&outv[(size_t) j - 1], Tr, false, true, mr.data(), nmr, rr, err));
                }
                TEST_CHECK(g_ref->commit_window(&outv[(size_t) j], 0, err));
            }
            if (chosen == target_stream[cursor + (size_t) a]) {
                cursor += (size_t) (a + 1);
            } else {
                break;
            }
        }
        TEST_CHECK(rounds >= 5);
    }

    // 7. StructuralTag: 0-parameter ping + multi-param get_weather + auto JSON union
    {
        GrammarSpec sp;
        sp.kind = GrammarKind::StructuralTag;
        sp.payload = R"({
            "type": "structural_tag",
            "format": {
                "type": "or",
                "elements": [
                    {
                        "type": "sequence",
                        "elements": [
                            {
                                "type": "plus",
                                "content": {
                                    "type": "or",
                                    "elements": [
                                        {
                                            "type": "sequence",
                                            "elements": [
                                                {"type": "regex", "pattern": "[ \\t\\n\\r]*"},
                                                {
                                                    "type": "tag",
                                                    "begin": {"type": "token", "token": 98},
                                                    "content": {
                                                        "type": "sequence",
                                                        "elements": [
                                                            {"type": "regex", "pattern": "[ \\t\\n\\r]*"},
                                                            {
                                                                "type": "tag",
                                                                "begin": "<function=ping>",
                                                                "content": {
                                                                    "type": "json_schema",
                                                                    "style": "qwen_xml",
                                                                    "json_schema": {"type": "object"}
                                                                },
                                                                "end": "</function>"
                                                            },
                                                            {"type": "regex", "pattern": "[ \\t\\n\\r]*"}
                                                        ]
                                                    },
                                                    "end": {"type": "token", "token": 99}
                                                }
                                            ]
                                        },
                                        {
                                            "type": "sequence",
                                            "elements": [
                                                {"type": "regex", "pattern": "[ \\t\\n\\r]*"},
                                                {
                                                    "type": "tag",
                                                    "begin": {"type": "token", "token": 98},
                                                    "content": {
                                                        "type": "sequence",
                                                        "elements": [
                                                            {"type": "regex", "pattern": "[ \\t\\n\\r]*"},
                                                            {
                                                                "type": "tag",
                                                                "begin": "<function=get_weather>",
                                                                "content": {
                                                                    "type": "json_schema",
                                                                    "style": "qwen_xml",
                                                                    "json_schema": {
                                                                        "type": "object",
                                                                        "properties": {"city": {"type": "string"}},
                                                                        "required": ["city"],
                                                                        "additionalProperties": false
                                                                    }
                                                                },
                                                                "end": "</function>"
                                                            },
                                                            {"type": "regex", "pattern": "[ \\t\\n\\r]*"}
                                                        ]
                                                    },
                                                    "end": {"type": "token", "token": 99}
                                                }
                                            ]
                                        }
                                    ]
                                }
                            },
                            {"type": "regex", "pattern": "[ \\t\\n\\r]*"}
                        ]
                    },
                    {
                        "type": "sequence",
                        "elements": [
                            {"type": "regex", "pattern": "[ \\t\\n\\r]*"},
                            {
                                "type": "json_schema",
                                "style": "json",
                                "json_schema": {
                                    "type": "object",
                                    "properties": {"answer": {"type": "string"}},
                                    "required": ["answer"],
                                    "additionalProperties": false
                                }
                            },
                            {"type": "regex", "pattern": "[ \\t\\n\\r]*"}
                        ]
                    }
                ]
            }
        })";

        // 7a. 0-parameter ping call with single newlines
        auto g_ping = eng.create_request(sp, err);
        TEST_CHECK(g_ping != nullptr);
        std::vector<int32_t> ping_seq = {98};
        for (int32_t t : encode_ascii("\n<function=ping>\n</function>\n")) ping_seq.push_back(t);
        ping_seq.push_back(99);
        TEST_CHECK(g_ping->replay_tokens(ping_seq.data(), (int64_t) ping_seq.size(), err));

        // 7b. Multi-param tool call
        auto g_weather = eng.create_request(sp, err);
        TEST_CHECK(g_weather != nullptr);
        std::vector<int32_t> w_seq = {98};
        for (int32_t t : encode_ascii("\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n")) w_seq.push_back(t);
        w_seq.push_back(99);
        TEST_CHECK(g_weather->replay_tokens(w_seq.data(), (int64_t) w_seq.size(), err));

        // 7c. Auto JSON union branch
        auto g_json = eng.create_request(sp, err);
        TEST_CHECK(g_json != nullptr);
        std::vector<int32_t> j_seq = encode_ascii("\n{\"answer\":\"sunny\"}\n");
        TEST_CHECK(g_json->replay_tokens(j_seq.data(), (int64_t) j_seq.size(), err));
    }

    // 8. Invalid schema fails cleanly without newlines in err
    {
        GrammarSpec sp;
        sp.kind = GrammarKind::JsonSchema;
        sp.payload = "{not valid json";
        auto g = eng.create_request(sp, err);
        TEST_CHECK(g == nullptr);
        TEST_CHECK(!err.empty());
        TEST_CHECK(err.find('\n') == std::string::npos);
        TEST_CHECK(err.find('\r') == std::string::npos);
    }

    // 9. Single-step prepare_step() / commit_step() lifecycle (with after_token trigger & EOS)
    {
        GrammarSpec sp;
        sp.kind = GrammarKind::JsonSchema;
        sp.after_token = 97; // </think>
        sp.payload = R"({"type":"object","properties":{"k":{"type":"integer"}},"required":["k"],"additionalProperties":false})";
        auto g = eng.create_request(sp, err);
        TEST_CHECK(g != nullptr);
        std::vector<uint32_t> mask((size_t) eng.n_words(), 0u);
        bool all_allowed = false;
        TEST_CHECK(g->prepare_step(mask.data(), all_allowed, err));
        TEST_CHECK(all_allowed);
        TEST_CHECK(g->commit_step(tok_of('x'), err));
        TEST_CHECK(!g->is_active());
        TEST_CHECK(g->commit_step(97, err));
        TEST_CHECK(g->is_active());
        for (int32_t y : encode_ascii("{\"k\":7}")) {
            TEST_CHECK(g->prepare_step(mask.data(), all_allowed, err));
            TEST_CHECK(!all_allowed);
            TEST_CHECK(bit_is_set(mask.data(), y));
            TEST_CHECK(g->commit_step(y, err));
        }
        TEST_CHECK(g->prepare_step(mask.data(), all_allowed, err));
        TEST_CHECK(!all_allowed);
        TEST_CHECK(bit_is_set(mask.data(), 100) && bit_is_set(mask.data(), 101));
        TEST_CHECK(!bit_is_set(mask.data(), tok_of(' ')));
        TEST_CHECK(g->commit_step(100, err));
    }

    // 10. Multi-dialect StructuralTag compile & replay: json_tool & xml_kv
    {
        GrammarSpec sp_json_tool;
        sp_json_tool.kind = GrammarKind::StructuralTag;
        sp_json_tool.payload = R"({
            "type":"structural_tag",
            "format":{
                "type":"token_triggered_tags",
                "trigger_tokens":[98],
                "tags":[{
                    "type":"tag",
                    "begin":{"type":"token","token":98},
                    "content":{
                        "type":"sequence",
                        "elements":[
                            {"type":"regex","pattern":"[ \\t\\n\\r]{0,4}"},
                            {
                                "type":"json_schema",
                                "style":"json",
                                "json_schema":{
                                    "type":"object",
                                    "properties":{
                                        "name":{"const":"get_weather"},
                                        "arguments":{
                                            "type":"object",
                                            "properties":{"city":{"type":"string"}},
                                            "required":["city"],
                                            "additionalProperties":false
                                        }
                                    },
                                    "required":["name","arguments"],
                                    "additionalProperties":false
                                }
                            },
                            {"type":"regex","pattern":"[ \\t\\n\\r]{0,4}"}
                        ]
                    },
                    "end":{"type":"token","token":99}
                }],
                "exclude_tokens":[99],
                "at_least_one":false,
                "stop_after_first":false
            }
        })";
        auto gj = eng.create_request(sp_json_tool, err);
        TEST_CHECK(gj != nullptr);
        std::vector<int32_t> jseq = {98};
        for (int32_t t : encode_ascii("\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}\n")) jseq.push_back(t);
        jseq.push_back(99);
        TEST_CHECK(gj->replay_tokens(jseq.data(), (int64_t) jseq.size(), err));

        GrammarSpec sp_xml_kv;
        sp_xml_kv.kind = GrammarKind::StructuralTag;
        sp_xml_kv.payload = R"({
            "type":"structural_tag",
            "format":{
                "type":"triggered_tags",
                "triggers":["<tool_call>"],
                "tags":[{
                    "type":"tag",
                    "begin":"<tool_call>",
                    "content":{
                        "type":"sequence",
                        "elements":[
                            {"type":"const_string","value":"get_weather"},
                            {"type":"regex","pattern":"[ \\t\\n\\r]{0,4}"},
                            {"type":"const_string","value":"<arg_key>city</arg_key>"},
                            {"type":"regex","pattern":"[ \\t\\n\\r]{0,4}"},
                            {"type":"tag","begin":"<arg_value>","content":{"type":"any_text"},"end":"</arg_value>"},
                            {"type":"regex","pattern":"[ \\t\\n\\r]{0,4}"}
                        ]
                    },
                    "end":"</tool_call>"
                }],
                "excludes":["</tool_call>"],
                "at_least_one":false,
                "stop_after_first":false
            }
        })";
        auto gx = eng.create_request(sp_xml_kv, err);
        TEST_CHECK(gx != nullptr);
        std::vector<int32_t> xseq = {98};
        for (int32_t t : encode_ascii("get_weather\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n")) xseq.push_back(t);
        xseq.push_back(99);
        TEST_CHECK(gx->replay_tokens(xseq.data(), (int64_t) xseq.size(), err));
    }

    std::printf("constrained_test (synthetic): ALL PASSED\n");
}

#endif  // STRATA_HAVE_XGRAMMAR

}  // namespace

int main(int argc, char** argv) {
    std::string tok_dir;
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tokenizer-dir") == 0 && i + 1 < argc) {
            tok_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            json_out = argv[++i];
        }
    }
    run_core_cpu_tests();
#if defined(STRATA_HAVE_XGRAMMAR)
    run_synthetic_tests();
    if (!tok_dir.empty()) {
        strata::grammar::test::run_real_tokenizer_bench(tok_dir, json_out);
    }
#else
    (void) tok_dir;
    (void) json_out;
#endif
    return 0;
}
