// src/grammar/constrained_bench.cpp - Real-tokenizer 248K benchmark for Strata XGrammar.
#include "constrained_bench_internal.hpp"
#include "strata/grammar/constrained.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#if defined(STRATA_HAVE_XGRAMMAR)

namespace strata::grammar::test {
namespace {

#define BENCH_CHECK(cond)                                                                   \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "BENCH_CHECK failed at %s:%d: %s\n", __FILE__, __LINE__,   \
                         #cond);                                                            \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

bool bit_is_set(const uint32_t* mask, int32_t tid) {
    return ((mask[tid >> 5] >> (tid & 31)) & 1u) != 0u;
}

double us_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

void run_real_tokenizer_bench(const std::string& tok_dir, const std::string& json_out) {
    const int n_vocab = 248320;
    const std::vector<int64_t> eos_ids = {248046, 248044};
    const int32_t think_end_id = 248069;

    const auto ti0 = std::chrono::steady_clock::now();
    GrammarEngine eng;
    std::string err;
    if (!eng.init(tok_dir, n_vocab, eos_ids, err)) {
        std::fprintf(stderr, "real tokenizer init failed: %s\n", err.c_str());
        std::exit(1);
    }
    const double init_ms = us_since(ti0) / 1000.0;
    BENCH_CHECK(eng.ready());
    BENCH_CHECK(eng.n_words() == (n_vocab + 31) / 32);

    auto measure_compile = [&](const GrammarSpec& sp, double& cold_ms, double& warm_us) {
        const auto c0 = std::chrono::steady_clock::now();
        auto g = eng.create_request(sp, err);
        cold_ms = us_since(c0) / 1000.0;
        BENCH_CHECK(g != nullptr);
        const int iters = 20;
        const auto w0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            auto g2 = eng.create_request(sp, err);
            BENCH_CHECK(g2 != nullptr);
        }
        warm_us = us_since(w0) / iters;
        return g;
    };

    GrammarSpec sp_obj;
    sp_obj.kind = GrammarKind::JsonObject;
    sp_obj.after_token = think_end_id;
    double obj_cold_ms = 0, obj_warm_us = 0;
    auto g_obj = measure_compile(sp_obj, obj_cold_ms, obj_warm_us);

    GrammarSpec sp_nested;
    sp_nested.kind = GrammarKind::JsonSchema;
    sp_nested.after_token = think_end_id;
    sp_nested.payload = R"({
        "type":"object",
        "properties":{
            "items":{"type":"array","items":{"type":"object","properties":{"id":{"type":"integer"},"tag":{"enum":["a","b","c"]}},"required":["id","tag"]}},
            "meta":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}
        },
        "required":["items","meta"],
        "additionalProperties":false
    })";
    double nested_cold_ms = 0, nested_warm_us = 0;
    auto g_nested = measure_compile(sp_nested, nested_cold_ms, nested_warm_us);

    GrammarSpec sp_arr;
    sp_arr.kind = GrammarKind::JsonSchema;
    sp_arr.payload = R"({"type":"array","items":{"type":"integer"}})";
    double arr_cold_ms = 0, arr_warm_us = 0;
    auto g_arr = measure_compile(sp_arr, arr_cold_ms, arr_warm_us);

    GrammarSpec sp_tag;
    sp_tag.kind = GrammarKind::StructuralTag;
    sp_tag.after_token = think_end_id;
    sp_tag.payload = R"({
        "type":"structural_tag",
        "format":{
            "type":"or",
            "elements":[
                {
                    "type":"sequence",
                    "elements":[
                        {
                            "type":"plus",
                            "content":{
                                "type":"sequence",
                                "elements":[
                                    {"type":"regex","pattern":"[ \\t\\n\\r]*"},
                                    {
                                        "type":"tag",
                                        "begin":{"type":"token","token":248058},
                                        "content":{
                                            "type":"sequence",
                                            "elements":[
                                                {"type":"regex","pattern":"[ \\t\\n\\r]*"},
                                                {
                                                    "type":"tag",
                                                    "begin":"<function=get_weather>",
                                                    "content":{
                                                        "type":"json_schema",
                                                        "style":"qwen_xml",
                                                        "json_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}
                                                    },
                                                    "end":"</function>"
                                                },
                                                {"type":"regex","pattern":"[ \\t\\n\\r]*"}
                                            ]
                                        },
                                        "end":{"type":"token","token":248059}
                                    }
                                ]
                            }
                        },
                        {"type":"regex","pattern":"[ \\t\\n\\r]*"}
                    ]
                },
                {
                    "type":"sequence",
                    "elements":[
                        {"type":"regex","pattern":"[ \\t\\n\\r]*"},
                        {"type":"json_schema","style":"json","json_schema":{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}},
                        {"type":"regex","pattern":"[ \\t\\n\\r]*"}
                    ]
                }
            ]
        }
    })";
    double tag_cold_ms = 0, tag_warm_us = 0;
    auto g_tag = measure_compile(sp_tag, tag_cold_ms, tag_warm_us);
    BENCH_CHECK(g_tag != nullptr);

    GrammarSpec sp_json_tool;
    sp_json_tool.kind = GrammarKind::StructuralTag;
    sp_json_tool.after_token = think_end_id;
    sp_json_tool.payload = R"({
        "type":"structural_tag",
        "format":{
            "type":"token_triggered_tags",
            "trigger_tokens":[248058],
            "tags":[{
                "type":"tag",
                "begin":{"type":"token","token":248058},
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
                                    "arguments":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}
                                },
                                "required":["name","arguments"],
                                "additionalProperties":false
                            }
                        },
                        {"type":"regex","pattern":"[ \\t\\n\\r]{0,4}"}
                    ]
                },
                "end":{"type":"token","token":248059}
            }],
            "exclude_tokens":[248059],
            "at_least_one":false,
            "stop_after_first":false
        }
    })";
    double jtool_cold_ms = 0, jtool_warm_us = 0;
    auto g_jtool = measure_compile(sp_json_tool, jtool_cold_ms, jtool_warm_us);
    BENCH_CHECK(g_jtool != nullptr);

    GrammarSpec sp_ling32_kv;
    sp_ling32_kv.kind = GrammarKind::StructuralTag;
    sp_ling32_kv.after_token = think_end_id;
    sp_ling32_kv.payload = R"({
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
    double ling32_cold_ms = 0, ling32_warm_us = 0;
    auto g_ling32 = measure_compile(sp_ling32_kv, ling32_cold_ms, ling32_warm_us);
    BENCH_CHECK(g_ling32 != nullptr);

    GrammarSpec sp_hy4_kv;
    sp_hy4_kv.kind = GrammarKind::StructuralTag;
    sp_hy4_kv.payload = R"({
        "type":"structural_tag",
        "format":{
            "type":"triggered_tags",
            "triggers":["<tool_call:opensource>"],
            "tags":[{
                "type":"tag",
                "begin":"<tool_call:opensource>",
                "content":{
                    "type":"sequence",
                    "elements":[
                        {"type":"const_string","value":"get_weather"},
                        {"type":"regex","pattern":"[ \\t\\n\\r]{0,4}"},
                        {"type":"const_string","value":"<arg_key:opensource>city</arg_key:opensource>"},
                        {"type":"regex","pattern":"[ \\t\\n\\r]{0,4}"},
                        {"type":"tag","begin":"<arg_value:opensource>","content":{"type":"any_text"},"end":"</arg_value:opensource>"},
                        {"type":"regex","pattern":"[ \\t\\n\\r]{0,4}"}
                    ]
                },
                "end":"</tool_call:opensource>"
            }],
            "excludes":["</tool_call:opensource>"],
            "at_least_one":false,
            "stop_after_first":false
        }
    })";
    double hy4_cold_ms = 0, hy4_warm_us = 0;
    auto g_hy4 = measure_compile(sp_hy4_kv, hy4_cold_ms, hy4_warm_us);
    BENCH_CHECK(g_hy4 != nullptr);

    // Measure FillNextTokenBitmask / prepare_window T=1,2,4,8 and rollback_window on real 248,320 vocab
    std::vector<uint32_t> masks((size_t) 16 * eng.n_words());
    int32_t ridx[16];
    int T = 2, nm = 0;
    int32_t trigger_w[2] = {0, think_end_id};
    BENCH_CHECK(g_obj->prepare_window(trigger_w, T, false, true, masks.data(), nm, ridx, err));
    int32_t outv_trig[2] = {think_end_id, 0};
    BENCH_CHECK(ridx[1] >= 0);
    int32_t start_tok = -1;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (bit_is_set(masks.data() + (size_t) ridx[1] * eng.n_words(), v)) {
            start_tok = v;
            break;
        }
    }
    BENCH_CHECK(start_tok >= 0);
    outv_trig[1] = start_tok;
    BENCH_CHECK(g_obj->commit_window(outv_trig, 1, err));
    BENCH_CHECK(g_obj->is_active());

    std::vector<int32_t> valid_chain = {start_tok};
    for (int step = 0; step < 8; ++step) {
        int T1 = 1, nm1 = 0;
        int32_t w1[1] = {valid_chain.back()};
        BENCH_CHECK(g_nested->prepare_window(w1, T1, false, true, masks.data(), nm1, ridx, err));
        int32_t pick = -1;
        if (ridx[0] >= 0) {
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (bit_is_set(masks.data() + (size_t) ridx[0] * eng.n_words(), v) && v != 248046 && v != 248044) {
                    pick = v;
                    break;
                }
            }
        } else {
            pick = start_tok;
        }
        BENCH_CHECK(pick >= 0);
        if (step == 0) {
            int32_t trigger_nested[1] = {think_end_id};
            BENCH_CHECK(g_nested->commit_window(trigger_nested, 0, err));
            valid_chain.clear();
            valid_chain.push_back(think_end_id);
        } else {
            BENCH_CHECK(g_nested->commit_window(&pick, 0, err));
            valid_chain.push_back(pick);
        }
    }
    BENCH_CHECK((int) valid_chain.size() >= 8);

    auto bench_T = [&](int kT, double& prep_us, double& rb_us) {
        const int reps = 50;
        double sum_p = 0.0, sum_r = 0.0;
        for (int i = 0; i < reps; ++i) {
            int curT = kT;
            int nm_cur = 0;
            const auto p0 = std::chrono::steady_clock::now();
            BENCH_CHECK(g_nested->prepare_window(valid_chain.data(), curT, false, true, masks.data(), nm_cur, ridx, err));
            sum_p += us_since(p0);
            const auto r0 = std::chrono::steady_clock::now();
            g_nested->rollback_window();
            sum_r += us_since(r0);
        }
        prep_us = sum_p / reps;
        rb_us = sum_r / reps;
    };

    double p1 = 0, r1 = 0, p2 = 0, r2 = 0, p4 = 0, r4 = 0, p8 = 0, r8 = 0;
    bench_T(1, p1, r1);
    bench_T(2, p2, r2);
    bench_T(4, p4, r4);
    bench_T(8, p8, r8);

    std::printf(
        "constrained_test (Qwen4 248k): init=%.2f ms, obj_cold=%.2f ms (warm=%.1f us), "
        "nested_cold=%.2f ms (warm=%.1f us), arr_cold=%.2f ms, tag_cold=%.2f ms (warm=%.1f us), "
        "json_tool_cold=%.2f ms (warm=%.1f us), ling32_cold=%.2f ms (warm=%.1f us), hy4_cold=%.2f ms (warm=%.1f us), "
        "prepare_T1=%.1f us, T2=%.1f us, T4=%.1f us, T8=%.1f us\n",
        init_ms, obj_cold_ms, obj_warm_us, nested_cold_ms, nested_warm_us, arr_cold_ms,
        tag_cold_ms, tag_warm_us, jtool_cold_ms, jtool_warm_us, ling32_cold_ms, ling32_warm_us, hy4_cold_ms, hy4_warm_us,
        p1, p2, p4, p8);

    if (!json_out.empty()) {
        std::ofstream jf(json_out);
        jf << "{\n"
           << "  \"n_vocab\": " << n_vocab << ",\n"
           << "  \"n_words\": " << eng.n_words() << ",\n"
           << "  \"tokenizer_init_ms\": " << init_ms << ",\n"
           << "  \"compile\": {\n"
           << "    \"json_object\": {\"cold_ms\": " << obj_cold_ms << ", \"warm_us\": " << obj_warm_us << "},\n"
           << "    \"nested_json_schema\": {\"cold_ms\": " << nested_cold_ms << ", \"warm_us\": " << nested_warm_us << "},\n"
           << "    \"array_json_schema\": {\"cold_ms\": " << arr_cold_ms << ", \"warm_us\": " << arr_warm_us << "},\n"
           << "    \"qwen_xml_auto_tag\": {\"cold_ms\": " << tag_cold_ms << ", \"warm_us\": " << tag_warm_us << "},\n"
           << "    \"json_tool_auto_tag\": {\"cold_ms\": " << jtool_cold_ms << ", \"warm_us\": " << jtool_warm_us << "},\n"
           << "    \"ling32_xml_kv_auto_tag\": {\"cold_ms\": " << ling32_cold_ms << ", \"warm_us\": " << ling32_warm_us << "},\n"
           << "    \"hy4_xml_kv_auto_tag\": {\"cold_ms\": " << hy4_cold_ms << ", \"warm_us\": " << hy4_warm_us << "}\n"
           << "  },\n"
           << "  \"window_latency_us\": {\n"
           << "    \"T1\": {\"prepare_us\": " << p1 << ", \"rollback_us\": " << r1 << "},\n"
           << "    \"T2\": {\"prepare_us\": " << p2 << ", \"rollback_us\": " << r2 << "},\n"
           << "    \"T4\": {\"prepare_us\": " << p4 << ", \"rollback_us\": " << r4 << "},\n"
           << "    \"T8\": {\"prepare_us\": " << p8 << ", \"rollback_us\": " << r8 << "}\n"
           << "  },\n"
           << "  \"status\": \"passed\"\n"
           << "}\n";
    }
}

}  // namespace strata::grammar::test

#endif  // STRATA_HAVE_XGRAMMAR
