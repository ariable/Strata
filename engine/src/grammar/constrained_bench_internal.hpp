// src/grammar/constrained_bench_internal.hpp - Internal declaration for real-tokenizer grammar benchmark.
#pragma once

#include <string>

namespace strata::grammar::test {

#if defined(STRATA_HAVE_XGRAMMAR)
void run_real_tokenizer_bench(const std::string& tok_dir, const std::string& json_out);
#endif

}  // namespace strata::grammar::test
