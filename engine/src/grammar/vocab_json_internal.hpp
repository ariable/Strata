// src/grammar/vocab_json_internal.hpp - Internal JSON helpers for grammar tokenizer loading.
#pragma once

#include <string>
#include <vector>

namespace strata::grammar::detail {

bool read_file_bytes(const std::string& path, std::string& out, std::string& err);
bool parse_vocab_json(const std::string& json_text, int n_vocab, std::vector<std::string>& out, std::string& err);
bool parse_token_type_json(const std::string& json_text, std::vector<int>& out);

}  // namespace strata::grammar::detail
