// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "array.h"
#include <map>
#include <stdint.h>
#include <string>
#include <vector>

namespace magi2
{
struct Token
{
    int id;
    int begin;
    int end;
};

class Tokenizer
{
public:
    int load(const std::string& model_dir);
    int encode(const std::string& text, std::vector<Token>& tokens) const;

private:
    struct Merge
    {
        int rank, token;
    };
    Array<int, 256> bytes;
    std::map<uint64_t, Merge> merges;
    std::vector<std::pair<std::string, int> > added;

    int encode_plain(const std::string& text, size_t first, size_t last, int& offset, std::vector<Token>& output) const;
    void append_piece(std::vector<Token>& piece, std::vector<Token>& output) const;
};
}
