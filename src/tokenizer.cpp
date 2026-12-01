// SPDX-License-Identifier: Apache-2.0
#include "tokenizer.h"
#include "unicode.h"

#include "file_path.h"
#include <algorithm>
#include <climits>
#include <fstream>

namespace magi2
{
namespace
{
const size_t max_tokens = 7000;
struct Character
{
    int cp, offset, category;
};
struct Decomposed
{
    int cp, change, combining;
};

bool linebreak(int cp)
{
    return cp == 10 || cp == 13;
}
bool space(const Character& c)
{
    return (c.cp >= 9 && c.cp <= 13) || c.cp == 0x85 || c.category == unicode::Separator;
}
bool punctuation(const Character& c)
{
    return !space(c) && c.category != unicode::Letter && c.category != unicode::Mark && c.category != unicode::Number;
}
bool isolated(int c)
{
    // Match the scalar ranges actually isolated by the published tokenizer.
    // Its Oniguruma pattern interprets the final uppercase U escape literally.
    return (c >= 0x30 && c <= 0x55) || (c >= 0x1100 && c <= 0x11ff) || (c >= 0x2e80 && c <= 0xa4cf)
        || (c >= 0xa840 && c <= 0xd7af) || (c >= 0xf900 && c <= 0xfaff) || (c >= 0xfe30 && c <= 0xfe4f)
        || (c >= 0xff65 && c <= 0xffdc);
}
uint64_t pair_key(int a, int b)
{
    return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
}

// Track character offsets through NFC. Composed characters take the first
// input offset and the normalization consumes the following components.
bool combining_order(const Decomposed& a, const Decomposed& b)
{
    return a.combining < b.combining;
}
bool longest_first(const std::pair<std::string, int>& a, const std::pair<std::string, int>& b)
{
    return a.first.size() > b.first.size();
}
void sort_combining_marks(std::vector<Decomposed>& parts, size_t& pending)
{
    std::stable_sort(parts.begin() + pending, parts.end(), combining_order);
    pending = parts.size();
}

int normalize(const std::string& text, size_t first, size_t last, int& offset, std::vector<Character>& chars)
{
    chars.clear();
    std::vector<Decomposed> parts;
    size_t pending = 0;
    int length = 0;
    for (size_t i = first; i < last;)
    {
        int cp;
        int len = unicode::decode(text.data() + i, last - i, cp);
        if (len <= 0)
            return -1;
        i += len;
        length++;
        int decomp[4];
        int n = unicode::decompose(cp, decomp);
        for (int j = 0; j < n; j++)
        {
            int cc = unicode::combining_class(decomp[j]);
            if (!cc)
                sort_combining_marks(parts, pending);
            {
                Decomposed element = { decomp[j], j != 0, cc };
                parts.push_back(element);
            }
        }
    }
    sort_combining_marks(parts, pending);

    std::vector<Decomposed> composed;
    int starter = -1;
    int previous_class = 0;

    for (size_t part_index = 0; part_index < parts.size(); ++part_index)
    {
        Decomposed part = parts[part_index];

        if (starter >= 0 && (previous_class == 0 || previous_class < part.combining))
        {
            const int cp = unicode::compose(composed[starter].cp, part.cp);
            if (cp >= 0)
            {
                composed[starter].cp = cp;
                composed[starter].change += part.change - 1;
                continue;
            }
        }
        if (!part.combining)
            starter = int(composed.size());
        composed.push_back(part);
        previous_class = part.combining;
    }

    int pos = offset;

    for (size_t part_index = 0; part_index < composed.size(); ++part_index)
    {
        Decomposed part = composed[part_index];

        int at = part.change > 0 ? pos - 1 : pos;
        {
            Character element = { part.cp, at, unicode::category(part.cp) };
            chars.push_back(element);
        }
        if (part.change <= 0)
            pos += 1 - part.change;
    }

    offset += length;
    return pos == offset ? 0 : -1;
}

size_t piece_end(const std::vector<Character>& a, size_t i, size_t stop)
{
    if (a[i].cp == 39)
    {
        {
            const char* ending_values[] = { "s", "t", "re", "ve", "m", "ll", "d" };
            for (size_t ending_index = 0; ending_index < sizeof(ending_values) / sizeof(ending_values[0]);
                ++ending_index)
            {
                const char* ending = ending_values[ending_index];

                size_t j = i + 1;
                const char* p = ending;
                while (*p && j < stop && (a[j].cp == *p || a[j].cp == *p - ('a' - 'A')))
                {
                    j++;
                    p++;
                }
                if (!*p)
                    return j;
            }
        }
    }
    size_t j = i;
    if (!linebreak(a[j].cp) && a[j].category != unicode::Letter && a[j].category != unicode::Number && j + 1 < stop
        && (a[j + 1].category == unicode::Letter || a[j + 1].category == unicode::Mark))
        j++;
    if (a[j].category == unicode::Letter || a[j].category == unicode::Mark)
    {
        do
        {
            j++;
        } while (j < stop && (a[j].category == unicode::Letter || a[j].category == unicode::Mark));
        return j;
    }
    if (a[i].category == unicode::Number)
        return i + 1;
    j = i + (a[i].cp == ' ' && i + 1 < stop);
    if (punctuation(a[j]))
    {
        do
        {
            j++;
        } while (j < stop && punctuation(a[j]));
        while (j < stop && linebreak(a[j].cp))
            j++;
        return j;
    }
    j = i;
    size_t last_line = i;
    while (j < stop && space(a[j]))
    {
        if (linebreak(a[j].cp))
            last_line = j + 1;
        j++;
    }
    if (last_line > i)
        return last_line;
    if (j < stop && j > i + 1)
        return j - 1;
    return std::max(i + 1, j);
}
}

int Tokenizer::load(const std::string& dir)
{
    std::map<std::string, int> ids;
    const std::string processor = dir + "/processor/";
    std::ifstream vocab(native_path(processor + "vocab.txt").c_str(), std::ios::binary);
    std::ifstream pairs(native_path(processor + "merges.txt").c_str(), std::ios::binary);
    std::ifstream special(native_path(processor + "added_tokens.txt").c_str(), std::ios::binary);
    if (!vocab || !pairs || !special)
        return -1;

    std::string s;
    while (std::getline(vocab, s))
    {
        if (!s.empty() && s[s.size() - 1] == '\r')
            s.erase(s.size() - 1);
        if (s.empty() || !ids.insert(std::make_pair(s, int(ids.size()))).second)
            return -1;
    }
    if (!vocab.eof() || ids.size() != 248070)
        return -1;
    int extra = 256;
    for (int i = 0; i < 256; i++)
    {
        bool direct = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174);
        uint8_t str[4];
        int len = unicode::encode(direct ? i : extra++, str);
        std::map<std::string, int>::iterator token = ids.find(std::string(reinterpret_cast<char*>(str), len));
        if (token == ids.end())
            return -1;
        bytes[i] = token->second;
    }
    merges.clear();

    while (std::getline(pairs, s))
    {
        if (!s.empty() && s[s.size() - 1] == '\r')
            s.erase(s.size() - 1);
        size_t split = s.find(' ');
        if (split == std::string::npos)
            return -1;
        std::string a = s.substr(0, split), b = s.substr(split + 1);
        std::map<std::string, int>::iterator left = ids.find(a), right = ids.find(b), both = ids.find(a + b);
        if (left == ids.end() || right == ids.end() || both == ids.end())
            return -1;
        Merge merge = { int(merges.size()), both->second };
        if (!merges.insert(std::make_pair(pair_key(left->second, right->second), merge)).second)
            return -1;
    }
    added.clear();
    while (std::getline(special, s))
    {
        if (!s.empty() && s[s.size() - 1] == '\r')
            s.erase(s.size() - 1);
        std::map<std::string, int>::iterator it = ids.find(s);
        if (it == ids.end())
            return -1;
        added.push_back(std::make_pair(s, it->second));
    }
    std::sort(added.begin(), added.end(), longest_first);
    return pairs.eof() && special.eof() && merges.size() == 247587 && added.size() == 26 ? 0 : -1;
}

void Tokenizer::append_piece(std::vector<Token>& piece, std::vector<Token>& output) const
{
    while (piece.size() >= 2)
    {
        uint64_t best = 0;
        Merge choice = { INT_MAX, -1 };
        for (size_t i = 1; i < piece.size(); i++)
        {
            uint64_t key = pair_key(piece[i - 1].id, piece[i].id);
            std::map<uint64_t, Merge>::const_iterator it = merges.find(key);
            if (it != merges.end() && it->second.rank < choice.rank)
            {
                best = key;
                choice = it->second;
            }
        }
        if (choice.token < 0)
            break;
        size_t count = 0;
        for (size_t i = 0; i < piece.size(); i++)
        {
            Token t = piece[i];
            if (i + 1 < piece.size() && pair_key(t.id, piece[i + 1].id) == best)
            {
                t.id = choice.token;
                t.end = piece[++i].end;
            }
            piece[count++] = t;
        }
        piece.resize(count);
    }
    size_t count = std::min(piece.size(), max_tokens - output.size());
    output.insert(output.end(), piece.begin(), piece.begin() + count);
}

int Tokenizer::encode_plain(
    const std::string& text, size_t first, size_t last, int& offset, std::vector<Token>& output) const
{
    std::vector<Character> chars;
    std::vector<Token> piece;
    if (normalize(text, first, last, offset, chars))
        return -1;
    for (size_t i = 0; i < chars.size() && output.size() < max_tokens;)
    {
        size_t stop = i + 1;
        if (!isolated(chars[i].cp))
            while (stop < chars.size() && !isolated(chars[stop].cp))
                stop++;
        do
        {
            size_t end = piece_end(chars, i, stop);
            piece.clear();
            for (; i < end; i++)
            {
                uint8_t str[4];
                int len = unicode::encode(chars[i].cp, str);
                for (int j = 0; j < len; j++)
                {
                    Token element = { bytes[str[j]], chars[i].offset, chars[i].offset + 1 };
                    piece.push_back(element);
                }
            }
            append_piece(piece, output);
        } while (i < stop && output.size() < max_tokens);
    }
    return 0;
}

int Tokenizer::encode(const std::string& text, std::vector<Token>& output) const
{
    output.clear();
    if (added.empty() || text.size() >= INT_MAX)
        return -1;
    int offset = 0;
    size_t start = 0;
    size_t next = text.find('<');
    while (next != std::string::npos && output.size() < max_tokens)
    {
        size_t after = next + 1;

        for (size_t token_index = 0; token_index < added.size(); ++token_index)
        {
            const std::pair<std::string, int>& token = added[token_index];

            if (text.compare(next, token.first.size(), token.first))
                continue;
            if (encode_plain(text, start, next, offset, output))
                return -1;
            int end = offset + int(token.first.size());
            if (output.size() < max_tokens)
            {
                Token element = { token.second, offset, end };
                output.push_back(element);
            }
            offset = end;
            start = after = next + token.first.size();
            break;
        }

        next = text.find('<', after);
    }
    return output.size() == max_tokens ? 0 : encode_plain(text, start, text.size(), offset, output);
}
}
