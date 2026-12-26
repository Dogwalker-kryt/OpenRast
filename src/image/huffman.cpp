/**
 * @file
 * @brief huffman codes with a longest length, and the bits of their symbols
 */

#include "huffman.hpp"
#include <algorithm>

namespace openrast {

void canonical_codes(const uint8_t *lengths, const int count, uint16_t *codes) {
    int per_length[16] = {};
    for (int i = 0; i < count; ++i) ++per_length[lengths[i]];
    per_length[0] = 0;
    int next_code[16] = {};
    for (int length = 1, code = 0; length < 16; ++length) {
        code = (code + per_length[length - 1]) << 1;
        next_code[length] = code;
    }
    for (int i = 0; i < count; ++i) {
        codes[i] = 0;
        const int length = lengths[i];
        if (length == 0) continue;
        const int code = next_code[length]++;
        int reversed = 0;
        for (int bit = 0; bit < length; ++bit) reversed |= ((code >> bit) & 1) << (length - 1 - bit);
        codes[i] = static_cast<uint16_t>(reversed);
    }
}

void huffman_lengths(const uint32_t *frequencies, const int count, const int max_bits, uint8_t *lengths) {
    std::vector<uint32_t> freq(frequencies, frequencies + count);
    for (int i = 0, used = static_cast<int>(std::count_if(freq.begin(), freq.end(), [](uint32_t f) { return f != 0; }));
         used < 2 && i < count; ++i) {
        if (freq[i] == 0) {
            freq[i] = 1;
            ++used;
        }
    }

    // the symbols that occur from the rarest to the most frequent, ties by symbol so the result is well defined
    std::vector<int> symbols;
    for (int i = 0; i < count; ++i) {
        lengths[i] = 0;
        if (freq[i] != 0) symbols.push_back(i);
    }
    std::sort(symbols.begin(), symbols.end(), [&](const int a, const int b) { return freq[a] != freq[b] ? freq[a] < freq[b] : a < b; });

    // the tree with two queues: the leaves in that order, and the inner nodes, which are made in order of weight too
    const int n = static_cast<int>(symbols.size());
    std::vector<uint64_t> weight(static_cast<size_t>(2 * n - 1));
    std::vector<int> parent(static_cast<size_t>(2 * n - 1), -1);
    for (int i = 0; i < n; ++i) weight[i] = freq[symbols[i]];
    int leaf = 0;
    int inner = n;
    const auto lightest = [&](const int made) {
        if (leaf < n && (inner >= made || weight[leaf] <= weight[inner])) return leaf++;
        return inner++;
    };
    for (int made = n; made < 2 * n - 1; ++made) {
        const int a = lightest(made);
        const int b = lightest(made);
        weight[made] = weight[a] + weight[b];
        parent[a] = parent[b] = made;
    }

    // a node's parent comes after it, so going backwards from the root gives every depth
    std::vector<int> depth(static_cast<size_t>(2 * n - 1), 0);
    for (int i = 2 * n - 3; i >= 0; --i) depth[i] = depth[parent[i]] + 1;
    int per_length[64] = {};
    for (int i = 0; i < n; ++i) ++per_length[std::min(depth[i], 63)];

    // deeper leaves move up to max_bits, which makes the code over-full; then, while it is, a leaf at max_bits goes
    // away and a shorter one splits into two (miniz does it the same way)
    for (int length = max_bits + 1; length < 64; ++length) {
        per_length[max_bits] += per_length[length];
        per_length[length] = 0;
    }
    uint32_t kraft = 0; // in units of 2^-max_bits, a complete code has exactly 2^max_bits
    for (int length = 1; length <= max_bits; ++length) kraft += static_cast<uint32_t>(per_length[length]) << (max_bits - length);
    while (kraft > (1u << max_bits)) {
        --per_length[max_bits];
        for (int length = max_bits - 1; length > 0; --length) {
            if (per_length[length] != 0) {
                --per_length[length];
                per_length[length + 1] += 2;
                break;
            }
        }
        --kraft;
    }

    // the longest codes for the rarest symbols
    int next = 0;
    for (int length = max_bits; length >= 1; --length) {
        for (int k = 0; k < per_length[length]; ++k) lengths[symbols[next++]] = static_cast<uint8_t>(length);
    }
}

} // namespace openrast
