/**
 * @file
 * @brief deflate compression: LZ77 through hash chains with a lazy look one byte ahead, blocks cut where that makes
 *        the output smaller, and per block whichever is smallest of a dynamic Huffman code, the fixed code and storing
 *        the bytes
 */

#include "deflate.hpp"
#include "inflate.hpp"
#include <algorithm>
#include <cstring>

namespace openrast {

namespace {

constexpr int MIN_MATCH = 3;
constexpr int MAX_MATCH = 258;
constexpr int64_t WINDOW = 32768;         // the farthest back a match can start
constexpr int HASH_BITS = 15;
constexpr int MAX_CHAIN = 128;            // candidates looked at per position, as many as zlib's default level
constexpr int NICE_MATCH = 128;           // a match this long ends the search
constexpr int LAZY_LIMIT = 32;            // a match this long is taken without looking one byte further
constexpr int TOO_FAR = 4096;             // a 3 byte match from farther back is left out, as zlib does
constexpr size_t STORED_MAX = 65535;      // bytes in one stored block
// literals and matches collected before they are cut into blocks: as many as one stored block holds, so that data
// without any match needs one stored block for each
constexpr size_t BUFFER_SYMBOLS = STORED_MAX;
constexpr size_t MIN_BLOCK_SYMBOLS = 1 << 11; // a block that would be shorter isn't split any further

constexpr int LITLEN_CODES = 286;
constexpr int FIXED_LITLEN_CODES = 288;
constexpr int DIST_CODES = 30;
constexpr int CODELEN_CODES = 19;
constexpr int END_OF_BLOCK = 256;

constexpr uint16_t LENGTH_BASE[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr uint8_t LENGTH_EXTRA[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr uint16_t DIST_BASE[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,    97,    129,
                                    193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr uint8_t DIST_EXTRA[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
// the order the lengths of the code length code are sent in
constexpr uint8_t CODELEN_ORDER[CODELEN_CODES] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

/**
 * @brief the canonical codes for the lengths (rfc 1951 3.2.2), bit reversed because deflate sends codes from the
 *        top bit while everything else goes out from the bottom bit
 */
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

struct tables_t {
    uint8_t length_code[MAX_MATCH + 1]; // index into LENGTH_BASE for lengths 3..258
    uint8_t dist_code[WINDOW + 1];      // index into DIST_BASE for distances 1..32768
    uint32_t crc[256];
    // the fixed code of rfc 1951 3.2.6; it has 288 literal/length symbols, the last two never occur but count for the
    // canonical codes of the others
    uint8_t fixed_litlen_lengths[FIXED_LITLEN_CODES];
    uint16_t fixed_litlen_codes[FIXED_LITLEN_CODES];
    uint8_t fixed_dist_lengths[DIST_CODES];
    uint16_t fixed_dist_codes[DIST_CODES];

    tables_t()
        : length_code(), dist_code(), crc(), fixed_litlen_lengths(), fixed_litlen_codes(), fixed_dist_lengths(),
          fixed_dist_codes() {
        for (int code = 0, length = MIN_MATCH; length <= MAX_MATCH; ++length) {
            while (code < 28 && LENGTH_BASE[code + 1] <= length) ++code;
            length_code[length] = static_cast<uint8_t>(code);
        }
        for (int code = 0, dist = 1; dist <= WINDOW; ++dist) {
            while (code < 29 && DIST_BASE[code + 1] <= dist) ++code;
            dist_code[dist] = static_cast<uint8_t>(code);
        }
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crc[i] = c;
        }
        for (int i = 0; i < FIXED_LITLEN_CODES; ++i) fixed_litlen_lengths[i] = i < 144 ? 8 : (i < 256 ? 9 : (i < 280 ? 7 : 8));
        std::fill(fixed_dist_lengths, fixed_dist_lengths + DIST_CODES, 5);
        canonical_codes(fixed_litlen_lengths, FIXED_LITLEN_CODES, fixed_litlen_codes);
        canonical_codes(fixed_dist_lengths, DIST_CODES, fixed_dist_codes);
    }
};

const tables_t &tables() {
    static const tables_t t;
    return t;
}

/**
 * @brief the lengths of a Huffman code for the frequencies, none longer than max_bits; symbols that don't occur get 0
 * @note at least two symbols get a code, the way zlib does it: a single symbol would have an incomplete code, which
 *       not every decoder accepts
 */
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

struct bit_writer_t {
    std::vector<uint8_t> *out;
    uint64_t bits = 0;
    int count = 0;

    void put(const uint32_t value, const int n) {
        bits |= static_cast<uint64_t>(value) << count;
        count += n;
        while (count >= 8) {
            out->push_back(static_cast<uint8_t>(bits));
            bits >>= 8;
            count -= 8;
        }
    }

    void align() {
        if (count > 0) out->push_back(static_cast<uint8_t>(bits));
        bits = 0;
        count = 0;
    }
};

// a literal (dist 0, the byte in length) or a match
struct symbol_t {
    uint16_t length;
    uint16_t dist;
};

// a run length coded code length: 0..15 itself, 16 repeats the last one, 17 and 18 are runs of zeros
struct codelen_t {
    uint8_t symbol;
    uint8_t extra;
};

constexpr int codelen_extra_bits(const int symbol) { return symbol == 16 ? 2 : (symbol == 17 ? 3 : (symbol == 18 ? 7 : 0)); }

// the codes of a block and what it costs each way, in bits
struct block_plan_t {
    uint8_t litlen_lengths[LITLEN_CODES];
    uint8_t dist_lengths[DIST_CODES];
    uint8_t codelen_lengths[CODELEN_CODES];
    std::vector<codelen_t> runs; // the lengths of both codes, run length coded
    int hlit = 0;
    int hdist = 0;
    int hclen = 0;
    uint64_t dynamic_cost = 0;
    uint64_t fixed_cost = 0;
    uint64_t raw = 0; // the input bytes the block covers
};

/**
 * @brief what storing raw bytes costs: each stored block has its 3 header bits, then up to the next byte, then the
 *        length twice; only the first one doesn't start on a byte
 * @param padding the bits from the first header to the next byte
 */
uint64_t stored_cost(const uint64_t raw, const uint64_t padding) {
    const uint64_t blocks = std::max<uint64_t>(1, (raw + STORED_MAX - 1) / STORED_MAX);
    return 3 + padding + 32 + (blocks - 1) * (3 + 5 + 32) + 8 * raw;
}

class deflater_t {
public:
    deflater_t(const uint8_t *data, const size_t size, std::vector<uint8_t> *out)
        : data_(data), size_(size), bits_{out}, head_(size_t{1} << HASH_BITS, -1), prev_(WINDOW, -1) {}

    void run() {
        const tables_t &t = tables();
        (void)t; // built before the loop rather than in the middle of the first block
        size_t pos = 0;
        size_t block_start = 0;
        int length = 0;
        int dist = 0;
        bool have_match = false; // the match at pos was found by the lazy look one byte further
        while (pos < size_) {
            if (!have_match) {
                length = find_match(pos, &dist);
                // costs about as much as three literals, and they keep the codes of the near distances short
                if (length == MIN_MATCH && dist > TOO_FAR) length = 0;
            }
            have_match = false;
            insert(pos);
            if (length >= MIN_MATCH) {
                if (length < LAZY_LIMIT && pos + 1 < size_) {
                    int next_dist = 0;
                    const int next_length = find_match(pos + 1, &next_dist, length);
                    if (next_length > length) {
                        symbols_.push_back({data_[pos], 0});
                        ++pos;
                        length = next_length;
                        dist = next_dist;
                        have_match = true;
                        continue;
                    }
                }
                symbols_.push_back({static_cast<uint16_t>(length), static_cast<uint16_t>(dist)});
                for (size_t p = pos + 1; p < pos + static_cast<size_t>(length); ++p) insert(p);
                pos += static_cast<size_t>(length);
            } else {
                symbols_.push_back({data_[pos], 0});
                ++pos;
            }
            // blocks end between symbols, never while a lazy match is pending
            if (symbols_.size() >= BUFFER_SYMBOLS && !have_match) {
                flush(block_start, false);
                block_start = pos;
            }
        }
        flush(block_start, true);
        bits_.align();
    }

private:
    uint32_t hash(const size_t pos) const {
        const uint32_t v = data_[pos] | (static_cast<uint32_t>(data_[pos + 1]) << 8) | (static_cast<uint32_t>(data_[pos + 2]) << 16);
        return (v * 2654435761u) >> (32 - HASH_BITS);
    }

    void insert(const size_t pos) {
        if (pos + MIN_MATCH > size_) return;
        const uint32_t h = hash(pos);
        prev_[pos & (WINDOW - 1)] = head_[h];
        head_[h] = static_cast<int64_t>(pos);
    }

    // how many bytes from the start are the same, at most max_length; 8 at a time, x86 is little endian so the lowest
    // set bit of the difference is in the first byte that differs
    static int common_length(const uint8_t *a, const uint8_t *b, const int max_length) {
        int length = 0;
        for (; length + 8 <= max_length; length += 8) {
            uint64_t x;
            uint64_t y;
            std::memcpy(&x, a + length, 8);
            std::memcpy(&y, b + length, 8);
            if (x != y) return length + (__builtin_ctzll(x ^ y) >> 3);
        }
        while (length < max_length && a[length] == b[length]) ++length;
        return length;
    }

    /**
     * @brief the longest earlier copy of the bytes at pos, of equally long ones the closest; 0 if there is none of at
     *        least MIN_MATCH bytes that is longer than longer_than
     * @param longer_than only longer matches count: the lazy look one byte further only cares about those, and
     *        checking the byte that would make a candidate longer rules out most of them at once
     */
    int find_match(const size_t pos, int *dist, const int longer_than = MIN_MATCH - 1) const {
        if (pos + MIN_MATCH > size_) return 0;
        const int max_length = static_cast<int>(std::min<size_t>(MAX_MATCH, size_ - pos));
        if (longer_than >= max_length) return 0;
        const uint8_t *here = data_ + pos;
        int best = longer_than;
        int chain = MAX_CHAIN;
        // a chain only links positions of the last WINDOW bytes: an older entry of the ring would have been overwritten
        for (int64_t candidate = head_[hash(pos)]; candidate >= 0 && static_cast<int64_t>(pos) - candidate <= WINDOW && chain-- > 0;
             candidate = prev_[candidate & (WINDOW - 1)]) {
            const uint8_t *there = data_ + candidate;
            if (there[best] != here[best] || there[0] != here[0] || there[1] != here[1]) continue;
            const int length = common_length(there, here, max_length);
            if (length > best) {
                best = length;
                *dist = static_cast<int>(static_cast<int64_t>(pos) - candidate);
                if (length >= NICE_MATCH || length == max_length) break;
            }
        }
        return best > longer_than && best >= MIN_MATCH ? best : 0;
    }

    void write_stored(const size_t start, const size_t end, const bool final) {
        size_t pos = start;
        do {
            const size_t n = std::min(STORED_MAX, end - pos);
            bits_.put(final && pos + n == end ? 1 : 0, 1);
            bits_.put(0, 2);
            bits_.align();
            std::vector<uint8_t> &out = *bits_.out;
            out.push_back(static_cast<uint8_t>(n));
            out.push_back(static_cast<uint8_t>(n >> 8));
            out.push_back(static_cast<uint8_t>(~n));
            out.push_back(static_cast<uint8_t>(~n >> 8));
            out.insert(out.end(), data_ + pos, data_ + pos + n);
            pos += n;
        } while (pos < end);
    }

    // the codes for the symbols [first, last) and what they cost as a dynamic and as a fixed block
    void plan(const size_t first, const size_t last, block_plan_t *p) const {
        const tables_t &t = tables();
        uint32_t litlen_freq[LITLEN_CODES] = {};
        uint32_t dist_freq[DIST_CODES] = {};
        p->raw = 0;
        for (size_t i = first; i < last; ++i) {
            const symbol_t &s = symbols_[i];
            if (s.dist == 0) {
                ++litlen_freq[s.length];
                ++p->raw;
            } else {
                ++litlen_freq[257 + t.length_code[s.length]];
                ++dist_freq[t.dist_code[s.dist]];
                p->raw += s.length;
            }
        }
        litlen_freq[END_OF_BLOCK] = 1;

        huffman_lengths(litlen_freq, LITLEN_CODES, 15, p->litlen_lengths);
        huffman_lengths(dist_freq, DIST_CODES, 15, p->dist_lengths);
        p->hlit = LITLEN_CODES;
        while (p->hlit > 257 && p->litlen_lengths[p->hlit - 1] == 0) --p->hlit;
        p->hdist = DIST_CODES;
        while (p->hdist > 1 && p->dist_lengths[p->hdist - 1] == 0) --p->hdist;

        // both codes' lengths as one sequence, run length coded (a run may go on from one code into the other)
        uint8_t all[LITLEN_CODES + DIST_CODES];
        std::copy(p->litlen_lengths, p->litlen_lengths + p->hlit, all);
        std::copy(p->dist_lengths, p->dist_lengths + p->hdist, all + p->hlit);
        const int all_count = p->hlit + p->hdist;
        p->runs.clear();
        for (int i = 0; i < all_count;) {
            const uint8_t length = all[i];
            int run = 1;
            while (i + run < all_count && all[i + run] == length) ++run;
            i += run;
            if (length == 0) {
                for (; run >= 11; run -= std::min(run, 138)) p->runs.push_back({18, static_cast<uint8_t>(std::min(run, 138) - 11)});
                if (run >= 3) {
                    p->runs.push_back({17, static_cast<uint8_t>(run - 3)});
                    run = 0;
                }
            } else {
                p->runs.push_back({length, 0});
                for (--run; run >= 3; run -= std::min(run, 6)) p->runs.push_back({16, static_cast<uint8_t>(std::min(run, 6) - 3)});
            }
            for (; run > 0; --run) p->runs.push_back({length, 0});
        }
        uint32_t codelen_freq[CODELEN_CODES] = {};
        for (const codelen_t &r : p->runs) ++codelen_freq[r.symbol];
        huffman_lengths(codelen_freq, CODELEN_CODES, 7, p->codelen_lengths);
        p->hclen = CODELEN_CODES;
        while (p->hclen > 4 && p->codelen_lengths[CODELEN_ORDER[p->hclen - 1]] == 0) --p->hclen;

        // the costs from the frequencies: every symbol of a code has the same number of extra bits
        uint64_t dynamic = 3 + 5 + 5 + 4 + 3 * static_cast<uint64_t>(p->hclen);
        for (const codelen_t &r : p->runs) dynamic += p->codelen_lengths[r.symbol] + codelen_extra_bits(r.symbol);
        uint64_t fixed = 3;
        for (int i = 0; i < LITLEN_CODES; ++i) {
            const uint64_t extra = i > END_OF_BLOCK ? LENGTH_EXTRA[i - 257] : 0;
            dynamic += litlen_freq[i] * (p->litlen_lengths[i] + extra);
            fixed += litlen_freq[i] * (t.fixed_litlen_lengths[i] + extra);
        }
        for (int i = 0; i < DIST_CODES; ++i) {
            dynamic += dist_freq[i] * (p->dist_lengths[i] + static_cast<uint64_t>(DIST_EXTRA[i]));
            fixed += dist_freq[i] * (t.fixed_dist_lengths[i] + static_cast<uint64_t>(DIST_EXTRA[i]));
        }
        p->dynamic_cost = dynamic;
        p->fixed_cost = fixed;
    }

    /**
     * @brief the cheapest way to cut the symbols [first, last) into blocks: as one, or each half cut the cheapest way,
     *        which lets the codes follow data that changes, such as the parts of an image
     * @param ends gets where the blocks end
     * @return the cost in bits
     */
    uint64_t cut(const size_t first, const size_t last, std::vector<size_t> *ends) const {
        block_plan_t p;
        plan(first, last, &p);
        // where a stored block would start within its byte isn't known yet, the middle is close enough
        const uint64_t whole = std::min({p.dynamic_cost, p.fixed_cost, stored_cost(p.raw, 4)});
        if (last - first >= 2 * MIN_BLOCK_SYMBOLS) {
            const size_t middle = first + (last - first) / 2;
            std::vector<size_t> halves;
            const uint64_t split = cut(first, middle, &halves) + cut(middle, last, &halves);
            if (split < whole) {
                ends->insert(ends->end(), halves.begin(), halves.end());
                return split;
            }
        }
        ends->push_back(last);
        return whole;
    }

    // writes the collected symbols, which cover the input from start on, in blocks cut the cheapest way
    void flush(size_t start, const bool final) {
        std::vector<size_t> ends;
        cut(0, symbols_.size(), &ends);
        size_t first = 0;
        for (size_t i = 0; i < ends.size(); ++i) {
            block_plan_t p;
            plan(first, ends[i], &p);
            write_block(p, first, ends[i], start, final && i + 1 == ends.size());
            start += p.raw;
            first = ends[i];
        }
        symbols_.clear();
    }

    // the symbols [first, last), which cover the input from start on, as whichever is smallest of a dynamic block, a
    // fixed block and stored blocks
    void write_block(const block_plan_t &p, const size_t first, const size_t last, const size_t start, const bool final) {
        const uint64_t padding = static_cast<uint64_t>((8 - (bits_.count + 3) % 8) % 8);
        if (stored_cost(p.raw, padding) <= std::min(p.dynamic_cost, p.fixed_cost)) {
            write_stored(start, start + p.raw, final);
            return;
        }
        const tables_t &t = tables();
        if (p.fixed_cost <= p.dynamic_cost) {
            bits_.put(final ? 1 : 0, 1);
            bits_.put(1, 2);
            write_symbols(first, last, t.fixed_litlen_codes, t.fixed_litlen_lengths, t.fixed_dist_codes, t.fixed_dist_lengths);
            return;
        }

        uint16_t litlen_codes[LITLEN_CODES];
        uint16_t dist_codes[DIST_CODES];
        uint16_t codelen_codes[CODELEN_CODES];
        canonical_codes(p.litlen_lengths, LITLEN_CODES, litlen_codes);
        canonical_codes(p.dist_lengths, DIST_CODES, dist_codes);
        canonical_codes(p.codelen_lengths, CODELEN_CODES, codelen_codes);

        bits_.put(final ? 1 : 0, 1);
        bits_.put(2, 2);
        bits_.put(static_cast<uint32_t>(p.hlit - 257), 5);
        bits_.put(static_cast<uint32_t>(p.hdist - 1), 5);
        bits_.put(static_cast<uint32_t>(p.hclen - 4), 4);
        for (int i = 0; i < p.hclen; ++i) bits_.put(p.codelen_lengths[CODELEN_ORDER[i]], 3);
        for (const codelen_t &r : p.runs) {
            bits_.put(codelen_codes[r.symbol], p.codelen_lengths[r.symbol]);
            if (codelen_extra_bits(r.symbol) != 0) bits_.put(r.extra, codelen_extra_bits(r.symbol));
        }
        write_symbols(first, last, litlen_codes, p.litlen_lengths, dist_codes, p.dist_lengths);
    }

    // the symbols [first, last) and the end of the block with these codes, after the block's header
    void write_symbols(const size_t first, const size_t last, const uint16_t *litlen_codes, const uint8_t *litlen_lengths,
                       const uint16_t *dist_codes, const uint8_t *dist_lengths) {
        const tables_t &t = tables();
        for (size_t i = first; i < last; ++i) {
            const symbol_t &s = symbols_[i];
            if (s.dist == 0) {
                bits_.put(litlen_codes[s.length], litlen_lengths[s.length]);
                continue;
            }
            const int lc = t.length_code[s.length];
            bits_.put(litlen_codes[257 + lc], litlen_lengths[257 + lc]);
            bits_.put(static_cast<uint32_t>(s.length - LENGTH_BASE[lc]), LENGTH_EXTRA[lc]);
            const int dc = t.dist_code[s.dist];
            bits_.put(dist_codes[dc], dist_lengths[dc]);
            bits_.put(static_cast<uint32_t>(s.dist - DIST_BASE[dc]), DIST_EXTRA[dc]);
        }
        bits_.put(litlen_codes[END_OF_BLOCK], litlen_lengths[END_OF_BLOCK]);
    }

    const uint8_t *data_;
    size_t size_;
    bit_writer_t bits_;
    std::vector<int64_t> head_; // the last position with each hash, -1 for none
    std::vector<int64_t> prev_; // the position before it with the same hash, a ring of the last WINDOW positions
    std::vector<symbol_t> symbols_;
};

} // namespace

std::vector<uint8_t> zlib_compress(const uint8_t *data, const size_t size) {
    std::vector<uint8_t> out;
    out.reserve(size / 4 + 64);
    // deflate with a 32 KiB window, default level; 0x789c is a multiple of 31 as the header has to be
    out.push_back(0x78);
    out.push_back(0x9C);
    deflater_t(data, size, &out).run();
    const uint32_t adler = adler32(data, size);
    for (int shift = 24; shift >= 0; shift -= 8) out.push_back(static_cast<uint8_t>(adler >> shift));
    return out;
}

uint32_t crc32(const uint8_t *data, const size_t size, uint32_t crc) {
    const tables_t &t = tables();
    crc = ~crc;
    for (size_t i = 0; i < size; ++i) crc = t.crc[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

} // namespace openrast
