/**
 * @file
 * @brief deflate decompression (rfc 1951) for png, with table driven huffman decoding
 */

#include "inflate.hpp"
#include <cstring>

namespace openrast {

namespace {

constexpr int MAX_CODE_BITS = 15;

// codes up to this long are decoded with one table lookup, longer ones walk the canonical code ranges
constexpr int FAST_BITS = 10;
constexpr uint32_t FAST_SIZE = 1u << FAST_BITS;

constexpr int MAX_LITERAL_CODES = 288;
constexpr int MAX_DISTANCE_CODES = 32;

constexpr uint16_t LENGTH_BASE[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                                      35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr uint8_t LENGTH_EXTRA[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr uint16_t DISTANCE_BASE[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385,
                                        513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr uint8_t DISTANCE_EXTRA[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

// the order the code length code lengths are stored in a dynamic block header
constexpr uint8_t CODE_LENGTH_ORDER[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

/**
 * @brief reads the stream least significant bit first, never past its end
 */
struct bit_reader_t {
    const uint8_t *p;
    const uint8_t *end;
    uint64_t bits = 0; // bits above count are always 0
    int count = 0;

    __attribute__((always_inline)) void refill() {
        while (count <= 56 && p < end) {
            bits |= static_cast<uint64_t>(*p++) << count;
            count += 8;
        }
    }

    /**
     * @brief n up to 32, false when the stream ends first
     */
    __attribute__((always_inline)) bool read(const int n, uint32_t *out) {
        if (count < n) {
            refill();
            if (count < n) return false;
        }
        *out = static_cast<uint32_t>(bits & ((uint64_t{1} << n) - 1));
        bits >>= n;
        count -= n;
        return true;
    }
};

uint32_t reverse_bits(uint32_t v, const int n) {
    uint32_t r = 0;
    for (int i = 0; i < n; ++i) {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    return r;
}

/**
 * @brief canonical huffman code. deflate sends a code starting with its most significant bit, so the next
 *        FAST_BITS of the stream read as a number are the code bit reversed
 */
struct huffman_t {
    uint16_t fast[FAST_SIZE];               // (symbol << 4) | length, 0 = the code is longer than FAST_BITS
    uint32_t max_code[MAX_CODE_BITS + 2];   // left aligned to 16 bits: codes with length l are below max_code[l]
    uint16_t first_code[MAX_CODE_BITS + 1];
    uint16_t first_slot[MAX_CODE_BITS + 1]; // index into symbols of the first code with that length
    uint16_t symbols[MAX_LITERAL_CODES];    // sorted by code
    uint16_t symbol_count;
};

/**
 * @return false when the lengths ask for more codes than there are, incomplete codes are allowed
 */
bool build_huffman(huffman_t *h, const uint8_t *lengths, const int count) {
    int counts[MAX_CODE_BITS + 1] = {};
    for (int i = 0; i < count; ++i) counts[lengths[i]]++;
    counts[0] = 0;

    std::memset(h->fast, 0, sizeof(h->fast));

    int code = 0;
    int slot = 0;
    for (int len = 1; len <= MAX_CODE_BITS; ++len) {
        h->first_code[len] = static_cast<uint16_t>(code);
        h->first_slot[len] = static_cast<uint16_t>(slot);
        code += counts[len];
        if (code > (1 << len)) return false; // over subscribed
        h->max_code[len] = static_cast<uint32_t>(code) << (16 - len);
        code <<= 1;
        slot += counts[len];
    }
    h->max_code[MAX_CODE_BITS + 1] = 0x10000;
    h->symbol_count = static_cast<uint16_t>(slot);

    uint16_t next_slot[MAX_CODE_BITS + 1];
    std::memcpy(next_slot, h->first_slot, sizeof(next_slot));

    for (int symbol = 0; symbol < count; ++symbol) {
        const int len = lengths[symbol];
        if (len == 0) continue;

        const int s = next_slot[len]++;
        h->symbols[s] = static_cast<uint16_t>(symbol);
        if (len > FAST_BITS) continue;

        const uint32_t reversed = reverse_bits(h->first_code[len] + static_cast<uint32_t>(s - h->first_slot[len]), len);
        for (uint32_t j = reversed; j < FAST_SIZE; j += 1u << len) {
            h->fast[j] = static_cast<uint16_t>((symbol << 4) | len);
        }
    }
    return true;
}

__attribute__((always_inline)) inline bool decode_symbol(bit_reader_t &br, const huffman_t &h, int *symbol) {
    if (br.count < MAX_CODE_BITS) br.refill();

    int len;
    const uint16_t entry = h.fast[br.bits & (FAST_SIZE - 1)];
    if (entry) {
        len = entry & 15;
        *symbol = entry >> 4;
    } else {
        // the next 16 bits in the order the code was written, compare against the left aligned code ranges
        const uint32_t k = reverse_bits(static_cast<uint32_t>(br.bits & 0xFFFF), 16);
        len = FAST_BITS + 1;
        while (len <= MAX_CODE_BITS && k >= h.max_code[len]) ++len;
        if (len > MAX_CODE_BITS) return false; // not a code of this table

        const uint32_t slot = h.first_slot[len] + ((k >> (16 - len)) - h.first_code[len]);
        if (slot >= h.symbol_count) return false;
        *symbol = h.symbols[slot];
    }

    if (len > br.count) return false; // the stream ended inside the code
    br.bits >>= len;
    br.count -= len;
    return true;
}

bool fail(std::string *error, const char *reason) {
    if (error) *error = reason;
    return false;
}

void build_fixed(huffman_t *literals, huffman_t *distances) {
    uint8_t lengths[MAX_LITERAL_CODES];
    for (int i = 0; i < 144; ++i) lengths[i] = 8;
    for (int i = 144; i < 256; ++i) lengths[i] = 9;
    for (int i = 256; i < 280; ++i) lengths[i] = 7;
    for (int i = 280; i < 288; ++i) lengths[i] = 8;
    build_huffman(literals, lengths, MAX_LITERAL_CODES);

    for (int i = 0; i < MAX_DISTANCE_CODES; ++i) lengths[i] = 5;
    build_huffman(distances, lengths, MAX_DISTANCE_CODES);
}

bool read_dynamic_tables(bit_reader_t &br, huffman_t *literals, huffman_t *distances, std::string *error) {
    uint32_t hlit, hdist, hclen;
    if (!br.read(5, &hlit) || !br.read(5, &hdist) || !br.read(4, &hclen)) return fail(error, "truncated deflate data");

    const int literal_count = static_cast<int>(hlit) + 257;
    const int distance_count = static_cast<int>(hdist) + 1;
    if (literal_count > 286 || distance_count > 30) return fail(error, "too many deflate codes");

    uint8_t code_length_lengths[19] = {};
    for (uint32_t i = 0; i < hclen + 4; ++i) {
        uint32_t len;
        if (!br.read(3, &len)) return fail(error, "truncated deflate data");
        code_length_lengths[CODE_LENGTH_ORDER[i]] = static_cast<uint8_t>(len);
    }

    huffman_t code_lengths;
    if (!build_huffman(&code_lengths, code_length_lengths, 19)) return fail(error, "bad deflate code lengths");

    uint8_t lengths[286 + 30] = {};
    const int total = literal_count + distance_count;
    int i = 0;
    while (i < total) {
        int symbol;
        if (!decode_symbol(br, code_lengths, &symbol)) return fail(error, "bad deflate code lengths");

        if (symbol < 16) {
            lengths[i++] = static_cast<uint8_t>(symbol);
            continue;
        }

        uint32_t repeat = 0;
        uint8_t value = 0;
        bool ok;
        if (symbol == 16) {
            if (i == 0) return fail(error, "bad deflate code lengths");
            value = lengths[i - 1];
            ok = br.read(2, &repeat);
            repeat += 3;
        } else if (symbol == 17) {
            ok = br.read(3, &repeat);
            repeat += 3;
        } else {
            ok = br.read(7, &repeat);
            repeat += 11;
        }
        if (!ok) return fail(error, "truncated deflate data");
        if (static_cast<int>(repeat) > total - i) return fail(error, "bad deflate code lengths");
        std::memset(lengths + i, value, repeat);
        i += static_cast<int>(repeat);
    }

    if (lengths[256] == 0) return fail(error, "deflate block without end code");
    if (!build_huffman(literals, lengths, literal_count) || !build_huffman(distances, lengths + literal_count, distance_count)) {
        return fail(error, "bad deflate code lengths");
    }
    return true;
}

bool inflate_codes(bit_reader_t &br, const huffman_t &literals, const huffman_t &distances,
                   uint8_t *out, const size_t out_size, size_t *pos, std::string *error) {
    size_t at = *pos;

    for (;;) {
        int symbol;
        if (!decode_symbol(br, literals, &symbol)) return fail(error, "bad deflate data");

        if (symbol < 256) {
            if (at >= out_size) return fail(error, "deflate data is bigger than expected");
            out[at++] = static_cast<uint8_t>(symbol);
            continue;
        }
        if (symbol == 256) break;

        symbol -= 257;
        if (symbol >= 29) return fail(error, "bad deflate length code");
        uint32_t extra;
        if (!br.read(LENGTH_EXTRA[symbol], &extra)) return fail(error, "truncated deflate data");
        const size_t length = LENGTH_BASE[symbol] + extra;

        int distance_symbol;
        if (!decode_symbol(br, distances, &distance_symbol) || distance_symbol >= 30) return fail(error, "bad deflate distance code");
        if (!br.read(DISTANCE_EXTRA[distance_symbol], &extra)) return fail(error, "truncated deflate data");
        const size_t distance = DISTANCE_BASE[distance_symbol] + extra;

        if (distance > at) return fail(error, "deflate distance points before the start");
        if (length > out_size - at) return fail(error, "deflate data is bigger than expected");

        uint8_t *dst = out + at;
        const uint8_t *src = dst - distance;
        if (distance >= length) {
            std::memcpy(dst, src, length);
        } else {
            // overlapping copy repeats the last distance bytes, it has to go byte by byte
            for (size_t i = 0; i < length; ++i) dst[i] = src[i];
        }
        at += length;
    }

    *pos = at;
    return true;
}

} // namespace

uint32_t adler32(const uint8_t *data, size_t size) {
    // 5552 is the most bytes that can be summed before b can overflow 32 bits
    uint32_t a = 1;
    uint32_t b = 0;
    while (size > 0) {
        const size_t n = size < 5552 ? size : 5552;
        for (size_t i = 0; i < n; ++i) {
            a += data[i];
            b += a;
        }
        a %= 65521;
        b %= 65521;
        data += n;
        size -= n;
    }
    return (b << 16) | a;
}

bool inflate_raw(const uint8_t *data, const size_t size, uint8_t *out, const size_t out_size, size_t *written,
                 size_t *consumed, std::string *error) {
    bit_reader_t br{data, data + size};
    size_t pos = 0;
    bool last = false;

    // big enough that they don't belong on the stack of whoever calls this
    struct tables_t {
        huffman_t literals;
        huffman_t distances;
    };
    static thread_local tables_t tables;

    while (!last) {
        uint32_t header;
        if (!br.read(3, &header)) return fail(error, "truncated deflate data");
        last = header & 1;
        const uint32_t type = header >> 1;

        if (type == 0) {
            // stored: skip to the next byte, give the whole bytes still in the bit buffer back
            const int drop = br.count & 7;
            br.bits >>= drop;
            br.count -= drop;
            br.p -= br.count / 8;
            br.bits = 0;
            br.count = 0;

            if (br.end - br.p < 4) return fail(error, "truncated deflate data");
            const uint32_t len = br.p[0] | (br.p[1] << 8);
            const uint32_t nlen = br.p[2] | (br.p[3] << 8);
            br.p += 4;
            if (len != (~nlen & 0xFFFF)) return fail(error, "bad stored deflate block");
            if (static_cast<size_t>(br.end - br.p) < len) return fail(error, "truncated deflate data");
            if (len > out_size - pos) return fail(error, "deflate data is bigger than expected");

            std::memcpy(out + pos, br.p, len);
            br.p += len;
            pos += len;
        } else if (type == 1) {
            build_fixed(&tables.literals, &tables.distances);
            if (!inflate_codes(br, tables.literals, tables.distances, out, out_size, &pos, error)) return false;
        } else if (type == 2) {
            if (!read_dynamic_tables(br, &tables.literals, &tables.distances, error)) return false;
            if (!inflate_codes(br, tables.literals, tables.distances, out, out_size, &pos, error)) return false;
        } else {
            return fail(error, "bad deflate block type");
        }
    }

    *written = pos;
    // whole bytes still in the bit buffer weren't used
    if (consumed) *consumed = static_cast<size_t>(br.p - data) - static_cast<size_t>(br.count / 8);
    return true;
}

bool zlib_decompress(const uint8_t *data, const size_t size, uint8_t *out, const size_t out_size, size_t *written, std::string *error) {
    if (size < 2) return fail(error, "truncated zlib data");

    const uint32_t cmf = data[0];
    const uint32_t flg = data[1];
    if ((cmf & 15) != 8 || (cmf >> 4) > 7 || ((cmf << 8) | flg) % 31 != 0) return fail(error, "not a zlib stream");
    if (flg & 0x20) return fail(error, "zlib preset dictionaries are not supported");

    size_t consumed = 0;
    if (!inflate_raw(data + 2, size - 2, out, out_size, written, &consumed, error)) return false;

    const size_t trailer = 2 + consumed;
    if (size - trailer >= 4) {
        const uint32_t expected = (static_cast<uint32_t>(data[trailer]) << 24) | (static_cast<uint32_t>(data[trailer + 1]) << 16) |
                                  (static_cast<uint32_t>(data[trailer + 2]) << 8) | data[trailer + 3];
        if (adler32(out, *written) != expected) return fail(error, "zlib checksum mismatch, the data is corrupt");
    }
    return true;
}

} // namespace openrast
