/**
 * @file
 * @brief obj parser tests: numbers come out exactly as strtof() reads them, lines of any length and line break are
 *        read across the blocks the parser reads, faces of any size share one block of corners, and numbers read the
 *        same in a locale with a decimal comma
 */

#include "test_common.hpp"
#include "../src/render/material.hpp"
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

/**
 * @brief parses bytes as if they came from a file, also ones with a '\0' in them
 */
bool parse_bytes(const std::string &bytes, obj_model *model) {
    FILE *file = fmemopen(const_cast<char *>(bytes.data()), bytes.size(), "r");
    const bool ok = obj_parse_file(file, model);
    fclose(file);
    return ok;
}

uint32_t bits_of(const float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

struct random_t {
    uint64_t state;
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    int below(const int n) { return static_cast<int>(next() % static_cast<uint64_t>(n)); }
};

/**
 * @brief what the parser has to make of a number: the float strtof() gives when it reads all of it and that is finite
 */
bool expected_float(const std::string &text, float *out) {
    char *end = nullptr;
    const float value = std::strtof(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || !std::isfinite(value)) return false;
    *out = value;
    return true;
}

std::string random_number(random_t &random) {
    std::string text;
    const int sign = random.below(8);
    if (sign == 0) text += '-';
    if (sign == 1) text += '+';
    for (int i = random.below(21); i > 0; --i) text += static_cast<char>('0' + random.below(10));
    if (random.below(4) != 0) {
        text += '.';
        for (int i = random.below(26); i > 0; --i) text += static_cast<char>('0' + random.below(10));
    }
    if (random.below(4) == 0) {
        text += random.below(2) ? 'e' : 'E';
        const int exponent_sign = random.below(3);
        if (exponent_sign == 1) text += '-';
        if (exponent_sign == 2) text += '+';
        for (int i = random.below(4); i > 0; --i) text += static_cast<char>('0' + random.below(10));
    }
    return text;
}

/**
 * @brief every number the parser reads gives strtof()'s float to the bit, every one strtof() can't read completely
 *        or that is inf or nan gets rejected
 */
void test_numbers() {
    std::vector<std::string> numbers = {
        "0", "-0", "+0", "0.", "-0.", ".0", "-.0", "1", "-1", "1.5", "-12.375", "0.1", "0.2", "0.3", "0.707107",
        "-0.577350", "124.955000", "1234567.890123", "16777216", "16777217", "16777218", "16777219", "33554433",
        "9007199254740992", "9007199254740993", "123456789012345678901234567890", "1.000000059604644775390625",
        "1.0000000596046448", "1.000000059604645", "0.000000000000000000001", "0.0000000000000000000001",
        "0.00000000000000000000001", "000000000000000000000001.5", "1e5", "1E5", "1e+5", "1e-5", "1e05", "1e005",
        "1e0005", "1.e5", ".5e1", "1e22", "1e23", "1e-22", "1e-23", "9e37", "1e38", "3.4028235e38", "3.4028236e38",
        "1e-45", "1.17549435e-38", "1.192093e-07", "0e999", "1e-999", "1e999", "0x1p3", "0x10", "5.", "-5.",
        ".", "-", "+", "1e", "1e+", "1e-", "inf", "-inf", "nan", "infinity", "1.5f", "1,5", "--1", "+-1",
    };
    random_t random{0x2545F4914F6CDD1Dull};
    for (int i = 0; i < 20000; ++i) numbers.push_back(random_number(random));

    // decimals right next to the points halfway between two floats, where rounding first to a double goes wrong
    char text[64];
    for (int i = 0; i < 20000; ++i) {
        const uint64_t k = (random.next() & 0xFFFFFF) | 0x1000001; // 25 bits and odd: halfway between two floats
        const double halfway = std::ldexp(static_cast<double>(k), random.below(120) - 96);
        if (halfway < 1e-22 || halfway > 9e37) continue;
        snprintf(text, sizeof(text), "%.*g", 14 + random.below(5), halfway);
        numbers.push_back(text);
    }
    // what exporters write
    for (int i = 0; i < 5000; ++i) {
        const float value = static_cast<float>(random.below(2000001) - 1000000) / static_cast<float>(1 << random.below(16));
        snprintf(text, sizeof(text), "%.6f", static_cast<double>(value));
        numbers.push_back(text);
        snprintf(text, sizeof(text), "%g", static_cast<double>(value));
        numbers.push_back(text);
    }

    // all that should be read go into one file, three to a vertex
    std::vector<std::string> accepted;
    std::vector<float> expected;
    std::vector<std::string> rejected;
    for (const std::string &number : numbers) {
        float value;
        if (expected_float(number, &value)) {
            accepted.push_back(number);
            expected.push_back(value);
        } else {
            rejected.push_back(number);
        }
    }
    while (accepted.size() % 3 != 0) {
        accepted.push_back("1");
        expected.push_back(1.0f);
    }
    std::string file;
    for (size_t i = 0; i < accepted.size(); i += 3) file += "v " + accepted[i] + " " + accepted[i + 1] + " " + accepted[i + 2] + "\n";

    obj_model model{};
    const bool parsed = load_obj_text(file.c_str(), &model);
    CHECK(parsed && model.vertex_count * 3 == accepted.size(), "numbers: %zu numbers did not parse: %s", accepted.size(), model.error);
    if (parsed && model.vertex_count * 3 == accepted.size()) {
        size_t wrong = 0;
        size_t first_wrong = 0;
        for (size_t i = 0; i < accepted.size(); ++i) {
            const vec4f_t &pos = model.vertices[i / 3].pos;
            const float got = i % 3 == 0 ? pos.x : (i % 3 == 1 ? pos.y : pos.z);
            if (bits_of(got) != bits_of(expected[i]) && wrong++ == 0) first_wrong = i;
        }
        CHECK(wrong == 0, "numbers: %zu of %zu differ from strtof(), the first \"%s\" gave %a instead of %a", wrong,
              accepted.size(), accepted[first_wrong].c_str(), static_cast<double>(model.vertices[first_wrong / 3].pos.x),
              static_cast<double>(expected[first_wrong]));
    }
    obj_free(&model);

    size_t taken = 0;
    for (const std::string &number : rejected) {
        obj_model one{};
        if (load_obj_text(("v " + number + " 0 0\n").c_str(), &one) && taken++ == 0) printf("        \"%s\" was read\n", number.c_str());
        obj_free(&one);
    }
    CHECK(taken == 0, "numbers: %zu of %zu numbers strtof() can't read or that aren't finite were taken", taken, rejected.size());

    // numbers that touch are two, as written with a fixed width: "1.000000-12.000000" is 1 and -12
    obj_model glued{};
    CHECK(load_obj_text("v 1.000000-12.000000 3.5\n", &glued) && glued.vertex_count == 1 && glued.vertices[0].pos.x == 1.0f &&
          glued.vertices[0].pos.y == -12.0f && glued.vertices[0].pos.z == 3.5f, "numbers: numbers without a blank between them broke");
    obj_free(&glued);

    // face indexes as strtol() reads them: leading zeros and a plus, but no point, exponent or more than fits a long
    const std::string triangle = "v 0 0 0\nv 1 0 0\nv 0 1 0\n";
    for (const char *face : {"f 001 +2 3\n", "f -3 -02 -000001\n", "f 1/1 2/1 3/1\n", "f 000000000000000000000000001 2 3\n"}) {
        obj_model one{};
        const std::string with_vt = triangle + "vt 0 0\n" + face;
        CHECK(load_obj_text(with_vt.c_str(), &one) && one.face_count == 1, "numbers: \"%.40s\" was rejected: %s", face, one.error);
        obj_free(&one);
    }
    for (const char *face : {"f 1.0 2 3\n", "f 1e0 2 3\n", "f 0x1 2 3\n", "f 1 2 3x\n", "f 1 2 18446744073709551617\n"}) {
        obj_model one{};
        CHECK(!load_obj_text((triangle + face).c_str(), &one), "numbers: \"%.40s\" was accepted", face);
        obj_free(&one);
    }
}

/**
 * @brief line breaks, the longest line, lines across the blocks the parser reads, and a '\0' in a line
 */
void test_lines() {
    // \r\n, blank lines, a comment, and no line break at the end
    obj_model model{};
    CHECK(parse_bytes("v 0 0 0\r\nv 1 0 0\r\nv 0 1 0\r\n\r\n# comment\r\nf 1 2 3", &model) && model.vertex_count == 3 && model.face_count == 1,
          "lines: \\r\\n and a last line without a line break broke: %s", model.error);
    obj_free(&model);

    // an empty file and one of only line breaks
    FILE *empty = fopen("/dev/null", "r");
    CHECK(obj_parse_file(empty, &model) && model.vertex_count == 0, "lines: an empty file failed: %s", model.error);
    if (empty) fclose(empty);
    obj_free(&model);
    CHECK(parse_bytes("\n\n\r\n\n", &model) && model.vertex_count == 0, "lines: a file of line breaks failed: %s", model.error);
    obj_free(&model);

    // 4094 chars besides the line break are fine, also on the last line without one, 4095 are too many
    std::string longest = "v 1 2 3";
    longest.resize(4094, ' ');
    for (const std::string &text : {longest + "\n", longest, "v 0 0 0\n" + longest + "\nv 4 5 6\n"}) {
        CHECK(parse_bytes(text, &model) && model.vertex_count >= 1 && model.vertices[model.vertex_count >= 2 ? 1 : 0].pos.x == 1.0f,
              "lines: a line of 4094 chars failed: %s", model.error);
        obj_free(&model);
    }
    const std::string too_long = longest + " ";
    for (const std::string &text : {too_long + "\n", too_long, "v 0 0 0\n# two\n" + too_long + "\nv 4 5 6\n"}) {
        const bool parsed = parse_bytes(text, &model);
        const size_t line = text.size() > too_long.size() + 1 ? 3 : 1;
        char expected[64];
        snprintf(expected, sizeof(expected), "obj line %zu is longer than 4094 chars", line);
        CHECK(!parsed && std::strcmp(model.error, expected) == 0, "lines: a line of 4095 chars gave \"%s\" instead of \"%s\"",
              model.error, expected);
        obj_free(&model);
    }

    // vertices of all lengths over several blocks of 64 KiB, so the block ends fall anywhere in a line, also in a
    // number, and one long line across a block end
    random_t random{12345};
    std::string text;
    std::vector<float> expected;
    char number[64];
    while (text.size() < 300000) {
        if (text.size() > 2 * 65536 - 2000 && text.size() < 2 * 65536) text += std::string(3000, ' ') + "# long\n";
        text += random.below(2) ? "v" : "v\t";
        for (int k = 0; k < 3; ++k) {
            const int decimals = 1 + random.below(9);
            snprintf(number, sizeof(number), "%.*f", decimals, (random.below(2000001) - 1000000) / std::pow(10.0, random.below(7)));
            text += std::string(1 + random.below(3), ' ') + number;
            expected.push_back(std::strtof(number, nullptr));
        }
        text += std::string(static_cast<size_t>(random.below(40)), ' ') + (random.below(4) == 0 ? "\r\n" : "\n");
    }
    const bool parsed = parse_bytes(text, &model);
    CHECK(parsed && model.vertex_count * 3 == expected.size(), "lines: %zu vertices across blocks did not parse: %s", expected.size() / 3, model.error);
    if (parsed && model.vertex_count * 3 == expected.size()) {
        size_t wrong = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            const vec4f_t &pos = model.vertices[i / 3].pos;
            if (bits_of(i % 3 == 0 ? pos.x : (i % 3 == 1 ? pos.y : pos.z)) != bits_of(expected[i])) ++wrong;
        }
        CHECK(wrong == 0, "lines: %zu of %zu numbers across blocks are wrong", wrong, expected.size());
    }
    obj_free(&model);

    // a '\0' ends the line, the rest of it is skipped and the line numbers stay right
    const char with_zero[] = "v 0 0 0\nv 1 0 0\0 junk\nv 0 1 0\nf 1 2 3\nf 1 2 4\n";
    CHECK(!parse_bytes(std::string(with_zero, sizeof(with_zero) - 1), &model) && model.vertex_count == 3 && model.face_count == 1 &&
          std::strcmp(model.error, "malformed obj line 5: f 1 2 4") == 0, "lines: a '\\0' in a line gave \"%s\"", model.error);
    obj_free(&model);
}

/**
 * @brief faces of 3 to 100 corners in every corner format, their corners one after another in obj_model.corners
 */
void test_faces() {
    std::string text = "vt 0 0\nvt 1 0\nvn 0 0 1\n";
    for (int i = 0; i < 100; ++i) text += "v " + std::to_string(i) + " 0 0\n";
    const int sizes[] = {3, 4, 5, 16, 17, 33, 100};
    for (const int size : sizes) {
        text += "f";
        for (int k = 0; k < size; ++k) {
            const char *formats[] = {"", "/1", "//1", "/2/1"};
            text += " " + std::to_string(k + 1) + formats[k % 4];
        }
        text += "\n";
    }

    obj_model model{};
    const bool parsed = load_obj_text(text.c_str(), &model);
    CHECK(parsed && model.face_count == 7, "faces: did not parse: %s", model.error);
    if (parsed && model.face_count == 7) {
        size_t offset = 0;
        int wrong = 0;
        for (size_t f = 0; f < model.face_count; ++f) {
            const obj_face &face = model.faces[f];
            if (face.count != static_cast<size_t>(sizes[f]) || face.indexes != model.corners + offset) ++wrong;
            for (size_t k = 0; k < face.count && face.count == static_cast<size_t>(sizes[f]); ++k) {
                const obj_list_idx &corner = face.indexes[k];
                const uint32_t vt = k % 4 == 1 ? 0 : (k % 4 == 3 ? 1 : OBJ_IDX_NONE);
                const uint32_t vn = k % 4 >= 2 ? 0 : OBJ_IDX_NONE;
                if (corner.v != k || corner.vt != vt || corner.vn != vn) ++wrong;
            }
            offset += face.count;
        }
        CHECK(wrong == 0 && model.corner_count == offset, "faces: %d faces or corners are wrong, %zu corners of %zu", wrong,
              model.corner_count, offset);
    }
    obj_free(&model);

    // a malformed face after a good one: the good one stays as it was, the corners read of the bad one are gone
    const std::string bad = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\nf 1 2 3 1 2 3 1 2 3 1 2 3 1 2 3 1 2 3 1 2 4\n";
    CHECK(!load_obj_text(bad.c_str(), &model) && model.face_count == 1 && model.corner_count == 3 &&
          model.faces[0].indexes == model.corners && model.corners[2].v == 2, "faces: a bad face after a good one left %zu faces, %zu corners",
          model.face_count, model.corner_count);
    obj_free(&model);
    for (const char *face : {"f 1 2\n", "f \n", "f 1 2 3 /1\n", "f 1//\n"}) {
        CHECK(!load_obj_text(("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\n" + std::string(face)).c_str(), &model) && model.corner_count == 0,
              "faces: \"%.20s\" was accepted", face);
        obj_free(&model);
    }
}

/**
 * @brief obj and mtl numbers read the same with a locale that has a decimal comma, as gtk and qt switch to on a german
 *        system, and the program keeps that locale
 */
void test_locale() {
    const char *names[] = {"de_DE.UTF-8", "de_DE.utf8", "de_DE", "fr_FR.UTF-8", "fr_FR.utf8", "fr_FR", "es_ES.UTF-8",
                           "it_IT.UTF-8", "ru_RU.UTF-8", "pt_BR.UTF-8", "nl_NL.UTF-8"};
    const char *found = nullptr;
    for (const char *name : names) {
        if (setlocale(LC_NUMERIC, name) && localeconv()->decimal_point[0] == ',') {
            found = name;
            break;
        }
    }
    if (!found) {
        setlocale(LC_NUMERIC, "C");
        printf("  skipped the locale test, no locale with a decimal comma is installed (locale-gen de_DE.UTF-8)\n");
        return;
    }

    // numbers the parser reads itself and ones it leaves to strtof()
    obj_model model{};
    const char *text = "v 1.5 -0.25 3\nv 0.1234567890123456789 1e-3 2.5E+2\nv 3.4028234e38 -1.17549435e-38 0x1p-3\n";
    const float expected[] = {1.5f, -0.25f, 3.0f, 0.1234567890123456789f, 1e-3f, 2.5E+2f, 3.4028234e38f, -1.17549435e-38f, 0x1p-3f};
    const bool parsed = load_obj_text(text, &model);
    CHECK(parsed && model.vertex_count == 3, "locale: the obj did not parse with %s: %s", found, model.error);
    if (parsed && model.vertex_count == 3) {
        int wrong = 0;
        for (int i = 0; i < 9; ++i) {
            const vec4f_t &pos = model.vertices[i / 3].pos;
            if (bits_of(i % 3 == 0 ? pos.x : (i % 3 == 1 ? pos.y : pos.z)) != bits_of(expected[i])) ++wrong;
        }
        CHECK(wrong == 0, "locale: %d obj numbers differ with %s", wrong, found);
    }
    obj_free(&model);

    const std::vector<mtl_material_t> materials = mtl_parse("newmtl a\nKd 0.5 0.25 0.125\nmap_Kd -s 1.5 2.5 1 tex.png\n");
    CHECK(materials.size() == 1 && materials[0].diffuse.x == 0.5f && materials[0].diffuse.y == 0.25f && materials[0].diffuse.z == 0.125f &&
          materials[0].diffuse_map.uv_scale.x == 1.5f && materials[0].diffuse_map.uv_scale.y == 2.5f, "locale: the mtl numbers differ with %s", found);

    // only the parsers' own thread switched, and back: the program still writes a comma
    char written[16];
    snprintf(written, sizeof(written), "%.1f", 1.5);
    CHECK(std::strcmp(written, "1,5") == 0, "locale: the program's locale changed, 1.5 is written \"%s\"", written);
    setlocale(LC_NUMERIC, "C");
}

} // namespace

void run_obj_tests() {
    test_numbers();
    test_lines();
    test_faces();
    test_locale();
}
