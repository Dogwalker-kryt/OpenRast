/**
 * @file
 * @brief wavefront obj parser, written in c
 */

// newlocale() and uselocale() are POSIX 2008, declared also when the compiler is told to follow strict c11
#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "obj_parser.h"
#include <errno.h>
#include <locale.h>
#ifdef __APPLE__
#include <xlocale.h>
#endif
#include <stdarg.h>
#include <stdlib.h>
#include <ctype.h>
#include <math.h>

#define OBJ_LINE_MAX 4096     // bytes of one line with its '\n' and the '\0' after it
#define OBJ_READ_BLOCK 65536  // bytes read from the file at once
#define OBJ_MAX_FLOATS 7

/**
 * @brief puts the reason for a failure into model->error, the parser itself never prints anything
 */
static void set_error(obj_model *model, const char *format, ...) {
    va_list args;
    va_start(args, format);
    vsnprintf(model->error, sizeof(model->error), format, args);
    va_end(args);
}

static bool grow_array(void **array, size_t *capacity, const size_t needed, const size_t elem_size) {
    if (needed <= *capacity) return true;

    size_t new_capacity = *capacity ? *capacity * 2 : 64;
    while (new_capacity < needed) new_capacity *= 2;
    if (new_capacity > SIZE_MAX / elem_size) return false;

    void *grown = realloc(*array, new_capacity * elem_size);
    if (!grown) return false;

    *array = grown;
    *capacity = new_capacity;
    return true;
}

/**
 * @brief hands out the lines of a file, reads it in big blocks: faster than fgets(), which locks the file on each call
 */
typedef struct line_reader {
    FILE *file;
    char *block;  // OBJ_READ_BLOCK bytes
    size_t begin; // the first byte in block not handed out yet
    size_t end;   // bytes in block
} line_reader;

/**
 * @brief copies the next line with its '\n' into line and puts a '\0' after it, like fgets()
 * @note copied, not used in place: strtof() and strtol() skip spaces and line breaks before a number, in place they
 *       could read on into the next line
 * @return the line's length, 0 at the end of the file or on a read error (ferror() tells), SIZE_MAX when the line
 *         has more than line_size - 2 chars besides its '\n'
 */
static size_t read_line(line_reader *reader, char *line, const size_t line_size) {
    size_t length = 0;

    while (true) {
        if (reader->begin == reader->end) {
            reader->begin = 0;
            reader->end = fread(reader->block, 1, OBJ_READ_BLOCK, reader->file);
            if (reader->end == 0) break;
        }

        const char *start = reader->block + reader->begin;
        const size_t available = reader->end - reader->begin;
        const char *newline = memchr(start, '\n', available);
        const size_t take = newline ? (size_t)(newline - start) + 1 : available;
        if (take > line_size - 1 - length) return SIZE_MAX;

        memcpy(line + length, start, take);
        length += take;
        reader->begin += take;
        if (newline) break;
    }

    // the last line without a '\n' may only be as long as the others without theirs
    if (length == line_size - 1 && line[length - 1] != '\n') return SIZE_MAX;
    line[length] = '\0';
    return length;
}

static inline const char *skip_blank(const char *s) {
    while (*s == ' ' || *s == '\t') ++s;
    return s;
}

static inline bool is_line_end(const char c) {
    return c == '\0' || c == '\n' || c == '\r' || c == '#';
}

/**
 * @brief the float strtof() gives, faster for plain numbers such as -12.375 or 1.5e-05
 * @note the digits as a whole number up to 2^53 and the powers of ten up to 10^22 are exact doubles, so one division
 *       or multiplication rounds the exact value correctly to a double. rounding that double to a float gives the
 *       float closest to the exact value, the one strtof() returns, unless the double lands exactly halfway between
 *       two floats: the exact value can then lie on either side, and strtof() decides. it also gets everything else
 *       (more digits, a bigger exponent, inf, nan, hex). the value is between 1e-22 and 9e37, so never subnormal or
 *       too big for a float
 */
static inline float parse_float(const char *s, char **end) {
    static const double POWERS_OF_TEN[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                                           1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    const uint64_t MAX_DIGITS = (uint64_t)1 << 53;
    const char *p = s;
    const bool negative = *p == '-';
    if (*p == '-' || *p == '+') ++p;

    uint64_t digits = 0;
    int exponent = 0; // of ten
    bool any_digit = false;
    for (; *p >= '0' && *p <= '9'; ++p) {
        digits = digits * 10 + (uint64_t)(*p - '0');
        if (digits > MAX_DIGITS) return strtof(s, end);
        any_digit = true;
    }
    if (*p == '.') {
        for (++p; *p >= '0' && *p <= '9'; ++p) {
            digits = digits * 10 + (uint64_t)(*p - '0');
            if (digits > MAX_DIGITS || --exponent < -22) return strtof(s, end);
            any_digit = true;
        }
    }
    if (!any_digit) return strtof(s, end);

    if (*p == 'e' || *p == 'E') {
        const char *q = p + 1;
        const bool negative_exponent = *q == '-';
        if (*q == '-' || *q == '+') ++q;
        int written = 0;
        const char *first = q;
        for (; *q >= '0' && *q <= '9' && q - first < 3; ++q) written = written * 10 + (*q - '0');
        if (q == first || (*q >= '0' && *q <= '9')) return strtof(s, end);
        exponent += negative_exponent ? -written : written;
        p = q;
    }

    // only where the number clearly ends, strtof() could read on (0x1p3) or fail differently
    if (!(*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == '\0' || *p == '#')) return strtof(s, end);
    if (exponent < -22 || exponent > 22) return strtof(s, end);

    // the sign first, then the rounding also matches strtof() in the other rounding modes
    const double whole = negative ? -(double)digits : (double)digits;
    const double value = exponent < 0 ? whole / POWERS_OF_TEN[-exponent] : whole * POWERS_OF_TEN[exponent];
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    // a double has 29 more mantissa bits than a float, exactly halfway is the highest of them alone
    if ((bits & 0x1FFFFFFF) == 0x10000000) return strtof(s, end);

    *end = (char *)p;
    return (float)value;
}

/**
 * @brief the long strtol(s, end, 10) gives, faster: up to 18 digits can't overflow, more go to strtol()
 */
static inline long parse_long(const char *s, char **end) {
    const char *p = s;
    const bool negative = *p == '-';
    if (*p == '-' || *p == '+') ++p;
    if (*p < '0' || *p > '9') return strtol(s, end, 10);

    const char *first = p;
    unsigned long long value = 0;
    for (; *p >= '0' && *p <= '9'; ++p) {
        if (p - first >= 18) return strtol(s, end, 10);
        value = value * 10 + (unsigned long long)(*p - '0');
    }
    *end = (char *)p;
    return negative ? -(long)value : (long)value;
}

/**
 * @brief reads up to max floats, stops at the first thing that isn't a number
 * @return amount of floats read, -1 if one of them is nan/inf or there is junk after them
 */
static int parse_floats(const char *s, float *out, const int max) {
    int count = 0;

    while (count < max) {
        s = skip_blank(s);
        if (is_line_end(*s)) break;

        char *end = NULL;
        const float value = parse_float(s, &end);
        if (end == s || !isfinite(value)) return -1;

        out[count++] = value;
        s = end;
    }

    s = skip_blank(s);
    return is_line_end(*s) ? count : -1;
}

/**
 * @brief turns a 1 based (or negative = relative to the end) obj index into a 0 based one
 */
static bool resolve_index(const long raw, const size_t count, uint32_t *out) {
    if (count >= OBJ_IDX_NONE) return false;

    if (raw > 0 && (size_t)raw <= count) {
        *out = (uint32_t)(raw - 1);
        return true;
    }

    if (raw < 0) {
        // negated in unsigned, -raw overflows for LONG_MIN
        const size_t back = (size_t)0 - (size_t)raw;
        if (back <= count) {
            *out = (uint32_t)(count - back);
            return true;
        }
    }

    return false;
}

typedef enum { FACE_OK, FACE_MALFORMED, FACE_OUT_OF_MEMORY } face_result;

/**
 * @brief parses one "f" line, supports v, v/vt, v//vn and v/vt/vn corners
 * @note the corners go at the end of model->corners, which is as it was again when the face is malformed. the
 *       caller points face->indexes into it once all faces are read, model->corners still moves while it grows
 */
static face_result parse_face(const char *s, obj_model *model, size_t *corner_capacity, obj_face *face) {
    const size_t first = model->corner_count;

    while (true) {
        s = skip_blank(s);
        if (is_line_end(*s)) break;

        obj_list_idx idx = {OBJ_IDX_NONE, OBJ_IDX_NONE, OBJ_IDX_NONE};
        char *end = NULL;

        long raw = parse_long(s, &end);
        if (end == s || !resolve_index(raw, model->vertex_count, &idx.v)) goto MALFORMED;
        s = end;

        if (*s == '/') {
            ++s;
            if (*s != '/') {
                raw = parse_long(s, &end);
                if (end == s || !resolve_index(raw, model->texcoords_count, &idx.vt)) goto MALFORMED;
                s = end;
            }

            if (*s == '/') {
                ++s;
                raw = parse_long(s, &end);
                if (end == s || !resolve_index(raw, model->normals_count, &idx.vn)) goto MALFORMED;
                s = end;
            }
        }

        if (!is_line_end(*s) && *s != ' ' && *s != '\t') goto MALFORMED;

        if (!grow_array((void **)&model->corners, corner_capacity, model->corner_count + 1, sizeof(obj_list_idx))) {
            model->corner_count = first;
            return FACE_OUT_OF_MEMORY;
        }
        model->corners[model->corner_count++] = idx;
    }

    if (model->corner_count - first >= 3) {
        face->indexes = NULL;
        face->count = model->corner_count - first;
        return FACE_OK;
    }

MALFORMED:
    model->corner_count = first;
    return FACE_MALFORMED;
}

/**
 * @brief copies the rest of the line without the blanks around it, *out is NULL when that is empty
 * @return false when out of memory
 */
static bool copy_argument(const char *s, char **out) {
    *out = NULL;
    s = skip_blank(s);
    size_t length = strcspn(s, "\r\n");
    while (length > 0 && (s[length - 1] == ' ' || s[length - 1] == '\t')) --length;
    if (length == 0) return true;

    char *copy = malloc(length + 1);
    if (!copy) return false;
    memcpy(copy, s, length);
    copy[length] = '\0';
    *out = copy;
    return true;
}

/**
 * @brief index of name in model->material_names, adds it when it is new
 * @return false when out of memory
 */
static bool find_or_add_material(obj_model *model, size_t *capacity, char *name, uint32_t *index) {
    for (size_t i = 0; i < model->material_name_count; ++i) {
        if (strcmp(model->material_names[i], name) == 0) {
            free(name);
            *index = (uint32_t)i;
            return true;
        }
    }

    if (model->material_name_count >= OBJ_IDX_NONE - 1 ||
        !grow_array((void**)&model->material_names, capacity, model->material_name_count + 1, sizeof(char *))) {
        free(name);
        return false;
    }
    *index = (uint32_t)model->material_name_count;
    model->material_names[model->material_name_count++] = name;
    return true;
}

static inline bool starts_with_keyword(const char *s, const char *keyword) {
    const size_t length = strlen(keyword);
    if (strncmp(s, keyword, length) != 0) return false;
    const char next = s[length];
    return next == ' ' || next == '\t' || next == '\r' || next == '\n' || next == '\0';
}

static inline uint32_t float_to_channel(const float value) {
    const float clamped = value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
    return (uint32_t)(clamped * 255.0f + 0.5f);
}

/**
 * @brief the work of obj_parse_file(), line by line
 */
static bool parse_lines(line_reader *reader, obj_model *model) {
    size_t vertex_capacity = 0;
    size_t texcoords_capacity = 0;
    size_t normals_capacity = 0;
    size_t face_capacity = 0;
    size_t corner_capacity = 0;
    size_t library_capacity = 0;
    size_t material_capacity = 0;
    uint32_t current_material = OBJ_IDX_NONE;

    char line[OBJ_LINE_MAX];
    size_t line_number = 0;
    float values[OBJ_MAX_FLOATS];

    while (true) {
        const size_t length = read_line(reader, line, sizeof(line));
        if (length == 0) break;
        ++line_number;

        if (length == SIZE_MAX) {
            set_error(model, "obj line %zu is longer than %d chars", line_number, OBJ_LINE_MAX - 2);
            return false;
        }

        const char *s = skip_blank(line);

        // v x y z [w]  or  v x y z r g b (vertex colors, non standard but common)
        if (s[0] == 'v' && (s[1] == ' ' || s[1] == '\t')) {
            const int count = parse_floats(s + 2, values, OBJ_MAX_FLOATS);
            if (count != 3 && count != 4 && count != 6) goto PARSE_ERROR;
            if (!grow_array((void**)&model->vertices, &vertex_capacity, model->vertex_count + 1, sizeof(vertex_t))) goto OOM;

            // w is only a weight for rational curves, for meshes it is always 1
            color_t color = WHITE;
            if (count == 6) {
                color = COLOR(float_to_channel(values[3]), float_to_channel(values[4]), float_to_channel(values[5]));
            }

            model->vertices[model->vertex_count++] = VEC_INIT(vertex_t,
                VEC_INIT(vec4f_t, values[0], values[1], values[2], 1.0f),
                color
            );
            continue;
        }

        // vt u [v [w]]
        if (s[0] == 'v' && s[1] == 't' && (s[2] == ' ' || s[2] == '\t')) {
            const int count = parse_floats(s + 3, values, 3);
            if (count < 1) goto PARSE_ERROR;
            if (!grow_array((void**)&model->texcoords, &texcoords_capacity, model->texcoords_count + 1, sizeof(vec2f_t))) goto OOM;

            model->texcoords[model->texcoords_count++] = VEC_INIT(vec2f_t, values[0], count > 1 ? values[1] : 0.0f);
            continue;
        }

        // vn x y z
        if (s[0] == 'v' && s[1] == 'n' && (s[2] == ' ' || s[2] == '\t')) {
            if (parse_floats(s + 3, values, 3) != 3) goto PARSE_ERROR;
            if (!grow_array((void**)&model->normals, &normals_capacity, model->normals_count + 1, sizeof(vec3f_t))) goto OOM;

            model->normals[model->normals_count++] = VEC_INIT(vec3f_t, values[0], values[1], values[2]);
            continue;
        }

        // f a b c ...
        if (s[0] == 'f' && (s[1] == ' ' || s[1] == '\t')) {
            if (!grow_array((void**)&model->faces, &face_capacity, model->face_count + 1, sizeof(obj_face))) goto OOM;
            const face_result result = parse_face(s + 2, model, &corner_capacity, &model->faces[model->face_count]);
            if (result == FACE_MALFORMED) goto PARSE_ERROR;
            if (result == FACE_OUT_OF_MEMORY) goto OOM;

            model->faces[model->face_count].material = current_material;
            model->face_count++;
            continue;
        }

        // usemtl name: the faces after it use that material
        if (starts_with_keyword(s, "usemtl")) {
            char *name;
            if (!copy_argument(s + 6, &name)) goto OOM;
            if (!name) {
                // an empty usemtl goes back to no material
                current_material = OBJ_IDX_NONE;
                continue;
            }
            if (!find_or_add_material(model, &material_capacity, name, &current_material)) goto OOM;
            continue;
        }

        // mtllib file [file ...], kept as one string, the loader splits it if there is no file with that whole name
        if (starts_with_keyword(s, "mtllib")) {
            char *name;
            if (!copy_argument(s + 6, &name)) goto OOM;
            if (!name) continue;
            if (!grow_array((void**)&model->material_libs, &library_capacity, model->material_lib_count + 1, sizeof(char *))) {
                free(name);
                goto OOM;
            }
            model->material_libs[model->material_lib_count++] = name;
            continue;
        }

        // comments, empty lines, o, g, s, l, p, ... are ignored
    }

    if (ferror(reader->file)) {
        set_error(model, "failed reading the obj file");
        return false;
    }

    return true;

PARSE_ERROR:
    line[strcspn(line, "\r\n")] = '\0';
    set_error(model, "malformed obj line %zu: %.200s", line_number, line);
    return false;

OOM:
    set_error(model, "out of memory while parsing obj line %zu", line_number);
    return false;
}

bool obj_parse_file(FILE *file, obj_model *model) {
    memset(model, 0, sizeof(*model));
    if (!file) return false;

    line_reader reader = {file, malloc(OBJ_READ_BLOCK), 0, 0};
    if (!reader.block) {
        set_error(model, "out of memory while parsing the obj file");
        return false;
    }

#ifndef _WIN32
    // strtof() reads "1.5" as 1 where the decimal point is a comma, e.g. once a gtk or qt app switched to a german
    // locale: this thread uses the "C" locale while it parses, the rest of the program keeps its own
    const locale_t c_locale = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    const locale_t previous = c_locale ? uselocale(c_locale) : (locale_t)0;
#endif

    const bool ok = parse_lines(&reader, model);

#ifndef _WIN32
    if (c_locale) {
        uselocale(previous);
        freelocale(c_locale);
    }
#endif
    free(reader.block);

    // model->corners moved while it grew, so the faces point into it only now
    const obj_list_idx *corners = model->corners;
    for (size_t i = 0; i < model->face_count; ++i) {
        model->faces[i].indexes = (obj_list_idx *)corners;
        corners += model->faces[i].count;
    }
    return ok;
}

bool obj_load(const char *path, obj_model *model) {
    FILE *file = fopen(path, "r");
    if (!file) {
        memset(model, 0, sizeof(*model));
        set_error(model, "could not open %.200s (%s)", path, strerror(errno));
        return false;
    }

    const bool ok = obj_parse_file(file, model);
    fclose(file);
    return ok;
}

void obj_free(obj_model *model) {
    if (!model) return;

    for (size_t i = 0; i < model->material_lib_count; ++i) free(model->material_libs[i]);
    for (size_t i = 0; i < model->material_name_count; ++i) free(model->material_names[i]);
    free(model->material_libs);
    free(model->material_names);

    free(model->faces);
    free(model->corners);
    free(model->vertices);
    free(model->texcoords);
    free(model->normals);
    memset(model, 0, sizeof(*model));
}
