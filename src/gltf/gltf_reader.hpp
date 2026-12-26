#pragma once

/**
 * @file
 * @brief the parts of a glTF file everything else is read from: numbers and indices in the JSON, buffers, buffer views and accessors
 * @note only for the loader itself, gltf.hpp is for everyone else
 */

#include "json.hpp"
#include "../rasterizer/math/mat4d.hpp"
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace openrast {

/**
 * @brief a JSON number that is a whole number from 0 to limit - 1
 */
bool get_index(const json_t &value, uint64_t limit, size_t *out);

/**
 * @brief an optional whole number from 0 to 2^53, fallback when it isn't there
 */
bool get_size(const json_t &value, uint64_t fallback, uint64_t *out);

/**
 * @brief an array of exactly count finite numbers
 */
bool get_numbers(const json_t &value, size_t count, double *out);

std::string number_text(size_t n);

/**
 * @brief where the elements of an accessor are
 */
struct gltf_accessor_t {
    const uint8_t *data = nullptr; // null when it has no buffer view: all zeros, unless sparse
    size_t stride = 0;
    size_t count = 0;
    int component_type = 0;
    int components = 0;
    bool normalized = false;
    const json_t *sparse = nullptr;
};

struct gltf_buffer_t {
    bool tried = false;
    bool ok = false;
    std::string why; // it can't be read
    std::vector<uint8_t> owned;
    const uint8_t *data = nullptr;
    size_t size = 0;
};

/**
 * @brief reads what a glTF file consists of. every index, offset and count in it is checked before it is used
 */
struct gltf_reader_t {
    const json_t &doc;
    const std::string &directory;
    const uint8_t *bin; // the BIN chunk of a .glb, null for a .gltf
    size_t bin_size;
    std::vector<std::string> *warnings;
    std::string *error;
    uint64_t max_triangles;
    std::vector<gltf_buffer_t> buffers; // as many as the file has
    std::set<std::string> warned;       // each warning is listed once

    /**
     * @brief why the file can't be read, the first reason counts
     * @return false
     */
    bool fail(const std::string &why);

    void warn(const std::string &what);

    /**
     * @brief for something the model can do without: when read() returns false it says so in a warning, and the file is still good
     * @param what is left out then
     */
    template <typename Read>
    bool try_to(const std::string &what, const Read &read) {
        if (read()) return true;
        warn(what + " is left out: " + *error);
        error->clear();
        return false;
    }

    /**
     * @brief the bytes a uri names: a data uri, or a file relative to the glTF file
     * @param file when not null and the uri names a file, gets where it was found
     */
    bool load_uri(const std::string &uri, std::vector<uint8_t> *bytes, std::string *why, std::string *file = nullptr) const;

    /**
     * @brief a buffer of the file, it gets read the first time somebody asks for it
     * @return null when it can't be read
     */
    const gltf_buffer_t *buffer(size_t index);

    /**
     * @brief the bytes of a buffer view and its byteStride (0 when it has none)
     */
    bool view(const json_t &index_value, const uint8_t **data, size_t *size, size_t *stride);

    /**
     * @brief checks an accessor and finds its data, it has to have one of the given numbers of components and at most
     *        max_count elements
     * @param what it is for, in the reason when it fails
     */
    bool locate(const json_t &index_value, int min_components, int max_components, uint64_t max_count, gltf_accessor_t *found, const char *what);

    /**
     * @brief the elements of an accessor locate() found as floats, components after each other, with the sparse ones put in
     */
    bool copy_floats(const gltf_accessor_t &accessor, std::vector<float> *values, const char *what);

    /**
     * @brief locate() and copy_floats()
     */
    bool read_floats(const json_t &index, int min_components, int max_components, uint64_t max_count, std::vector<float> *values,
                     gltf_accessor_t *accessor, const char *what) {
        return locate(index, min_components, max_components, max_count, accessor, what) && copy_floats(*accessor, values, what);
    }

    /**
     * @brief the elements of a SCALAR accessor of unsigned integers, for indices
     */
    bool read_indices(const json_t &index, std::vector<uint32_t> *values, const char *what);

    /**
     * @brief replaces the elements a sparse accessor lists, in floats or in indices
     */
    bool apply_sparse(const gltf_accessor_t &accessor, std::vector<float> *floats, std::vector<uint32_t> *indices, const char *what);

private:
    bool open_buffer(size_t index, gltf_buffer_t *b) const;
};

} // namespace openrast
