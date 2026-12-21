#pragma once

/**
 * @file
 * @brief mtl materials and the images they use
 */

#include "../image/image.hpp"
#include "../obj_parser/obj_parser.h"
#include <string>
#include <vector>

namespace openrast {

/**
 * @brief the part of an mtl material the renderer uses
 */
struct mtl_material_t {
    std::string name;
    vec3f_t diffuse = {1.0f, 1.0f, 1.0f}; // Kd
    std::string diffuse_map;              // map_Kd file name as written, / instead of \, empty = none
    vec2f_t uv_scale = {1.0f, 1.0f};      // map_Kd -s
    vec2f_t uv_offset = {0.0f, 0.0f};     // map_Kd -o

    // bump, map_Bump (any case) or norm: file name as written, / instead of \, empty = none. norm is always a
    // normal map, the others are one unless the image is gray, then it holds heights (see image_is_gray())
    std::string bump_map;
    bool bump_is_normal_map = false;      // it came from norm
    float bump_multiplier = 1.0f;         // -bm
    vec2f_t bump_uv_scale = {1.0f, 1.0f}; // -s of the bump map
    vec2f_t bump_uv_offset = {0.0f, 0.0f}; // -o of the bump map

    // map_d: file name as written, / instead of \, empty = none. it makes the material a cutout (see
    // material_t::alpha_cutoff), solid where the image is bright, or opaque when it has an alpha channel
    std::string alpha_map;
    char alpha_channel = 0;                // -imfchan: r, g, b, m (the alpha) or l (the brightness), 0 = not given
    vec2f_t alpha_uv_scale = {1.0f, 1.0f}; // -s of the alpha map
    vec2f_t alpha_uv_offset = {0.0f, 0.0f}; // -o of the alpha map
};

/**
 * @brief parses the text of an mtl file, unknown statements are skipped
 * @note numbers are read with a '.' as the decimal point whatever the locale, like obj_parse_file() does
 */
std::vector<mtl_material_t> mtl_parse(const std::string &text);

/**
 * @brief how a material reflects light, for SHADE_PBR. its base color is the color and the texture that the other shade
 *        modes use too
 */
struct surface_t {
    // 0 = plastic, wood, stone, ...: scatters light in its base color and mirrors a bit of it (4 % straight ahead) in
    // white. 1 = metal: mirrors light in its base color and scatters none
    float metallic = 0.0f;
    float roughness = 0.5f;               // 0 = polished like a mirror, 1 = dull
    vec3f_t emissive = {0.0f, 0.0f, 0.0f}; // light it gives off by itself, linear: 1 is as bright as white in full light
    // textures that say it for every texel, -1 = none. in a material_t they are indexes into
    // material_library_t::images, in a mesh_t into mesh_t::textures
    int surface_map = -1;  // green times roughness, blue times metallic, red is how much light from all around gets there
    int emissive_map = -1; // a color, times emissive
};

/**
 * @brief a material ready for mesh_build()
 */
struct material_t {
    vec3f_t diffuse = {1.0f, 1.0f, 1.0f};
    int image = -1; // index into material_library_t::images, -1 = no texture
    // index into material_library_t::images of a tangent space normal map as normal_map.hpp describes it,
    // -1 = none. materials_load() makes it from the bump map
    int normal_image = -1;
    // of the texture coordinates, for the texture and the normal map: those of map_Kd, or of the bump map when
    // there is no map_Kd
    vec2f_t uv_scale = {1.0f, 1.0f};
    vec2f_t uv_offset = {0.0f, 0.0f};
    surface_t surface;
    // a cutout material, leaves and fences for example: where the alpha of its texture is less than this (from 0 to
    // 1) the surface is left out. 0 = the alpha doesn't matter. it takes a texture, without one the surface is solid
    float alpha_cutoff = 0.0f;
};

/**
 * @brief the materials of one obj file: materials[i] is the one obj_model.material_names[i] refers to
 */
struct material_library_t {
    std::vector<material_t> materials;
    std::vector<image_t> images;           // every texture and normal map once, even when several materials use it
    std::vector<std::string> image_paths;  // the file images[i] came from
};

/**
 * @brief finds path on disk, also when the case of some letters differs (models made on windows often get it wrong)
 * @return the path that exists, empty when there is none
 */
std::string find_file(const std::string &path);

/**
 * @brief the bytes of a whole file
 * @return false when it can't be opened or read, a directory for example
 */
bool read_file(const std::string &path, std::vector<uint8_t> *bytes);

/**
 * @brief reads the mtllib files of model and the textures they use, relative to the directory of obj_path
 * @note bump maps become normal maps: gray ones with normal_map_from_heights(), the others and those of norm
 *       statements with normal_map_from_normals()
 * @param warnings missing or broken files, the materials affected fall back to white without texture (or without
 *        normal map)
 * @return false only when out of memory
 */
bool materials_load(const char *obj_path, const obj_model *model, material_library_t *library, std::vector<std::string> *warnings);

} // namespace openrast
