#pragma once

/**
 * @file
 * @brief mtl materials and the images they use
 */

#include "../image/image.hpp"
#include "../obj_parser/obj_parser.h"
#include "texture.hpp"
#include <string>
#include <vector>

namespace openrast {

/**
 * @brief a texture statement of an mtl file
 */
struct mtl_map_t {
    std::string file;                 // as written, / instead of \, empty = none
    char channel = 0;                 // -imfchan: r, g, b, m (the alpha) or l (the brightness), 0 = not given
    vec2f_t uv_scale = {1.0f, 1.0f};  // -s
    vec2f_t uv_offset = {0.0f, 0.0f}; // -o
    bool clamp = false;               // -clamp on: past its edges the texture doesn't repeat, see WRAP_CLAMP
};

/**
 * @brief the part of an mtl material the renderer uses
 */
struct mtl_material_t {
    std::string name;
    vec3f_t diffuse = {1.0f, 1.0f, 1.0f}; // Kd
    mtl_map_t diffuse_map;                // map_Kd

    // bump, map_Bump (any case) or norm. norm is always a normal map, the others are one unless the image is gray, then
    // it holds heights (see image_is_gray())
    mtl_map_t bump_map;
    bool bump_is_normal_map = false; // it came from norm
    float bump_multiplier = 1.0f;    // -bm

    // map_d. it makes the material a cutout (see material_t::alpha_cutoff), solid where the image is bright, or opaque
    // when it has an alpha channel
    mtl_map_t alpha_map;

    // d: how much of what is behind it the material hides, 1 = everything. below that it is blended, see material_t. without a d
    // it is what Tr leaves of 1. some programs mix the two up, so a Tr of 1 alone doesn't make anything vanish
    float alpha = 1.0f;

    // how it reflects light, see surface_t. Pr and Pm say it. most files are older and only have Ns, the exponent of a
    // highlight: roughness is (2 / (Ns + 2))^(1/4) then, the microfacets with a highlight as wide. Blender turns its
    // roughness into Ns, and in reflecting materials (illum 3 and 6) its metallic into Ka, with formulas of its own, they
    // are turned back for its files. a material without highlights (Ks 0 0 0, illum 0 or 1) is dull
    float roughness = 0.5f;
    float metallic = 0.0f;
    mtl_map_t roughness_map; // map_Pr, takes the place of the number
    mtl_map_t metallic_map;  // map_Pm, takes the place of the number

    // Ke, a color like Kd. white when there is only a map_Ke
    vec3f_t emissive = {0.0f, 0.0f, 0.0f};
    mtl_map_t emissive_map; // map_Ke
};

/**
 * @brief parses the text of an mtl file, unknown statements are skipped
 * @note numbers are read with a '.' as the decimal point whatever the locale, like obj_parse_file() does
 */
std::vector<mtl_material_t> mtl_parse(const std::string &text);

/**
 * @brief how a material reflects light, for SHADE_PBR (unlit counts for the other shade modes too). its base color is the
 *        color and the texture that they all use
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
    // it looks exactly like its base color, in any light and with every kind of shading that has light: no shadows on it, no
    // highlights, no tone mapping, and nothing of the above. for scans, whose pictures have their light already, for labels and
    // painted shadows. it casts shadows like others and gives back the light that falls on it, but it is no lamp
    bool unlit = false;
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
    // of the texture coordinates, for all its textures: those of the first one it has
    vec2f_t uv_scale = {1.0f, 1.0f};
    vec2f_t uv_offset = {0.0f, 0.0f};
    surface_t surface;
    // how each of its textures wants to be looked up: what it shows past its edges, and whether its texels are to be seen
    texture_sampler_t image_sampler;
    texture_sampler_t normal_sampler;
    texture_sampler_t surface_sampler;  // of surface.surface_map
    texture_sampler_t emissive_sampler; // of surface.emissive_map
    // a cutout material, leaves and fences for example: where the alpha of its texture is less than this (from 0 to
    // 1) the surface is left out. 0 = the alpha doesn't matter. it takes a texture, without one the surface is solid
    float alpha_cutoff = 0.0f;
    // see-through: glass, smoke or something that fades away. alpha is how much it hides of what is behind it, from 0 to 1, times
    // the alpha of its texture and of the vertices. alpha_cutoff doesn't matter then
    bool blended = false;
    float alpha = 1.0f; // only of a blended one
    // it can only be seen from the front, the side its corners go around counterclockwise on. glTF materials are like that
    // unless they are doubleSided, those of obj files never
    bool one_sided = false;
};

/**
 * @brief the materials of one obj file: materials[i] is the one obj_model.material_names[i] refers to
 */
struct material_library_t {
    std::vector<material_t> materials;
    std::vector<image_t> images;           // every texture, normal map, ... once, even when several materials use it
    std::vector<std::string> image_paths;  // the file images[i] came from, the first when it was made from several
    surface_t default_surface;             // of the triangles without a material
    bool default_one_sided = false;        // whether they can only be seen from the front, like material_t::one_sided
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
 *       statements with normal_map_from_normals(). map_Pr and map_Pm become one image with surface_map_build(): the
 *       channel is the one -imfchan names (r, g, b or m), without it green for roughness and blue for metallic, where
 *       images with both of them have it. a gray image is the same in every channel
 * @note several images are read side by side, on threads that end before this returns
 * @param warnings missing or broken files, the materials affected fall back to white without texture (or without
 *        normal map, ...)
 * @return false only when out of memory
 */
bool materials_load(const char *obj_path, const obj_model *model, material_library_t *library, std::vector<std::string> *warnings);

} // namespace openrast
