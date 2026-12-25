/**
 * libFuzzer target: a flag byte, obj text, a NUL byte, mtl text. The model goes through mesh_build() and gets
 * rendered by fuzz_render(), the flags pick the shading, culling, filter, camera, lights and shadows. Bump maps of the mtl
 * text become normal maps made from the checkerboard, as heights or as normals. map_d makes a cutout of a checkerboard with
 * see-through texels, the x of its -s is the alpha cutoff, or smoke when there is a d too. Roughness, metallic and emissive maps
 * are checkerboards too.
 * Build and run with `make fuzz`, see the README.
 */
#include "../../src/render/material.hpp"
#include "../../src/render/mesh.hpp"
#include "../../src/render/normal_map.hpp"
#include "fuzz_render.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace openrast;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 2) return 0;
    const uint8_t flags = data[0];
    ++data; --size;
    const uint8_t *split = static_cast<const uint8_t *>(memchr(data, 0, size));
    const size_t obj_size = split ? static_cast<size_t>(split - data) : size;
    const std::string mtl = split ? std::string(reinterpret_cast<const char *>(split + 1), size - obj_size - 1) : std::string();

    obj_model model{};
    std::string obj(reinterpret_cast<const char *>(data), obj_size);
    obj.push_back('\n');
    FILE *file = fmemopen(obj.data(), obj.size(), "r");
    const bool parsed = obj_parse_file(file, &model);
    fclose(file);
    if (!parsed) { obj_free(&model); return 0; }

    // materials as materials_load() would make them, the textures come from one small checkerboard
    material_library_t library;
    const std::vector<mtl_material_t> parsed_mtl = mtl_parse(mtl);
    image_t checker;
    checker.width = 4; checker.height = 3;
    for (uint32_t i = 0; i < 12; ++i) checker.pixels.push_back(i % 2 ? 0xFFFFFFFFu : 0xFF203040u);
    library.images.push_back(checker);
    library.image_paths.push_back("checker");
    // the checkerboard as heights and as normals, with the multiplier of the first bump statement
    float multiplier = 1.0f;
    for (const mtl_material_t &p : parsed_mtl) {
        if (!p.bump_map.file.empty()) {
            multiplier = p.bump_multiplier;
            break;
        }
    }
    library.images.push_back(normal_map_from_heights(checker, multiplier));
    library.images.push_back(normal_map_from_normals(checker, multiplier));
    library.image_paths.push_back("checker heights");
    library.image_paths.push_back("checker normals");
    // and with an alpha from 0 to 255, for cutouts
    image_t holes = checker;
    for (uint32_t i = 0; i < 12; ++i) holes.pixels[i] = (holes.pixels[i] & 0x00FFFFFFu) | ((i * 23u) << 24);
    library.images.push_back(holes);
    library.image_paths.push_back("checker with holes");
    for (size_t i = 0; i < model.material_name_count; ++i) {
        material_t m;
        if (!parsed_mtl.empty()) {
            const mtl_material_t &p = parsed_mtl[i % parsed_mtl.size()];
            m.diffuse = p.diffuse;
            m.uv_scale = p.diffuse_map.uv_scale;
            m.uv_offset = p.diffuse_map.uv_offset;
            if (!p.diffuse_map.file.empty()) m.image = 0;
            if (!p.bump_map.file.empty()) m.normal_image = p.bump_is_normal_map ? 2 : 1;
            if (!p.alpha_map.file.empty()) {
                m.image = 3;
                m.alpha_cutoff = p.alpha_map.uv_scale.x;
            }
            m.alpha = p.alpha;
            m.blended = p.alpha < 1.0f;
            m.surface.roughness = p.roughness;
            m.surface.metallic = p.metallic;
            m.surface.emissive = p.emissive;
            if (!p.roughness_map.file.empty() || !p.metallic_map.file.empty()) m.surface.surface_map = 0;
            if (!p.emissive_map.file.empty()) m.surface.emissive_map = 3;
        }
        library.materials.push_back(m);
    }

    mesh_t mesh;
    const bool built = mesh_build(&model, (flags & 64) ? nullptr : &library, (flags & 128) ? 0.0f : 1.0471976f, &mesh);
    obj_free(&model);
    if (!built) return 0;

    fuzz_render(mesh, flags);
    return 0;
}
