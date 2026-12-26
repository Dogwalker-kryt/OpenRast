#pragma once

/**
 * @file
 * @brief everything for drawing OBJ and glTF models with OpenRast in one header: link openrast::core (CMake) or use
 *        pkg-config openrast, then
 *
 *     mesh_t mesh;
 *     std::string error;
 *     if (!mesh_load("model.glb", &mesh, nullptr, &error)) ...
 *     renderer_t renderer(0);
 *     renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &background);
 *
 * see examples/render_obj.cpp for the whole program and docs/api.md for the rest
 */

#include "openrast_version.h"
#include "gltf/gltf.hpp"
#include "gltf/json.hpp"
#include "image/alpha.hpp"
#include "image/image.hpp"
#include "obj_parser/obj_parser.h"
#include "rasterizer/Framebuffer/Framebuffer.hpp"
#include "rasterizer/colors.h"
#include "render/animation.hpp"
#include "render/camera.hpp"
#include "render/environment.hpp"
#include "render/lighting.hpp"
#include "render/normal_map.hpp"
#include "render/material.hpp"
#include "render/mesh.hpp"
#include "render/panorama.hpp"
#include "render/renderer.hpp"
#include "render/shadow_map.hpp"
#include "render/sky.hpp"
#include "render/soft_shadows.hpp"
#include "render/surface_map.hpp"
#include "render/texture.hpp"
