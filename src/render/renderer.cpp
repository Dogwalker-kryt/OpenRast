/**
 * @file
 * @brief renderer_t: setting up a frame and picking the shade mode policy, the rest is in renderer_detail.hpp
 */

#include "renderer_detail.hpp"

namespace openrast {

using namespace render_detail;

const char *shade_mode_name(const shade_mode_t mode) {
    switch (mode) {
        case SHADE_FLAT: return "flat";
        case SHADE_SMOOTH: return "smooth";
        case SHADE_NORMALS: return "normals";
        case SHADE_PBR: return "pbr";
        default: return "?";
    }
}

bool shade_mode_parse(const char *name, shade_mode_t *mode) {
    for (int i = 0; i < SHADE_MODE_COUNT; ++i) {
        if (std::strcmp(name, shade_mode_name(static_cast<shade_mode_t>(i))) == 0) {
            *mode = static_cast<shade_mode_t>(i);
            return true;
        }
    }
    return false;
}

const char *texture_filter_name(const texture_filter_t filter) {
    switch (filter) {
        case FILTER_NEAREST: return "nearest";
        case FILTER_BILINEAR: return "bilinear";
        case FILTER_TRILINEAR: return "trilinear";
        case FILTER_ANISOTROPIC: return "anisotropic";
        default: return "?";
    }
}

bool texture_filter_parse(const char *name, texture_filter_t *filter) {
    for (int i = 0; i < FILTER_COUNT; ++i) {
        if (std::strcmp(name, texture_filter_name(static_cast<texture_filter_t>(i))) == 0) {
            *filter = static_cast<texture_filter_t>(i);
            return true;
        }
    }
    return false;
}

namespace {

/**
 * @brief the upper 3x3 of a matrix that rotates, moves and scales uniformly, with the scale divided out
 */
mat3f_t rotation_of(const mat4f_t &m) {
    const float scale = std::sqrt(m.m[0][0] * m.m[0][0] + m.m[1][0] * m.m[1][0] + m.m[2][0] * m.m[2][0]);
    const float inv_scale = scale > 0.0f ? 1.0f / scale : 1.0f;
    mat3f_t out;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) out.m[r][c] = m.m[r][c] * inv_scale;
    }
    return out;
}

/**
 * @brief everything SHADE_PBR needs that is the same for all pixels: from the settings, the camera and frame.lights
 */
pbr_frame_t make_pbr_frame(const frame_t &frame, const render_settings_t &settings, const mat4f_t &rotation, const mat4f_t &projection) {
    // the camera's rotation turns from world to view space, its transpose the other way round
    const auto to_world = [&rotation](const vec3f_t v) -> vec3f_t {
        return {rotation.m[0][0] * v.x + rotation.m[1][0] * v.y + rotation.m[2][0] * v.z,
                rotation.m[0][1] * v.x + rotation.m[1][1] * v.y + rotation.m[2][1] * v.z,
                rotation.m[0][2] * v.x + rotation.m[1][2] * v.y + rotation.m[2][2] * v.z};
    };
    const auto linear = [](const float c) { return _mm256_cvtss_f32(base_color_to_linear(_mm256_set1_ps(c))); };

    pbr_frame_t out{};
    // the pixel (x, y) lies at (x / half_width - 1) / projection[0][0] to the right and (1 - y / half_height) /
    // projection[1][1] up, one unit ahead of the camera
    const float right = 1.0f / projection.m[0][0], up = 1.0f / projection.m[1][1];
    out.view[0] = to_world({right, -up, 1.0f});
    out.view[1] = to_world({-right / frame.half_width, 0.0f, 0.0f});
    out.view[2] = to_world({0.0f, up / frame.half_height, 0.0f});
    out.environment = settings.environment && !settings.environment->empty() ? settings.environment : &environment_studio();
    out.reflectance = &reflectance_table();
    out.environment_brightness = settings.environment_brightness;
    out.exposure = settings.exposure;
    out.base = {linear(frame.mesh->uniform_rgb.x), linear(frame.mesh->uniform_rgb.y), linear(frame.mesh->uniform_rgb.z)};
    out.filter = settings.filter;
    out.light_count = frame.lights.count;
    out.shadowed = frame.lights.shadowed;
    for (int i = 0; i < frame.lights.count; ++i) out.lights[i] = {to_world(frame.lights.lights[i].direction), frame.lights.lights[i].diffuse};
    out.shadow = &frame.shadow;
    return out;
}

/**
 * @brief the surfaces of a mesh ready for shading, at least one
 */
void make_pbr_surfaces(const mesh_t &mesh, std::vector<pbr_surface_t> *out) {
    const auto texture = [&mesh](const int index) { return index >= 0 && static_cast<size_t>(index) < mesh.textures.size() ? &mesh.textures[index] : nullptr; };
    const auto share = [](const float v) { return v > 0.0f ? std::min(v, 1.0f) : 0.0f; }; // nan is 0
    const auto add = [&](const surface_t &s) {
        out->push_back({share(s.metallic), share(s.roughness), s.emissive, texture(s.surface_map), texture(s.emissive_map)});
    };
    out->clear();
    for (const surface_t &s : mesh.surfaces) add(s);
    if (out->empty()) add(surface_t{});
}

} // namespace

struct renderer_t::state_t : render_state_t {
    using render_state_t::render_state_t;
};

renderer_t::renderer_t(const unsigned threads) : state_(std::make_unique<state_t>(threads)) {}

renderer_t::~renderer_t() = default;

unsigned renderer_t::threads() const {
    return state_->pool.size();
}

void renderer_t::render_shadow_map(shadow_map_t *map, const mesh_t *mesh, const mat4f_t *model_matrix) {
    const size_t texels = static_cast<size_t>(map->size) * map->size;
    if (map->light < 0 || map->size == 0 || map->depth.size() != texels) return;

    const int32_t last = static_cast<int32_t>(map->size) - 1;
    const pixel_rect_t screen = {0, 0, last, last};
    const tile_grid_t grid = tile_grid_t::make(screen);

    frame_t frame{};
    frame.target = {nullptr, map->depth.data(), map->size, texels};
    frame.samples = 1;
    frame.sample_reach = 0.0f;
    frame.mesh = mesh;
    frame.scratch = &state_->scratch;
    frame.mvp = mat4f_mul(map->view_projection, *model_matrix);
    frame.half_width = static_cast<float>(map->size) * 0.5f;
    frame.half_height = frame.half_width;
    // the first surface the light meets is always a front face of a closed mesh, an open one casts with both sides,
    // and so does one with cutout textures: the light comes in through their holes
    const bool cutouts = mesh->has_cutouts();
    frame.cull_backfaces = mesh->closed && !cutouts;

    // the first mesh after shadow_map_aim() clears the map, every thread its own tiles
    const color_t unused = 0;
    const color_t *clear = map->empty ? &unused : nullptr;
    map->empty = false;

    if (mesh->triangle_count() == 0) {
        if (clear) state_->pool.parallel_for(grid.count(), [&](const size_t tile, unsigned) { clear_rect(frame, grid.tile_rect(tile), 0); });
        return;
    }

    state_->transform(frame, false);
    const bool threaded = state_->pool.size() > 1;
    if (!threaded && clear) std::fill(map->depth.begin(), map->depth.end(), INFINITY);
    if (cutouts) {
        state_->draw(frame, depth_cutout_policy_t{}, grid, threaded, threaded ? clear : nullptr, nullptr);
    } else {
        state_->draw(frame, depth_policy_t{}, grid, threaded, threaded ? clear : nullptr, nullptr);
    }
}

void renderer_t::render_mesh(openrast::FB2 *fb, openrast::DB *db, const mesh_t *mesh, const mat4f_t *model_matrix,
                             const camera_t *camera, const render_settings_t *settings, const color_t *clear_color) {
    if (fb->width == 0 || fb->height == 0) return;

    thread_pool_t &pool = state_->pool;
    msaa_buffers_t &msaa = state_->msaa;
    const bool threaded = pool.size() > 1;

    const pixel_rect_t screen = {0, 0, static_cast<int32_t>(fb->width) - 1, static_cast<int32_t>(fb->height) - 1};
    const tile_grid_t grid = tile_grid_t::make(screen);

    const size_t triangle_count = mesh->triangle_count();
    const size_t pixels = static_cast<size_t>(fb->width) * fb->height;

    frame_t frame{};
    frame.fb = fb;
    frame.db = db;
    frame.target = openrast::simd::single_sample_target(fb, db);
    frame.samples = 1;
    frame.sample_reach = 0.0f;

    // an empty mesh needs no samples: fb gets cleared like without msaa, the next msaa call starts its samples from that
    const bool use_msaa = settings->msaa == openrast::simd::MSAA_SAMPLES && triangle_count > 0;
    if (use_msaa) {
        constexpr size_t S = openrast::simd::MSAA_SAMPLES;
        if (msaa.capacity < pixels) {
            // the old planes go first, so there is never room for both
            msaa.color.reset();
            msaa.depth.reset();
            msaa.capacity = 0;
            msaa.fb = nullptr;
            msaa.color.reset(new uint32_t[S * pixels]);
            msaa.depth.reset(new float[S * pixels]);
            msaa.capacity = pixels;
        }
        // only marks the tiles, see tile_samples_t
        if (clear_color) {
            msaa.tiles.assign(grid.count(), TILE_CLEARED);
            msaa.clear_color = *clear_color;
        } else if (!msaa.hold(fb, db)) {
            msaa.tiles.assign(grid.count(), TILE_MIRROR);
        }
        msaa.fb = fb;
        msaa.db = db;
        msaa.width = fb->width;
        msaa.height = fb->height;

        frame.target = {msaa.color.get(), msaa.depth.get(), fb->width, pixels};
        frame.samples = openrast::simd::MSAA_SAMPLES;
        frame.sample_reach = openrast::simd::MSAA_REACH;
    } else if ((triangle_count > 0 || clear_color) && (msaa.fb == fb || msaa.db == db)) {
        // fb or db get drawn without the samples, they don't show the same picture anymore
        msaa.fb = nullptr;
    }

    // msaa always draws tile by tile, even on one thread: it keeps track of its samples per tile, and a tile's
    // samples stay in the cache from the first triangle to the resolve
    const bool tiled = threaded || use_msaa;

    if (!tiled && clear_color) {
        openrast::clear_buf_FB2(fb, *clear_color);
        openrast::clear_DB(db, INFINITY);
    }

    if (triangle_count == 0) {
        if (tiled && clear_color) {
            pool.parallel_for(grid.count(), [&](const size_t tile, unsigned) { clear_rect(frame, grid.tile_rect(tile), *clear_color); });
        }
        return;
    }

    const float aspect = static_cast<float>(fb->width) / static_cast<float>(fb->height);
    const mat4f_t model_view = mat4f_mul(camera_view(camera), *model_matrix);
    const mat4f_t projection = camera_projection(camera, aspect);
    frame.mvp = mat4f_mul(projection, model_view);
    frame.mesh = mesh;
    frame.scratch = &state_->scratch;
    frame.half_width = static_cast<float>(fb->width) * 0.5f;
    frame.half_height = static_cast<float>(fb->height) * 0.5f;
    frame.cull_backfaces = settings->cull_backfaces;
    const bool pbr = settings->shade == SHADE_PBR;
    frame.tangents = mesh->normal_mapped() && settings->normal_maps && (settings->shade == SHADE_SMOOTH || pbr);

    // shadows need a map something was drawn into, and a light that is used
    const shadow_map_t *map = settings->shadows;
    const bool lit_mode = settings->shade == SHADE_FLAT || settings->shade == SHADE_SMOOTH || pbr;
    const bool map_ready = lit_mode && map && map->light >= 0 && !map->empty && map->size > 0 &&
                           map->depth.size() == static_cast<size_t>(map->size) * map->size;
    frame.lights = lights_in_view(settings->lighting, camera_rotation(camera), map_ready ? map->light : -1);
    frame.shadows = frame.lights.shadowed >= 0;

    // the model matrix only scales uniformly and the view only rotates, so the normal matrix is the upper 3x3 with the
    // scale divided out, normals stay unit length. pbr shading works in world space, where the environment is
    frame.normal_matrix = rotation_of(pbr ? *model_matrix : model_view);

    if (frame.shadows) {
        const mat4f_t &m = *model_matrix;
        frame.model_to_shadow = mat4f_mul(map->world_to_texel, m);
        // a model normal turned into world space (scale divided out), then into shadow map units, times the offset
        const float model_scale = std::sqrt(m.m[0][0] * m.m[0][0] + m.m[1][0] * m.m[1][0] + m.m[2][0] * m.m[2][0]);
        const float offset = SHADOW_NORMAL_OFFSET * map->texel / (model_scale > 0.0f ? model_scale : 1.0f);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                float sum = 0.0f;
                for (int k = 0; k < 3; ++k) sum += map->world_to_texel.m[r][k] * m.m[k][c];
                frame.normal_to_shadow.m[r][c] = sum * offset;
            }
        }
        const vec3f_t d = map->direction;
        frame.light_in_model = {m.m[0][0] * d.x + m.m[1][0] * d.y + m.m[2][0] * d.z,
                                m.m[0][1] * d.x + m.m[1][1] * d.y + m.m[2][1] * d.z,
                                m.m[0][2] * d.x + m.m[1][2] * d.y + m.m[2][2] * d.z};
        frame.shadow.depth = map->depth.data();
        frame.shadow.size = _mm256_set1_epi32(static_cast<int>(map->size));
        frame.shadow.bias = _mm256_set1_ps(SHADOW_DEPTH_BIAS * map->texel / map->radius);
    }

    state_->transform(frame, settings->shade != SHADE_FLAT);

    msaa_buffers_t *samples = use_msaa ? &msaa : nullptr;
    if (pbr) {
        const pbr_frame_t pbr_frame = make_pbr_frame(frame, *settings, camera_rotation(camera), projection);
        make_pbr_surfaces(*mesh, &state_->surfaces);
        draw_pbr({state_.get(), &frame, &grid, tiled, clear_color, samples, &pbr_frame});
        return;
    }

    const auto draw = [&](const auto &policy) { state_->draw(frame, policy, grid, tiled, clear_color, samples); };
    // the same policy with and without shadows, make(std::true_type) gives the one with
    const auto draw_lit = [&](const auto make) {
        if (frame.shadows) {
            draw(make(std::true_type{}));
        } else {
            draw(make(std::false_type{}));
        }
    };

    const light8_t light8(frame.lights);
    const frame_lights_t &lights = frame.lights;
    const vec3f_t uniform_rgb = mesh->uniform_rgb;
    const shadow8_t *shadow = &frame.shadow;

    if (mesh->textured() && lit_mode) {
        // textures come out of the sampler from 0 to 255, the base color takes the / 255
        const textured_draw_t textured = {state_.get(), &frame, &grid, tiled, clear_color, samples,
                                          settings->shade == SHADE_SMOOTH, frame.tangents, !mesh->uniform_color, settings->filter,
                                          _mm256_set1_ps(uniform_rgb.x / 255.0f), _mm256_set1_ps(uniform_rgb.y / 255.0f),
                                          _mm256_set1_ps(uniform_rgb.z / 255.0f), &light8};
        if (frame.shadows) {
            draw_textured<true>(textured);
        } else {
            draw_textured<false>(textured);
        }
        return;
    }

    switch (settings->shade) {
        case SHADE_FLAT:
            draw_lit([](auto s) { return flat_policy_t<decltype(s)::value>{}; });
            break;

        case SHADE_SMOOTH:
            if (mesh->uniform_color) {
                draw_lit([&](auto s) { return smooth_policy_t<false, decltype(s)::value>{{lights, uniform_rgb, shadow}}; });
            } else {
                draw_lit([&](auto s) { return smooth_policy_t<true, decltype(s)::value>{{lights, uniform_rgb, shadow}}; });
            }
            break;

        case SHADE_NORMALS:
        default:
            if (mesh->has_cutouts()) {
                draw(normals_cutout_policy_t{settings->filter});
            } else {
                draw(normals_policy_t{});
            }
            break;
    }
}

} // namespace openrast
