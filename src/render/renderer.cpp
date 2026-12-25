/**
 * @file
 * @brief renderer_t: setting up a frame and picking the shade mode policy, the rest is in renderer_detail.hpp
 */

#include "renderer_detail.hpp"
#include "soft_shadows_detail.hpp"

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

const char *culling_name(const culling_t culling) {
    switch (culling) {
        case CULLING_AUTO: return "auto";
        case CULLING_OFF: return "off";
        case CULLING_ON: return "on";
        default: return "?";
    }
}

bool culling_parse(const char *name, culling_t *culling) {
    for (int i = 0; i < CULLING_COUNT; ++i) {
        if (std::strcmp(name, culling_name(static_cast<culling_t>(i))) == 0) {
            *culling = static_cast<culling_t>(i);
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
 * @brief where the camera is in world space
 */
vec3f_t place_of(const camera_t *camera) {
    // that far from its target, towards the viewer
    return vec3f_add(camera->target, turn_back(camera_rotation(camera), {0.0f, 0.0f, camera->distance}));
}

/**
 * @brief from the directions in the environment, which can be turned, to view space
 */
mat4f_t environment_to_view(const camera_t *camera, const render_settings_t &settings) {
    return mat4f_mul(camera_rotation(camera), mat4f_rotate_y(settings.environment_turn));
}

/**
 * @brief out[0] + out[1] * x + out[2] * y points from the pixel (x, y) towards the camera, in the space of the environment
 * @param to_view from environment_to_view(). or camera_rotation(), for world space
 */
void pixels_to_camera(const openrast::FB2 *fb, const mat4f_t &to_view, const mat4f_t &projection, vec3f_t *out) {
    // the pixel (x, y) lies at (x / half_width - 1) / projection[0][0] to the right and (1 - y / half_height) /
    // projection[1][1] up, one unit ahead of the camera
    const float half_width = static_cast<float>(fb->width) * 0.5f, half_height = static_cast<float>(fb->height) * 0.5f;
    const float right = 1.0f / projection.m[0][0], up = 1.0f / projection.m[1][1];
    out[0] = turn_back(to_view, {right, -up, 1.0f});
    out[1] = turn_back(to_view, {-right / half_width, 0.0f, 0.0f});
    out[2] = turn_back(to_view, {0.0f, up / half_height, 0.0f});
}

/**
 * @brief what the pixels of fb need to look up the soft shadows of settings. its points are null when there are none
 */
soft_lookup_t soft_shadows_of(const openrast::FB2 *fb, const camera_t *camera, const mat4f_t &projection, const render_settings_t &settings) {
    const soft_shadows_t *soft = settings.soft_shadows;
    if (!soft || !soft_shadows_ready(*soft)) return {};
    soft_lookup_t out = soft_lookup(*soft, settings.environment_turn);
    const float scale = 1.0f / soft->step;
    pixels_to_camera(fb, camera_rotation(camera), projection, out.view);
    for (vec3f_t &v : out.view) v = {v.x * scale, v.y * scale, v.z * scale};
    const vec3f_t from_low = vec3f_sub(place_of(camera), soft->low);
    out.camera = {from_low.x * scale, from_low.y * scale, from_low.z * scale};
    return out;
}

/**
 * @brief the discs of the lights that have one
 * @param to_view from environment_to_view()
 * @param pixel the angle between the middle of the picture and the pixel next to it
 */
void add_discs(const lighting_t &lighting, const mat4f_t &to_view, const float turn, const float exposure, const float pixel, background_frame_t *out) {
    // far brighter than white, but not so much that it loses all of its color
    constexpr float BRIGHTEST = 8.0f;
    for (int i = 0; i < std::clamp(lighting.count, 0, MAX_LIGHTS); ++i) {
        const directional_light_t &light = lighting.lights[i];
        const vec3f_t d = light.follow_camera ? turn_back(to_view, light.direction) : turn_back(mat4f_rotate_y(turn), light.direction);
        const float length_squared = vec3f_dot(d, d), radius = std::min(light.disc, 1.0f);
        if (!(radius > 0.0f) || !(length_squared > 0.0f) || !std::isfinite(length_squared)) continue;
        // a surface that faces the disc gets diffuse from it: the smaller it is, the brighter
        const float peak = std::max({light.diffuse.x, light.diffuse.y, light.diffuse.z}) / (radius * radius) * exposure;
        if (!(peak > 0.0f)) continue;
        const float scale = std::min(1.0f, BRIGHTEST / peak) / (radius * radius);

        // it fades out within a pixel around its edge
        const float inner = std::cos(std::max(radius - 0.5f * pixel, 0.0f)), outer = std::cos(radius + 0.5f * pixel);
        auto &disc = out->discs[out->disc_count++];
        disc.direction = vec3f_normalize(d);
        disc.color = {light.diffuse.x * scale, light.diffuse.y * scale, light.diffuse.z * scale};
        disc.edge = outer;
        disc.slope = 1.0f / std::max(inner - outer, 1e-7f);
    }
}


/**
 * @brief the ground and what is needed to look up the shadows on it, out->view and out->soft have to be there
 */
void add_ground(const ground_t &ground, const camera_t *camera, const render_settings_t &settings, background_frame_t *out) {
    const vec3f_t place = place_of(camera);
    const float above = place.y - ground.height;
    if (!(above > 0.0f) || !std::isfinite(above)) return;
    const mat4f_t turn = mat4f_rotate_y(settings.environment_turn);
    out->ground = true;
    out->above = above;
    out->eye = ground.eye;
    out->camera = turn_back(turn, place);

    // soft shadows on another ground than the one they were made for would be in the wrong places
    if (out->soft.ground && !(std::fabs(ground.height - settings.soft_shadows->ground) < SOFT_FLOOR_HEIGHT * settings.soft_shadows->step)) out->soft.ground = nullptr;
    const shadow_map_t *map = shadow_map_ready(settings.shadows) ? settings.shadows : nullptr;
    if (!map && !out->soft.ground) return;

    // the shares of the light on the ground: that of the light with the shadow map, which ground can say itself, and that of
    // the environment in the rest
    const level_light_t level = light_on_level(environment_of(settings), settings.environment_brightness, settings.lighting, camera_rotation(camera));
    const vec3f_t sun = map && map->light < MAX_LIGHTS ? level.lights[map->light] : vec3f_t{0.0f, 0.0f, 0.0f};
    const bool computed = ground.shadow.x < 0.0f || ground.shadow.y < 0.0f || ground.shadow.z < 0.0f;
    const auto share = [](const float part, const float total) { return total > 0.0f ? std::min(part / total, 1.0f) : 0.0f; };
    const auto missing_of = [&](const float part, const float all, const float said) { return !map ? 0.0f : computed ? share(part, all) : said; };
    const vec3f_t missing = {missing_of(sun.x, level.all.x, ground.shadow.x), missing_of(sun.y, level.all.y, ground.shadow.y),
                             missing_of(sun.z, level.all.z, ground.shadow.z)};
    const auto around_of = [&](const float around, const float rest, const float gone) { return std::max(1.0f - gone, 0.0f) * share(around, rest); };
    out->around_share = {around_of(level.around.x, level.all.x - sun.x, missing.x), around_of(level.around.y, level.all.y - sun.y, missing.y),
                         around_of(level.around.z, level.all.z - sun.z, missing.z)};
    const auto per_light = [](const float all) { return all > 1e-20f ? 1.0f / all : 0.0f; };
    out->per_light = {per_light(level.all.x), per_light(level.all.y), per_light(level.all.z)};
    if (!(missing.x > 0.0f || missing.y > 0.0f || missing.z > 0.0f)) return;
    const mat4f_t to_texel = mat4f_mul(map->world_to_texel, turn);
    const auto along = [&to_texel](const vec3f_t v, const float w) -> vec3f_t {
        const vec4f_t t = mat4f_mul_vec4f(&to_texel, {v.x, v.y, v.z, w});
        return {t.x, t.y, t.z};
    };
    out->shadow_share = missing;
    out->shadow_camera = along(out->camera, 1.0f);
    for (int i = 0; i < 3; ++i) out->shadow_view[i] = along(out->view[i], 0.0f);
    out->shadow = shadow_lookup(*map);
}

/**
 * @brief everything SHADE_PBR needs that is the same for all pixels: from the settings, the camera and frame.lights
 * @param to_view from environment_to_view()
 */
pbr_frame_t make_pbr_frame(const frame_t &frame, const camera_t *camera, const render_settings_t &settings, const mat4f_t &to_view, const mat4f_t &projection) {
    const auto linear = [](const float c) { return _mm256_cvtss_f32(base_color_to_linear(_mm256_set1_ps(c))); };

    pbr_frame_t out{};
    pixels_to_camera(frame.fb, to_view, projection, out.view);
    out.environment = &environment_of(settings);
    out.reflectance = &reflectance_table();
    out.environment_brightness = settings.environment_brightness;
    out.exposure = settings.exposure;
    out.glow = _mm256_set1_epi32(settings.glow > 0.0f ? -1 : 0);
    out.base = {linear(frame.mesh->uniform_rgb.x), linear(frame.mesh->uniform_rgb.y), linear(frame.mesh->uniform_rgb.z)};
    out.filter = settings.filter;
    out.light_count = frame.lights.count;
    out.shadowed = frame.lights.shadowed;
    for (int i = 0; i < frame.lights.count; ++i) out.lights[i] = {turn_back(to_view, frame.lights.lights[i].direction), frame.lights.lights[i].diffuse};
    out.shadow = &frame.shadow;
    out.soft = soft_shadows_of(frame.fb, camera, projection, settings);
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

/**
 * @brief draws the panorama into the pixels of rect whose depth is still infinity
 * @param target fb and db, or the msaa samples: then every sample gets it that no mesh covers, and fb their average
 */
template <int Samples>
void fill_background(const background_frame_t &frame, const openrast::simd::sample_target_t &target, openrast::FB2 *fb, const pixel_rect_t &rect) {
    const __m256 infinity = _mm256_set1_ps(INFINITY);
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const auto write = [](uint32_t *to, const __m256i color) { _mm256_storeu_si256(reinterpret_cast<__m256i *>(to), color); };
    for (int32_t y = rect.min_y; y <= rect.max_y; ++y) {
        const size_t row = static_cast<size_t>(y) * target.stride;
        for (int32_t x = rect.min_x; x <= rect.max_x; x += 8) {
            const __m256i inside = _mm256_cmpgt_epi32(_mm256_set1_epi32(rect.max_x - x + 1), lane);
            const bool whole = x + 7 <= rect.max_x;
            const size_t i = row + static_cast<size_t>(x);
            __m256i open[Samples];
            __m256i any = _mm256_setzero_si256();
            for (int s = 0; s < Samples; ++s) {
                const __m256 depth = openrast::simd::load_lanes(target.depth + static_cast<size_t>(s) * target.plane + i, inside, whole);
                open[s] = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(depth, infinity, _CMP_EQ_OQ)), inside);
                any = _mm256_or_si256(any, open[s]);
            }
            if (_mm256_testz_si256(any, any)) continue;

            __m256i color = pbr_background(frame, x, y);
            __m256i all = open[0];
            for (int s = 1; s < Samples; ++s) all = _mm256_and_si256(all, open[s]);
            if (openrast::simd::all_lanes(all)) {
                // as nearly everywhere. what was there before doesn't get loaded: another core has it, and the store would have to
                // ask for it once more
                for (int s = 0; s < (Samples > 1 ? Samples : 0); ++s) write(target.color + static_cast<size_t>(s) * target.plane + i, color);
                write(fb->buffer + i, color);
                continue;
            }
            if constexpr (Samples > 1) {
                __m256i samples[Samples];
                for (int s = 0; s < Samples; ++s) {
                    uint32_t *plane = target.color + static_cast<size_t>(s) * target.plane + i;
                    samples[s] = _mm256_blendv_epi8(openrast::simd::load_lanes(plane, inside, whole), color, open[s]);
                    openrast::simd::store_lanes(plane, open[s], color, whole);
                }
                color = average_samples(samples[0], samples[1], samples[2], samples[3]);
            }
            openrast::simd::store_lanes(fb->buffer + i, any, color, whole);
        }
    }
}

/**
 * @brief draws the solid triangles of a mesh with every kind of shading but SHADE_PBR
 * @param tiled, clear_color, samples see render_state_t::draw()
 */
void draw_solid(const frame_t &frame, const render_settings_t &settings, const tile_grid_t &grid, const bool tiled, const color_t *clear_color,
                msaa_buffers_t *samples, const light8_t &light8, render_state_t *state) {
    const auto draw = [&](const auto &policy) { state->draw(frame, policy, grid, tiled, clear_color, samples); };
    // the same policy with and without shadows, make(std::true_type) gives the one with
    const auto draw_lit = [&](const auto make) {
        if (frame.shadows) {
            draw(make(std::true_type{}));
        } else {
            draw(make(std::false_type{}));
        }
    };

    const mesh_t &mesh = *frame.mesh;
    const frame_lights_t &lights = frame.lights;
    const vec3f_t uniform_rgb = mesh.uniform_rgb;
    const shadow8_t *shadow = &frame.shadow;

    if (mesh.textured() && (settings.shade == SHADE_FLAT || settings.shade == SHADE_SMOOTH)) {
        // textures come out of the sampler from 0 to 255, the base color takes the / 255
        const textured_draw_t textured = {state, &frame, &grid, tiled, clear_color, samples,
                                          settings.shade == SHADE_SMOOTH, frame.tangents, !mesh.uniform_color, settings.filter,
                                          _mm256_set1_ps(uniform_rgb.x / 255.0f), _mm256_set1_ps(uniform_rgb.y / 255.0f),
                                          _mm256_set1_ps(uniform_rgb.z / 255.0f), &light8};
        if (frame.shadows) {
            draw_textured<true>(textured);
        } else {
            draw_textured<false>(textured);
        }
        return;
    }

    switch (settings.shade) {
        case SHADE_FLAT:
            draw_lit([](auto s) { return flat_policy_t<decltype(s)::value>{}; });
            break;

        case SHADE_SMOOTH:
            if (mesh.uniform_color) {
                draw_lit([&](auto s) { return smooth_policy_t<false, decltype(s)::value>{{lights, uniform_rgb, shadow}}; });
            } else {
                draw_lit([&](auto s) { return smooth_policy_t<true, decltype(s)::value>{{lights, uniform_rgb, shadow}}; });
            }
            break;

        case SHADE_NORMALS:
        default:
            if (frame.cutouts) {
                draw(normals_cutout_policy_t{settings.filter});
            } else {
                draw(normals_policy_t{});
            }
            break;
    }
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

    frame_t frame = make_depth_frame(*mesh, map->view_projection, *model_matrix, map->depth.data(), map->size, &state_->scratch);

    // the first mesh after shadow_map_aim() clears the map, every thread its own tiles
    const color_t unused = 0;
    const color_t *clear = map->empty ? &unused : nullptr;
    map->empty = false;

    if (mesh->triangle_count() == 0) {
        if (clear) state_->clear(frame, grid, 0);
        return;
    }

    // what reaches out of the map towards the light is cut off, its back throws the shadow then
    if (state_->transform(frame, false, 0, mesh->vertex_count())) frame.hidden[1] = SIDE_NO_SHADOW;
    const bool threaded = state_->pool.size() > 1;
    if (!threaded && clear) std::fill(map->depth.begin(), map->depth.end(), INFINITY);
    if (frame.cutouts) {
        state_->draw(frame, depth_cutout_policy_t{}, grid, threaded, threaded ? clear : nullptr, nullptr);
    } else {
        state_->draw(frame, depth_policy_t{}, grid, threaded, threaded ? clear : nullptr, nullptr);
    }
}

bool renderer_t::render_soft_shadows(soft_shadows_t *soft, const uint32_t most) {
    soft_go_on(soft, &state_->pool, most);
    return !soft->work;
}

void renderer_t::render_background(openrast::FB2 *fb, const openrast::DB *db, const hdr_image_t *panorama, const camera_t *camera,
                                   const render_settings_t *settings, const ground_t *ground) {
    if (fb->width == 0 || fb->height == 0) return;
    // the sampler doesn't check anything
    if (panorama->width == 0 || panorama->height == 0 || panorama->pixels.size() != static_cast<size_t>(panorama->width) * panorama->height) return;

    const mat4f_t to_view = environment_to_view(camera, *settings);
    const mat4f_t projection = camera_projection(camera, static_cast<float>(fb->width) / static_cast<float>(fb->height));
    background_frame_t frame{};
    pixels_to_camera(fb, to_view, projection, frame.view);
    for (vec3f_t &v : frame.view) v = {-v.x, -v.y, -v.z};
    frame.panorama = panorama;
    frame.brightness = settings->environment_brightness;
    frame.exposure = settings->exposure;
    frame.glow = _mm256_set1_epi32(settings->glow > 0.0f ? -1 : 0);
    add_discs(settings->lighting, to_view, settings->environment_turn, settings->exposure, 2.0f / (projection.m[1][1] * static_cast<float>(fb->height)), &frame);
    if (ground) {
        frame.soft = soft_shadows_of(fb, camera, projection, *settings);
        add_ground(*ground, camera, *settings, &frame);
    }

    const tile_grid_t grid = tile_grid_t::make({0, 0, static_cast<int32_t>(fb->width) - 1, static_cast<int32_t>(fb->height) - 1});
    const size_t pixels = static_cast<size_t>(fb->width) * fb->height;
    msaa_buffers_t &msaa = state_->msaa;
    const bool samples = msaa.hold(fb, db);
    state_->pool.parallel_for(grid.count(), [&](const size_t tile, unsigned) {
        const pixel_rect_t rect = grid.tile_rect(tile);
        if (samples && msaa.tiles[tile] == TILE_DRAWN) {
            fill_background<openrast::simd::MSAA_SAMPLES>(frame, {msaa.color.get(), msaa.depth.get(), fb->width, pixels}, fb, rect);
            return;
        }
        fill_background<1>(frame, {fb->buffer, db->buffer, fb->width, pixels}, fb, rect);
        // samples that were only marked as cleared are what fb shows now
        if (samples) msaa.tiles[tile] = TILE_MIRROR;
    });
}

void renderer_t::render_glow(openrast::FB2 *fb, const render_settings_t *settings) {
    if (settings->glow > 0.0f) add_glow(fb->buffer, fb->width, fb->height, std::min(settings->glow, 1.0f), &state_->pool, &state_->glow);
}

void renderer_t::render_mesh(openrast::FB2 *fb, openrast::DB *db, const mesh_t *mesh, const mat4f_t *model_matrix,
                             const camera_t *camera, const render_settings_t *settings, const color_t *clear_color) {
    if (fb->width == 0 || fb->height == 0) return;

    thread_pool_t &pool = state_->pool;
    msaa_buffers_t &msaa = state_->msaa;
    const bool threaded = pool.size() > 1;

    const pixel_rect_t screen = {0, 0, static_cast<int32_t>(fb->width) - 1, static_cast<int32_t>(fb->height) - 1};
    const tile_grid_t grid = tile_grid_t::make(screen);

    const size_t solid = settings->parts == PARTS_BLENDED ? 0 : mesh->solid_triangles();
    const size_t blended = settings->parts == PARTS_SOLID ? 0 : mesh->blended_triangles;
    const size_t triangle_count = solid + blended;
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

    if (solid == 0) {
        if (tiled && clear_color) state_->clear(frame, grid, *clear_color);
        if (blended == 0) return;
    }

    const float aspect = static_cast<float>(fb->width) / static_cast<float>(fb->height);
    const mat4f_t model_view = mat4f_mul(camera_view(camera), *model_matrix);
    const mat4f_t projection = camera_projection(camera, aspect);
    frame.mvp = mat4f_mul(projection, model_view);
    frame.mirrored = is_mirrored(*model_matrix);
    frame.mesh = mesh;
    frame.cutouts = mesh->has_cutouts();
    frame.indexes = mesh->indexes.data();
    frame.first = 0;
    frame.last = solid;
    frame.scratch = &state_->scratch;
    frame.half_width = static_cast<float>(fb->width) * 0.5f;
    frame.half_height = static_cast<float>(fb->height) * 0.5f;
    const bool pbr = settings->shade == SHADE_PBR;
    frame.tangents = mesh->normal_mapped() && settings->normal_maps && (settings->shade == SHADE_SMOOTH || pbr);

    // shadows need a map something was drawn into, and a light that is used
    const shadow_map_t *map = settings->shadows;
    const bool lit_mode = settings->shade == SHADE_FLAT || settings->shade == SHADE_SMOOTH || pbr;
    frame.lights = lights_in_view(settings->lighting, camera_rotation(camera), lit_mode && shadow_map_ready(map) ? map->light : -1);
    frame.shadows = frame.lights.shadowed >= 0;

    // the model matrix only scales uniformly and the view only rotates, so the normal matrix is the upper 3x3 with the
    // scale divided out, normals stay unit length. pbr shading works in the space of the environment
    frame.normal_matrix = rotation_of(pbr ? mat4f_mul(mat4f_rotate_y(-settings->environment_turn), *model_matrix) : model_view);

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
        frame.shadow = shadow_lookup(*map);
    }

    // a few panes of glass in a big mesh have their vertices at its end
    const size_t first_vertex = solid == 0 ? *std::min_element(mesh->indexes.end() - static_cast<ptrdiff_t>(blended * 3), mesh->indexes.end()) : 0;
    const bool cut = state_->transform(frame, settings->shade != SHADE_FLAT, first_vertex, mesh->vertex_count());
    hide_sides(frame, settings->culling, cut);

    msaa_buffers_t *samples = use_msaa ? &msaa : nullptr;
    // the see-through triangles come after the solid ones, on top of what is there by then
    const auto draw_see_through = [&](const light8_t *light8, const pbr_frame_t *pbr_frame) {
        frame.first = mesh->solid_triangles();
        frame.last = mesh->triangle_count();
        const blended_draw_t layers = {state_.get(), &frame, &grid, samples, settings->shade, settings->filter, settings->glow > 0.0f, light8, pbr_frame};
        pbr_frame ? draw_blended_pbr(layers) : draw_blended(layers);
    };

    if (pbr) {
        pbr_frame_t pbr_frame = make_pbr_frame(frame, camera, *settings, environment_to_view(camera, *settings), projection);
        make_pbr_surfaces(*mesh, &state_->surfaces);
        if (solid > 0) draw_pbr({state_.get(), &frame, &grid, tiled, clear_color, samples, &pbr_frame});
        // the layers get mixed as light, and that is only known when they keep how bright they are
        pbr_frame.glow = _mm256_set1_epi32(-1);
        if (blended > 0) draw_see_through(nullptr, &pbr_frame);
        return;
    }

    const light8_t light8(frame.lights);
    if (solid > 0) draw_solid(frame, *settings, grid, tiled, clear_color, samples, light8, state_.get());
    if (blended > 0) draw_see_through(&light8, nullptr);
}

} // namespace openrast
