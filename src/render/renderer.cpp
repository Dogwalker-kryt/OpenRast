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
 * @brief turns v the other way round than the rotation m
 */
vec3f_t turn_back(const mat4f_t &m, const vec3f_t v) {
    return {m.m[0][0] * v.x + m.m[1][0] * v.y + m.m[2][0] * v.z,
            m.m[0][1] * v.x + m.m[1][1] * v.y + m.m[2][1] * v.z,
            m.m[0][2] * v.x + m.m[1][2] * v.y + m.m[2][2] * v.z};
}

/**
 * @brief from the directions in the environment, which can be turned, to view space
 */
mat4f_t environment_to_view(const camera_t *camera, const render_settings_t &settings) {
    return mat4f_mul(camera_rotation(camera), mat4f_rotate_y(settings.environment_turn));
}

/**
 * @brief out[0] + out[1] * x + out[2] * y points from the pixel (x, y) towards the camera, in the space of the environment
 * @param to_view from environment_to_view()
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
 * @return whether something can be looked up in map
 */
bool shadow_map_ready(const shadow_map_t *map) {
    return map && map->light >= 0 && !map->empty && map->size > 0 && map->depth.size() == static_cast<size_t>(map->size) * map->size;
}

/**
 * @brief how far behind the stored depth a surface has to be to lie in the shadow
 */
shadow8_t shadow_lookup(const shadow_map_t &map) {
    return {map.depth.data(), _mm256_set1_epi32(static_cast<int>(map.size)), _mm256_set1_ps(SHADOW_DEPTH_BIAS * map.texel / map.radius)};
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
 * @brief the environment of SHADE_PBR
 */
const environment_t &environment_of(const render_settings_t &settings) {
    return settings.environment && !settings.environment->empty() ? *settings.environment : environment_studio();
}

/**
 * @brief how much of the light on level ground comes from the light with the shadow map, per channel
 */
vec3f_t shadow_on_level(const render_settings_t &settings, const mat4f_t &rotation) {
    const __m256 zero = _mm256_setzero_ps();
    const rgb8_t around = environment_irradiance(environment_of(settings), zero, _mm256_set1_ps(1.0f), zero);
    const float brightness = settings.environment_brightness;
    vec3f_t all = {_mm256_cvtss_f32(around.r) * brightness, _mm256_cvtss_f32(around.g) * brightness, _mm256_cvtss_f32(around.b) * brightness};
    vec3f_t missing = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < std::clamp(settings.lighting.count, 0, MAX_LIGHTS); ++i) {
        const directional_light_t &light = settings.lighting.lights[i];
        const vec3f_t d = light.follow_camera ? turn_back(rotation, light.direction) : light.direction;
        const float length = std::sqrt(vec3f_dot(d, d));
        if (!(length > 0.0f) || !(d.y > 0.0f)) continue;
        const vec3f_t part = {light.diffuse.x * d.y / length, light.diffuse.y * d.y / length, light.diffuse.z * d.y / length};
        all = vec3f_add(all, part);
        if (i == settings.shadows->light) missing = part;
    }
    const auto share = [](const float part, const float total) { return total > 0.0f ? std::min(part / total, 1.0f) : 0.0f; };
    return {share(missing.x, all.x), share(missing.y, all.y), share(missing.z, all.z)};
}

/**
 * @brief the ground and what is needed to look up the shadows on it, out->view has to be there
 */
void add_ground(const ground_t &ground, const camera_t *camera, const render_settings_t &settings, background_frame_t *out) {
    // the camera is this far from its target, towards the viewer
    const vec3f_t from_target = turn_back(camera_rotation(camera), {0.0f, 0.0f, camera->distance});
    const vec3f_t place = {camera->target.x + from_target.x, camera->target.y + from_target.y, camera->target.z + from_target.z};
    const float above = place.y - ground.height;
    if (!(above > 0.0f) || !std::isfinite(above)) return;
    const mat4f_t turn = mat4f_rotate_y(settings.environment_turn);
    out->ground = true;
    out->above = above;
    out->eye = ground.eye;
    out->camera = turn_back(turn, place);

    const shadow_map_t *map = settings.shadows;
    if (!shadow_map_ready(map)) return;
    const bool computed = ground.shadow.x < 0.0f || ground.shadow.y < 0.0f || ground.shadow.z < 0.0f;
    const vec3f_t missing = computed ? shadow_on_level(settings, camera_rotation(camera)) : ground.shadow;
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
pbr_frame_t make_pbr_frame(const frame_t &frame, const render_settings_t &settings, const mat4f_t &to_view, const mat4f_t &projection) {
    const auto linear = [](const float c) { return _mm256_cvtss_f32(base_color_to_linear(_mm256_set1_ps(c))); };

    pbr_frame_t out{};
    pixels_to_camera(frame.fb, to_view, projection, out.view);
    out.environment = &environment_of(settings);
    out.reflectance = &reflectance_table();
    out.environment_brightness = settings.environment_brightness;
    out.exposure = settings.exposure;
    out.base = {linear(frame.mesh->uniform_rgb.x), linear(frame.mesh->uniform_rgb.y), linear(frame.mesh->uniform_rgb.z)};
    out.filter = settings.filter;
    out.light_count = frame.lights.count;
    out.shadowed = frame.lights.shadowed;
    for (int i = 0; i < frame.lights.count; ++i) out.lights[i] = {turn_back(to_view, frame.lights.lights[i].direction), frame.lights.lights[i].diffuse};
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

/**
 * @brief draws the panorama into the pixels of rect whose depth is still infinity
 * @param target fb and db, or the msaa samples: then every sample gets it that no mesh covers, and fb their average
 */
template <int Samples>
void fill_background(const background_frame_t &frame, const openrast::simd::sample_target_t &target, openrast::FB2 *fb, const pixel_rect_t &rect) {
    const __m256 infinity = _mm256_set1_ps(INFINITY);
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for (int32_t y = rect.min_y; y <= rect.max_y; ++y) {
        const size_t row = static_cast<size_t>(y) * target.stride;
        for (int32_t x = rect.min_x; x <= rect.max_x; x += 8) {
            const __m256i inside = _mm256_cmpgt_epi32(_mm256_set1_epi32(rect.max_x - x + 1), lane);
            const size_t i = row + static_cast<size_t>(x);
            __m256i open[Samples];
            __m256i any = _mm256_setzero_si256();
            for (int s = 0; s < Samples; ++s) {
                const __m256 depth = _mm256_maskload_ps(target.depth + static_cast<size_t>(s) * target.plane + i, inside);
                open[s] = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(depth, infinity, _CMP_EQ_OQ)), inside);
                any = _mm256_or_si256(any, open[s]);
            }
            if (_mm256_testz_si256(any, any)) continue;

            __m256i color = pbr_background(frame, x, y);
            if constexpr (Samples > 1) {
                __m256i samples[Samples];
                for (int s = 0; s < Samples; ++s) {
                    int *plane = reinterpret_cast<int *>(target.color + static_cast<size_t>(s) * target.plane + i);
                    samples[s] = _mm256_blendv_epi8(_mm256_maskload_epi32(plane, inside), color, open[s]);
                    _mm256_maskstore_epi32(plane, open[s], color);
                }
                color = average_samples(samples[0], samples[1], samples[2], samples[3]);
            }
            _mm256_maskstore_epi32(reinterpret_cast<int *>(fb->buffer + i), any, color);
        }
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
    add_discs(settings->lighting, to_view, settings->environment_turn, settings->exposure, 2.0f / (projection.m[1][1] * static_cast<float>(fb->height)), &frame);
    if (ground) add_ground(*ground, camera, *settings, &frame);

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

    state_->transform(frame, settings->shade != SHADE_FLAT);

    msaa_buffers_t *samples = use_msaa ? &msaa : nullptr;
    if (pbr) {
        const pbr_frame_t pbr_frame = make_pbr_frame(frame, *settings, environment_to_view(camera, *settings), projection);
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
