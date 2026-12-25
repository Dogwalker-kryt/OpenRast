/**
 * @file
 * @brief mesh_build(): triangulation, consistent winding, normals with a crease angle, vertex deduplication, materials,
 *        textures and tangents for normal maps
 */

#include "mesh.hpp"
#include "../gltf/gltf.hpp"
#include "animation_detail.hpp"
#include "image_jobs.hpp"
#include <strings.h>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <map>
#include <tuple>
#include <new>
#include <utility>

namespace openrast {

namespace {

constexpr uint32_t NONE = UINT32_MAX;

// see mesh_sample(): one of so many triangles, but at least and at most this many of them
constexpr size_t TRIANGLES_PER_SAMPLE = 4;
constexpr size_t MIN_SAMPLES = 64;
constexpr size_t MAX_SAMPLES = 256;

struct corner_t {
    uint32_t v;
    uint32_t vn;
    uint32_t vt;
};

vec3f_t add(const vec3f_t a, const vec3f_t b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
vec3f_t sub(const vec3f_t a, const vec3f_t b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
vec3f_t scale(const vec3f_t a, const float s) { return {a.x * s, a.y * s, a.z * s}; }
float dot(const vec3f_t a, const vec3f_t b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

vec3f_t cross(const vec3f_t a, const vec3f_t b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

/**
 * @return v scaled to length 1, or (0, 0, 0) if it has no length or isn't finite
 */
vec3f_t normalized_or_zero(const vec3f_t v) {
    const float length = std::sqrt(dot(v, v));
    if (!(length > 0.0f) || !std::isfinite(length)) return {0.0f, 0.0f, 0.0f};
    return scale(v, 1.0f / length);
}

bool same_bits(const vec3f_t a, const vec3f_t b) {
    return std::memcmp(&a, &b, sizeof(vec3f_t)) == 0;
}

bool same_bits(const vec2f_t a, const vec2f_t b) {
    return std::memcmp(&a, &b, sizeof(vec2f_t)) == 0;
}

vec3f_t multiply(const vec3f_t a, const vec3f_t b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }

vec3f_t color_to_rgb(const color_t color) {
    return {
        static_cast<float>((color >> 16) & 0xFF) / 255.0f,
        static_cast<float>((color >> 8) & 0xFF) / 255.0f,
        static_cast<float>(color & 0xFF) / 255.0f
    };
}

vec3f_t model_position(const obj_model *model, const uint32_t v) {
    const vec4f_t p = model->vertices[v].pos;
    return {p.x, p.y, p.z};
}

/**
 * @brief triangles around every position as one flat list: the ones touching position v are
 *        triangles[start[v]] to triangles[start[v + 1] - 1]
 */
struct incidence_t {
    std::vector<uint32_t> start;
    std::vector<uint32_t> triangles;
};

incidence_t build_incidence(const std::vector<corner_t> &corners, const size_t position_count) {
    incidence_t inc;
    inc.start.assign(position_count + 1, 0);
    for (const corner_t &c : corners) inc.start[c.v + 1]++;
    for (size_t i = 0; i < position_count; ++i) inc.start[i + 1] += inc.start[i];

    inc.triangles.resize(corners.size());
    std::vector<uint32_t> fill(inc.start.begin(), inc.start.end() - 1);
    for (size_t i = 0; i < corners.size(); ++i) inc.triangles[fill[corners[i].v]++] = static_cast<uint32_t>(i / 3);
    return inc;
}

bool is_degenerate(const corner_t *c) {
    return c[0].v == c[1].v || c[1].v == c[2].v || c[0].v == c[2].v;
}

/**
 * @brief for every edge of every triangle the one other triangle with that edge: neighbours[t * 3 + e] is across the
 *        edge from corner e to corner e + 1 of triangle t, NONE at borders, where more than two triangles share the
 *        edge and for degenerate triangles, which are never anyone's neighbour either
 * @note each edge is found once, at the smaller of its two positions: the edges there are sorted by their other end,
 *       and an end that exactly two of them have is an edge with two triangles
 */
std::vector<uint32_t> find_neighbours(const std::vector<corner_t> &corners, const incidence_t &inc) {
    struct edge_t {
        uint32_t other; // the position at the far end
        size_t slot;    // triangle * 3 + edge
    };
    std::vector<uint32_t> neighbours(corners.size(), NONE);
    std::vector<edge_t> around;
    const size_t position_count = inc.start.size() - 1;

    for (size_t a = 0; a < position_count; ++a) {
        around.clear();
        for (uint32_t k = inc.start[a]; k < inc.start[a + 1]; ++k) {
            const size_t u = inc.triangles[k];
            const corner_t *c = &corners[u * 3];
            if (is_degenerate(c)) continue;
            const size_t i = c[0].v == a ? 0 : (c[1].v == a ? 1 : 2);
            const uint32_t next = c[(i + 1) % 3].v;
            const uint32_t previous = c[(i + 2) % 3].v;
            if (next > a) around.push_back({next, u * 3 + i});
            if (previous > a) around.push_back({previous, u * 3 + (i + 2) % 3});
        }

        // a handful of edges around most positions: insertion sort, std::sort for the centers of big fans
        if (around.size() <= 32) {
            for (size_t j = 1; j < around.size(); ++j) {
                const edge_t edge = around[j];
                size_t to = j;
                for (; to > 0 && around[to - 1].other > edge.other; --to) around[to] = around[to - 1];
                around[to] = edge;
            }
        } else {
            std::sort(around.begin(), around.end(), [](const edge_t &x, const edge_t &y) { return x.other < y.other; });
        }

        for (size_t j = 0; j < around.size();) {
            size_t end = j + 1;
            while (end < around.size() && around[end].other == around[j].other) ++end;
            if (end - j == 2) {
                neighbours[around[j].slot] = static_cast<uint32_t>(around[j + 1].slot / 3);
                neighbours[around[j + 1].slot] = static_cast<uint32_t>(around[j].slot / 3);
            }
            j = end;
        }
    }

    return neighbours;
}

/**
 * @return true when the triangle with corners c runs from position a to b, so a neighbour that also runs from a to b
 *         disagrees with it about which side is the front
 */
bool runs_from_to(const corner_t *c, const uint32_t a, const uint32_t b) {
    return (c[0].v == a && c[1].v == b) || (c[1].v == a && c[2].v == b) || (c[2].v == a && c[0].v == b);
}

/**
 * @brief the triangles of a model while it becomes a mesh
 */
struct triangles_t {
    std::vector<corner_t> corners;    // 3 for each
    std::vector<uint32_t> neighbours; // 3 for each, see find_neighbours()
    std::vector<uint8_t> turned;      // 1 = it goes around the other way than in the file
    std::vector<uint32_t> pieces;     // the number of the connected piece it belongs to, NONE for degenerate ones
    uint32_t piece_count = 0;

    size_t count() const { return corners.size() / 3; }
    const corner_t *operator[](const size_t t) const { return &corners[t * 3]; }

    /**
     * @brief turns triangle t around: swaps its corners 1 and 2, which reverses its edges and swaps edges 0 and 2
     */
    void turn_around(const size_t t) {
        std::swap(corners[t * 3 + 1], corners[t * 3 + 2]);
        std::swap(neighbours[t * 3], neighbours[t * 3 + 2]);
        turned[t] ^= 1;
    }
};

/**
 * @brief flips triangles so that neighbours agree on which side is the front. every connected piece keeps the
 *        side that most of its area already had, so consistently wound meshes stay exactly as they are
 * @note numbers the pieces
 * @return how many triangles got flipped
 */
size_t orient_consistently(const obj_model *model, triangles_t &triangles) {
    std::vector<uint8_t> flip(triangles.count(), 0);
    std::vector<uint32_t> piece;
    size_t flipped = 0;

    triangles.pieces.assign(triangles.count(), NONE);
    triangles.piece_count = 0;
    for (size_t seed = 0; seed < triangles.count(); ++seed) {
        if (triangles.pieces[seed] != NONE || is_degenerate(triangles[seed])) continue;

        // breadth first through shared edges, piece doubles as the queue
        const uint32_t number = triangles.piece_count++;
        piece.assign(1, static_cast<uint32_t>(seed));
        triangles.pieces[seed] = number;
        uint8_t any_flip = 0;

        for (size_t next = 0; next < piece.size(); ++next) {
            const size_t t = piece[next];
            const corner_t *c = triangles[t];

            for (int e = 0; e < 3; ++e) {
                const uint32_t u = triangles.neighbours[t * 3 + e];
                if (u == NONE || triangles.pieces[u] != NONE) continue;

                // as wound in the file they agree when they run along the shared edge in opposite directions
                const bool same_direction = runs_from_to(triangles[u], c[e].v, c[(e + 1) % 3].v);
                flip[u] = flip[t] ^ static_cast<uint8_t>(same_direction);
                any_flip |= flip[u];
                triangles.pieces[u] = number;
                piece.push_back(u);
            }
        }

        // all agree with the seed: nothing would flip, whatever the areas
        if (!any_flip) continue;

        double kept_area = 0.0;
        double flipped_area = 0.0;
        for (const uint32_t t : piece) {
            const corner_t *c = triangles[t];
            const vec3f_t p0 = model_position(model, c[0].v);
            const vec3f_t n = cross(sub(model_position(model, c[1].v), p0), sub(model_position(model, c[2].v), p0));
            (flip[t] ? flipped_area : kept_area) += std::sqrt(dot(n, n));
        }

        const uint8_t invert = flipped_area > kept_area;
        for (const uint32_t t : piece) {
            if (!(flip[t] ^ invert)) continue;
            triangles.turn_around(t);
            ++flipped;
        }
    }

    return flipped;
}

/**
 * @brief whether the corners two neighbours have at the edge between them agree about where the surface points
 * @param e the edge of triangle t that u is across of
 */
bool normals_agree(const triangles_t &triangles, const std::vector<vec3f_t> &corner_normals, const size_t t, const int e, const size_t u) {
    for (const size_t mine : {t * 3 + e, t * 3 + (e + 1) % 3}) {
        size_t theirs = u * 3;
        while (triangles.corners[theirs].v != triangles.corners[mine].v) ++theirs;
        if (!(dot(corner_normals[mine], corner_normals[theirs]) > 0.0f)) return false;
    }
    return true;
}

/**
 * @brief turns triangles around so that their front is the side their normals point to
 * @note not every triangle on its own: normals from a file are averages, and a small fold of a smooth surface can point away
 *       from them. turned around it would be lit from the wrong side, and be a hole when back faces are left out. so
 *       neighbours whose normals agree at the edge between them stay together, most of their area decides for all
 * @param area_normals per triangle, wound like triangles, as long as twice its area
 * @param face_normals per triangle, get turned around too
 */
void turn_to_normals(triangles_t &triangles, std::vector<vec3f_t> &corner_normals, const std::vector<vec3f_t> &area_normals,
                     std::vector<vec3f_t> &face_normals) {
    // > 0 when the triangle faces where its normals point
    const auto agreement = [&](const size_t t) {
        return dot(area_normals[t], add(add(corner_normals[t * 3], corner_normals[t * 3 + 1]), corner_normals[t * 3 + 2]));
    };
    std::vector<uint8_t> visited;
    std::vector<uint32_t> group;

    // only groups with a triangle that disagrees matter, most meshes have none
    for (size_t seed = 0; seed < triangles.count(); ++seed) {
        if (!(agreement(seed) < 0.0f)) continue;
        if (visited.empty()) visited.assign(triangles.count(), 0);
        if (visited[seed]) continue;

        group.assign(1, static_cast<uint32_t>(seed));
        visited[seed] = 1;
        double sum = 0.0;
        for (size_t next = 0; next < group.size(); ++next) {
            const size_t t = group[next];
            sum += agreement(t);
            for (int e = 0; e < 3; ++e) {
                const uint32_t u = triangles.neighbours[t * 3 + e];
                if (u == NONE || visited[u] || !normals_agree(triangles, corner_normals, t, e, u)) continue;
                visited[u] = 1;
                group.push_back(u);
            }
        }
        if (!(sum < 0.0)) continue;

        for (const size_t t : group) {
            triangles.turn_around(t);
            std::swap(corner_normals[t * 3 + 1], corner_normals[t * 3 + 2]);
            face_normals[t] = scale(face_normals[t], -1.0f);
        }
    }
}

/**
 * @brief the direction in which u grows on a triangle, and its handedness
 * @param uv in image space (v down)
 * @param face_normal unit, wound like the triangle
 * @param handedness +1 when up in the image (-v) is on the left of the tangent seen from the front, the usual case,
 *        -1 for a mirrored texture
 * @return the tangent scaled to the triangle's area, (0, 0, 0) when the texture coordinates don't span an area
 */
vec3f_t triangle_tangent(const vec3f_t p[3], const vec2f_t uv[3], const vec3f_t face_normal, float *handedness) {
    const vec3f_t e1 = sub(p[1], p[0]);
    const vec3f_t e2 = sub(p[2], p[0]);
    const float du1 = uv[1].x - uv[0].x;
    const float dv1 = uv[1].y - uv[0].y;
    const float du2 = uv[2].x - uv[0].x;
    const float dv2 = uv[2].y - uv[0].y;
    const float det = du1 * dv2 - du2 * dv1;
    *handedness = 1.0f;
    if (!(std::fabs(det) > 0.0f) || !std::isfinite(det)) return {0.0f, 0.0f, 0.0f};

    // dp/du and dp/dv from e1 = dp/du * du1 + dp/dv * dv1 and the same for e2
    const vec3f_t tangent = scale(sub(scale(e1, dv2), scale(e2, dv1)), 1.0f / det);
    const vec3f_t down = scale(sub(scale(e2, du1), scale(e1, du2)), 1.0f / det);
    if (dot(cross(face_normal, tangent), down) > 0.0f) *handedness = -1.0f;

    const float area = std::sqrt(dot(cross(e1, e2), cross(e1, e2)));
    const vec3f_t unit = normalized_or_zero(tangent);
    return std::isfinite(area) ? scale(unit, area) : vec3f_t{0.0f, 0.0f, 0.0f};
}

/**
 * @brief some direction at right angles to n, for vertices whose texture coordinates give none
 */
vec3f_t any_perpendicular(const vec3f_t n) {
    const vec3f_t axis = std::fabs(n.x) < 0.9f ? vec3f_t{1.0f, 0.0f, 0.0f} : vec3f_t{0.0f, 1.0f, 0.0f};
    const vec3f_t t = normalized_or_zero(cross(axis, n));
    return dot(t, t) > 0.0f ? t : vec3f_t{1.0f, 0.0f, 0.0f};
}

/**
 * @brief finds the closed surfaces: the pieces where every edge is shared by two triangles that run along it in opposite
 *        directions, and whose front faces point out
 * @return per piece, 1 = it is one
 */
std::vector<uint8_t> find_closed_pieces(const obj_model *model, const triangles_t &triangles) {
    struct piece_t {
        double origin[3];    // a point of it, so that a small piece far away from (0, 0, 0) has an exact volume too
        double volume = 0.0; // 6 times what it encloses, < 0 when its front faces point in
        double area = 0.0;   // twice its area
    };
    std::vector<piece_t> pieces(triangles.piece_count);
    std::vector<uint8_t> known(triangles.piece_count, 0), closed(triangles.piece_count, 1);

    for (size_t t = 0; t < triangles.count(); ++t) {
        const uint32_t number = triangles.pieces[t];
        if (number == NONE || !closed[number]) continue;
        const corner_t *c = triangles[t];
        for (int e = 0; e < 3; ++e) {
            const uint32_t u = triangles.neighbours[t * 3 + e];
            if (u == NONE || runs_from_to(triangles[u], c[e].v, c[(e + 1) % 3].v)) closed[number] = 0;
        }

        piece_t &piece = pieces[number];
        double p[3][3];
        for (int k = 0; k < 3; ++k) {
            const vec3f_t position = model_position(model, c[k].v);
            if (!known[number]) {
                known[number] = 1;
                piece.origin[0] = position.x;
                piece.origin[1] = position.y;
                piece.origin[2] = position.z;
            }
            p[k][0] = position.x - piece.origin[0];
            p[k][1] = position.y - piece.origin[1];
            p[k][2] = position.z - piece.origin[2];
        }
        // 6 times the signed volume of the tetrahedron from the origin to the triangle
        piece.volume += p[0][0] * (p[1][1] * p[2][2] - p[1][2] * p[2][1]) + p[0][1] * (p[1][2] * p[2][0] - p[1][0] * p[2][2]) +
                        p[0][2] * (p[1][0] * p[2][1] - p[1][1] * p[2][0]);
        double edge[2][3];
        for (int axis = 0; axis < 3; ++axis) {
            edge[0][axis] = p[1][axis] - p[0][axis];
            edge[1][axis] = p[2][axis] - p[0][axis];
        }
        const double n[3] = {edge[0][1] * edge[1][2] - edge[0][2] * edge[1][1], edge[0][2] * edge[1][0] - edge[0][0] * edge[1][2],
                             edge[0][0] * edge[1][1] - edge[0][1] * edge[1][0]};
        piece.area += std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    }

    // two sheets back to back enclose nothing but rounding errors, no side of them is the outside
    constexpr double FLATTEST = 1e-5;
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (!(pieces[i].volume > FLATTEST * pieces[i].area * std::sqrt(pieces[i].area))) closed[i] = 0; // nan too
    }
    return closed;
}

/**
 * @brief the lowest and the highest alpha of an image, 255 for both when it is solid all over
 */
struct alpha_range_t {
    uint8_t least = 255, most = 255;
};

alpha_range_t alpha_range(const image_t &image) {
    if (image.pixels.empty()) return {};
    uint32_t least = ~0u, most = 0;
    for (const uint32_t p : image.pixels) {
        least = std::min(least, p);
        most = std::max(most, p);
    }
    return {static_cast<uint8_t>(least >> 24), static_cast<uint8_t>(most >> 24)};
}

// something see-through casts a shadow where it hides at least that much
constexpr float CASTS_SHADOW = 0.5f;

/**
 * @return the alpha from which on a material is solid, 0 = everywhere
 */
float cutoff_of(const material_t &m) {
    return !m.blended && m.alpha_cutoff > 0.0f ? m.alpha_cutoff : 0.0f; // nan is 0
}

/**
 * @brief how much a vertex of a blended material hides of what is behind it, without the texture
 */
float vertex_alpha(const material_t &m, const color_t color) {
    return m.alpha > 0.0f ? std::min(m.alpha, 1.0f) * static_cast<float>(color >> 24) / 255.0f : 0.0f; // nan is 0
}

/**
 * @brief what can be seen through in a model
 */
struct see_through_t {
    std::vector<uint8_t> materials;    // whether each of them can. none = nothing can
    std::vector<alpha_range_t> images; // those of these materials, the others count as solid

    bool operator()(const uint32_t material) const { return material < materials.size() && materials[material] != 0; }
};

/**
 * @brief finds the blended materials with something that isn't solid: their alpha, that of their image or that of a vertex. some
 *        exporters call all of their materials blended
 */
see_through_t find_see_through(const obj_model *model, const material_library_t *library) {
    see_through_t found;
    if (!library || std::none_of(library->materials.begin(), library->materials.end(), [](const material_t &m) { return m.blended; })) return found;

    found.images.resize(library->images.size());
    std::vector<bool> looked(library->images.size(), false);
    const auto image_is_solid = [&](const int image) {
        if (image < 0 || static_cast<size_t>(image) >= library->images.size()) return true;
        const size_t i = static_cast<size_t>(image);
        if (!looked[i]) found.images[i] = alpha_range(library->images[i]);
        looked[i] = true;
        return found.images[i].least == 255;
    };
    for (const material_t &m : library->materials) found.materials.push_back(m.blended && (!image_is_solid(m.image) || !(m.alpha >= 1.0f)));

    for (size_t f = 0; f < model->face_count; ++f) {
        const obj_face &face = model->faces[f];
        if (face.material >= library->materials.size() || found(face.material) || !library->materials[face.material].blended) continue;
        for (size_t k = 0; k < face.count; ++k) {
            if ((model->vertices[face.indexes[k].v].color >> 24) != 0xFF) found.materials[face.material] = 1;
        }
    }
    if (std::find(found.materials.begin(), found.materials.end(), 1) == found.materials.end()) found.materials.clear();
    return found;
}

} // namespace

bool mesh_build(const obj_model *model, const material_library_t *library, const float crease_angle, mesh_t *mesh, animation_t *animation) try {
    *mesh = mesh_t{};
    const size_t position_count = model->vertex_count;

    const see_through_t see_through = find_see_through(model, library);

    // fan triangulate, 3 corners per triangle
    size_t triangle_count = 0;
    for (size_t f = 0; f < model->face_count; ++f) {
        if (model->faces[f].count < 3) continue;
        const size_t count = model->faces[f].count - 2;
        triangle_count += count;
        if (see_through(model->faces[f].material)) mesh->blended_triangles += count;
    }
    triangles_t triangles;
    std::vector<corner_t> &corners = triangles.corners;
    corners.resize(triangle_count * 3);
    triangles.turned.assign(triangle_count, 0);
    std::vector<uint32_t> triangle_materials(triangle_count); // NONE = no material
    {
        const size_t material_count = library ? library->materials.size() : 0;
        corner_t *out = corners.data();
        uint32_t *out_material = triangle_materials.data();
        const auto add_faces = [&](const bool blended) {
            for (size_t f = 0; f < model->face_count; ++f) {
                const obj_face *face = &model->faces[f];
                const uint32_t material = face->material < material_count ? face->material : NONE;
                if (see_through(material) != blended) continue;
                const obj_list_idx *a = &face->indexes[0];
                for (size_t k = 1; k + 1 < face->count; ++k) {
                    const obj_list_idx *b = &face->indexes[k];
                    const obj_list_idx *c = &face->indexes[k + 1];
                    *out++ = {a->v, a->vn, a->vt};
                    *out++ = {b->v, b->vn, b->vt};
                    *out++ = {c->v, c->vn, c->vt};
                    *out_material++ = material;
                }
            }
        };
        add_faces(false);
        if (mesh->blended_triangles > 0) add_faces(true);
    }

    // the images of a material, -1 for none, also for numbers the library has no image for
    const auto known_image = [library](const int image) { return image >= 0 && static_cast<size_t>(image) < library->images.size() ? image : -1; };
    const auto image_of = [&](const uint32_t material) { return material == NONE ? -1 : known_image(library->materials[material].image); };
    const auto normal_map_of = [&](const uint32_t material) { return material == NONE ? -1 : known_image(library->materials[material].normal_image); };
    // whether it has an image of any kind, so it needs texture coordinates
    const auto has_image = [&](const uint32_t material) {
        if (material == NONE) return false;
        const surface_t &surface = library->materials[material].surface;
        return image_of(material) >= 0 || normal_map_of(material) >= 0 || known_image(surface.surface_map) >= 0 || known_image(surface.emissive_map) >= 0;
    };

    // textures only when at least one triangle has one of any kind, otherwise the mesh renders without. tangents only
    // with a normal map
    bool textured = false;
    bool normal_mapped = false;
    for (const uint32_t m : triangle_materials) {
        if (has_image(m)) textured = true;
        if (normal_map_of(m) >= 0) normal_mapped = true;
    }

    const incidence_t inc = build_incidence(corners, position_count);
    triangles.neighbours = find_neighbours(corners, inc);

    // some files mix up the winding, which would break computed normals and back face culling
    mesh->reoriented_triangles = orient_consistently(model, triangles);

    // the length of the cross product is twice the area, so summing these weights neighbours by size
    std::vector<vec3f_t> area_normals(triangle_count);
    mesh->face_normals.resize(triangle_count);

    for (size_t t = 0; t < triangle_count; ++t) {
        const vec3f_t p0 = model_position(model, corners[t * 3 + 0].v);
        const vec3f_t p1 = model_position(model, corners[t * 3 + 1].v);
        const vec3f_t p2 = model_position(model, corners[t * 3 + 2].v);
        area_normals[t] = cross(sub(p1, p0), sub(p2, p0));
        mesh->face_normals[t] = normalized_or_zero(area_normals[t]);
    }

    // one normal per corner: the one from the file, or the sum of the faces around its position that don't bend away
    // from its own face more than the crease angle
    const float cos_crease = std::cos(crease_angle);
    std::vector<vec3f_t> corner_normals(corners.size());
    std::vector<uint8_t> needs_sum(position_count, 0);

    for (size_t i = 0; i < corners.size(); ++i) {
        const corner_t c = corners[i];
        if (c.vn != OBJ_IDX_NONE) {
            const vec3f_t n = normalized_or_zero(model->normals[c.vn]);
            if (dot(n, n) > 0.0f) {
                corner_normals[i] = n;
                mesh->file_normal_corners++;
                continue;
            }
        }
        needs_sum[c.v] = 1;
    }

    // where every face around a position is within the crease angle of every other one, which is most of a smooth
    // surface, all its corners add up the same faces in the same order: that sum gets made once
    std::vector<uint8_t> smooth(position_count, 0);
    std::vector<vec3f_t> smooth_normals(position_count);
    for (size_t v = 0; v < position_count; ++v) {
        if (!needs_sum[v]) continue;
        const uint32_t first = inc.start[v];
        const uint32_t last = inc.start[v + 1];

        // the normals of the faces around, gathered once: every pair gets compared
        constexpr uint32_t MAX_GATHERED = 32;
        if (last - first > MAX_GATHERED) continue;
        vec3f_t around[MAX_GATHERED];
        for (uint32_t k = first; k < last; ++k) around[k - first] = mesh->face_normals[inc.triangles[k]];

        bool all = true;
        for (uint32_t r = 0; r < last - first && all; ++r) {
            for (uint32_t k = r; k < last - first; ++k) {
                if (!(dot(around[r], around[k]) >= cos_crease)) {
                    all = false;
                    break;
                }
            }
        }
        if (!all) continue;

        vec3f_t sum = {0.0f, 0.0f, 0.0f};
        for (uint32_t k = first; k < last; ++k) sum = add(sum, area_normals[inc.triangles[k]]);
        smooth[v] = 1;
        smooth_normals[v] = normalized_or_zero(sum);
    }

    for (size_t i = 0; i < corners.size(); ++i) {
        if (dot(corner_normals[i], corner_normals[i]) > 0.0f) continue; // from the file
        const corner_t c = corners[i];
        const vec3f_t own = mesh->face_normals[i / 3];

        vec3f_t n;
        if (smooth[c.v]) {
            n = smooth_normals[c.v];
        } else {
            vec3f_t sum = {0.0f, 0.0f, 0.0f};
            for (uint32_t k = inc.start[c.v]; k < inc.start[c.v + 1]; ++k) {
                const uint32_t other = inc.triangles[k];
                if (dot(own, mesh->face_normals[other]) >= cos_crease) sum = add(sum, area_normals[other]);
            }
            n = normalized_or_zero(sum);
        }

        if (dot(n, n) == 0.0f) n = own;
        corner_normals[i] = n;
        mesh->computed_normal_corners++;
    }

    turn_to_normals(triangles, corner_normals, area_normals, mesh->face_normals);

    // which sides of the triangles can be seen
    {
        std::vector<uint8_t> closed_pieces = find_closed_pieces(model, triangles);
        const size_t solid_count = triangle_count - mesh->blended_triangles;
        for (size_t t = solid_count; t < triangle_count; ++t) {
            if (triangles.pieces[t] != NONE) closed_pieces[triangles.pieces[t]] = 0;
        }
        mesh->closed = !closed_pieces.empty() && std::all_of(closed_pieces.begin(), closed_pieces.end(), [](const uint8_t c) { return c != 0; });

        // through the holes of a cutout material the inside shows
        std::vector<uint8_t> no_holes = closed_pieces;
        const auto one_sided = [&](const uint32_t material) {
            return material != NONE ? library->materials[material].one_sided : library && library->default_one_sided;
        };
        bool any_one_sided = false;
        for (size_t t = 0; t < triangle_count; ++t) {
            const uint32_t material = triangle_materials[t], piece = triangles.pieces[t];
            any_one_sided |= one_sided(material);
            if (piece != NONE && image_of(material) >= 0 && cutoff_of(library->materials[material]) > 0.0f) no_holes[piece] = 0;
        }

        const bool any = std::find(no_holes.begin(), no_holes.end(), 1) != no_holes.end();
        const bool all = std::find(no_holes.begin(), no_holes.end(), 0) == no_holes.end();
        if (any_one_sided || (any && !all) || solid_count < triangle_count) {
            mesh->triangle_sides.resize(triangle_count);
            for (size_t t = 0; t < triangle_count; ++t) {
                uint8_t sides = 0;
                if (one_sided(triangle_materials[t])) sides |= triangles.turned[t] ? SIDE_NO_FRONT : SIDE_NO_BACK;
                if (triangles.pieces[t] != NONE && no_holes[triangles.pieces[t]]) sides |= SIDE_BACK_HIDDEN;
                if (t >= solid_count) {
                    const material_t &m = library->materials[triangle_materials[t]];
                    float alpha = 0.0f; // that of the corners, all together
                    for (size_t k = 0; k < 3; ++k) alpha += vertex_alpha(m, model->vertices[corners[t * 3 + k].v].color);
                    const int image = image_of(triangle_materials[t]);
                    const float most = image >= 0 ? static_cast<float>(see_through.images[static_cast<size_t>(image)].most) / 255.0f : 1.0f;
                    if (alpha * most < 3.0f * CASTS_SHADOW) sides |= SIDE_NO_SHADOW;
                }
                mesh->triangle_sides[t] = sides;
            }
        }
    }

    // obj has v going up, images are stored from the top row down
    std::vector<vec2f_t> corner_uvs(textured ? corners.size() : 0, vec2f_t{0.0f, 0.0f});
    if (textured) {
        for (size_t i = 0; i < corners.size(); ++i) {
            const uint32_t material = triangle_materials[i / 3];
            if (corners[i].vt == OBJ_IDX_NONE || !has_image(material)) continue;
            const material_t &m = library->materials[material];
            const vec2f_t t = model->texcoords[corners[i].vt];
            corner_uvs[i] = {t.x * m.uv_scale.x + m.uv_offset.x, 1.0f - (t.y * m.uv_scale.y + m.uv_offset.y)};
        }
    }

    // with normal maps: the tangent of every triangle, weighted by its area, and its handedness. a mirrored
    // texture has the other handedness, its vertices can't be shared with the rest
    std::vector<vec3f_t> triangle_tangents(normal_mapped ? triangle_count : 0);
    std::vector<float> handedness(normal_mapped ? triangle_count : 0, 1.0f);
    for (size_t t = 0; t < triangle_tangents.size(); ++t) {
        const vec3f_t p[3] = {model_position(model, corners[t * 3].v), model_position(model, corners[t * 3 + 1].v),
                              model_position(model, corners[t * 3 + 2].v)};
        triangle_tangents[t] = triangle_tangent(p, &corner_uvs[t * 3], mesh->face_normals[t], &handedness[t]);
    }

    // merge corners with the same position, normal, uv, material and handedness, every position keeps a chain of its render vertices
    std::vector<uint32_t> chain_head(position_count, NONE);
    std::vector<uint32_t> chain_next;
    std::vector<uint32_t> sources; // the positions of the model they have, only for animations
    std::vector<uint32_t> vertex_materials;
    std::vector<float> vertex_handedness;

    mesh->indexes.reserve(corners.size());
    mesh->positions.reserve(position_count);
    mesh->normals.reserve(position_count);
    mesh->colors.reserve(position_count);
    chain_next.reserve(position_count);
    vertex_materials.reserve(position_count);
    if (textured) mesh->uvs.reserve(position_count);

    for (size_t i = 0; i < corners.size(); ++i) {
        const corner_t c = corners[i];
        const vec3f_t n = corner_normals[i];
        const uint32_t material = triangle_materials[i / 3];
        const material_t *m = material != NONE ? &library->materials[material] : nullptr;
        const vec2f_t uv = textured ? corner_uvs[i] : vec2f_t{0.0f, 0.0f};
        const float hand = normal_mapped ? handedness[i / 3] : 1.0f;

        uint32_t found = chain_head[c.v];
        while (found != NONE && !(same_bits(mesh->normals[found], n) && vertex_materials[found] == material &&
                                  (!textured || same_bits(mesh->uvs[found], uv)) && (!normal_mapped || vertex_handedness[found] == hand))) {
            found = chain_next[found];
        }

        if (found == NONE) {
            found = static_cast<uint32_t>(mesh->positions.size());
            const vec3f_t diffuse = m ? m->diffuse : vec3f_t{1.0f, 1.0f, 1.0f};
            mesh->positions.push_back(model_position(model, c.v));
            if (animation && !animation->empty()) sources.push_back(c.v);
            mesh->normals.push_back(n);
            mesh->colors.push_back(multiply(color_to_rgb(model->vertices[c.v].color), diffuse));
            if (textured) mesh->uvs.push_back(uv);
            if (mesh->blended_triangles > 0) mesh->alphas.push_back(see_through(material) ? vertex_alpha(*m, model->vertices[c.v].color) : 1.0f);
            vertex_materials.push_back(material);
            if (normal_mapped) vertex_handedness.push_back(hand);
            chain_next.push_back(chain_head[c.v]);
            chain_head[c.v] = found;
        }

        mesh->indexes.push_back(found);
    }

    // where the textures of the materials are in mesh->textures
    struct maps_t {
        uint32_t color = 0;                // the white one
        uint32_t normals = NONE;
        int surface = -1, emissive = -1;   // as in surface_t
    };
    std::vector<maps_t> maps(library ? library->materials.size() : 0);

    if (textured) {
        const std::vector<image_t> &images = library->images;
        size_t texels = 0;
        for (const image_t &image : images) texels += image.pixels.size();
        const unsigned threads = texels < PARALLEL_IMAGE_TEXELS ? 1 : 0;
        mesh->textures.resize(images.size() + 1);
        mesh->textures[0] = texture_white();
        parallel_for(images.size(), threads, [&](const size_t i) { mesh->textures[i + 1] = texture_build(images[i]); });

        // textures[image + 1] is the image's, the way the first material that uses it wants it: with its sampler, and with what its
        // alpha means when it is the color. who wants it in another way gets a copy
        struct use_t {
            texture_sampler_t sampler;
            float alpha_cutoff = 0.0f;
            bool see_through = false;
        };
        const auto put = [](const use_t &use, texture_t *texture) {
            texture->alpha_cutoff = use.alpha_cutoff;
            texture->see_through = use.see_through;
            texture->sampler = use.sampler;
        };
        std::vector<bool> settled(images.size(), false);
        std::map<std::tuple<int, float, bool, texture_wrap_t, texture_wrap_t, bool>, uint32_t> copies;
        const auto texture_for = [&](const int image, const use_t &use) {
            const uint32_t own = static_cast<uint32_t>(image + 1);
            if (!settled[static_cast<size_t>(image)]) {
                settled[static_cast<size_t>(image)] = true;
                put(use, &mesh->textures[own]);
            }
            const texture_t &there = mesh->textures[own];
            if (there.alpha_cutoff == use.alpha_cutoff && there.see_through == use.see_through && there.sampler == use.sampler) return own;
            const auto copy = copies.try_emplace({image, use.alpha_cutoff, use.see_through, use.sampler.wrap_u, use.sampler.wrap_v, use.sampler.blocky},
                                                 static_cast<uint32_t>(mesh->textures.size()));
            if (copy.second) {
                texture_t other = there;
                put(use, &other);
                mesh->textures.push_back(std::move(other));
            }
            return copy.first->second;
        };

        // the materials in the order of their first triangles
        std::vector<uint32_t> used;
        std::vector<bool> seen(maps.size(), false);
        for (const uint32_t m : triangle_materials) {
            if (m == NONE || seen[m]) continue;
            seen[m] = true;
            used.push_back(m);
        }
        for (const uint32_t m : used) {
            if (normal_map_of(m) >= 0) maps[m].normals = texture_for(normal_map_of(m), {library->materials[m].normal_sampler, 0.0f, false});
        }
        for (const uint32_t m : used) {
            const material_t &material = library->materials[m];
            const int image = image_of(m);
            if (image < 0) continue;
            use_t use;
            use.sampler = material.image_sampler;
            if (see_through(m)) {
                use.see_through = see_through.images[static_cast<size_t>(image)].least < 255;
                // with less than that all its triangles have SIDE_NO_SHADOW
                if (use.see_through && material.alpha >= CASTS_SHADOW) use.alpha_cutoff = CASTS_SHADOW / std::min(material.alpha, 1.0f);
            } else {
                use.alpha_cutoff = cutoff_of(material);
            }
            maps[m].color = texture_for(image, use);
        }
        for (const uint32_t m : used) {
            const material_t &material = library->materials[m];
            const auto surface_texture = [&](const int image, const texture_sampler_t &sampler) {
                if (known_image(image) < 0) return -1;
                use_t use;
                use.sampler = sampler;
                // nobody looks at its alpha. but when it is the image of the color as well, the same texels of it can be seen
                if (image == image_of(m)) {
                    const texture_t &color = mesh->textures[maps[m].color];
                    use.alpha_cutoff = color.alpha_cutoff;
                    use.see_through = color.see_through;
                }
                return static_cast<int>(texture_for(image, use));
            };
            maps[m].surface = surface_texture(material.surface.surface_map, material.surface_sampler);
            maps[m].emissive = surface_texture(material.surface.emissive_map, material.emissive_sampler);
        }

        mesh->triangle_textures.resize(triangle_count);
        for (size_t t = 0; t < triangle_count; ++t) mesh->triangle_textures[t] = triangle_materials[t] == NONE ? 0 : maps[triangle_materials[t]].color;
        parallel_for(mesh->textures.size(), threads, [&](const size_t i) {
            texture_t &texture = mesh->textures[i];
            texture_keep_colors(&texture);
            // what fades has no holes that could close
            if (!texture.see_through) texture_keep_coverage(&texture);
        });
    }

    if (normal_mapped) {
        // the flat normal map last, for the triangles without one
        mesh->textures.push_back(texture_flat_normal());
        const uint32_t flat = static_cast<uint32_t>(mesh->textures.size() - 1);
        mesh->triangle_normal_maps.resize(triangle_count);
        for (size_t t = 0; t < triangle_count; ++t) {
            const uint32_t material = triangle_materials[t];
            mesh->triangle_normal_maps[t] = material != NONE && maps[material].normals != NONE ? maps[material].normals : flat;
        }

        // the tangents of the triangles around every vertex, at right angles to its normal
        std::vector<vec3f_t> sums(mesh->positions.size(), vec3f_t{0.0f, 0.0f, 0.0f});
        for (size_t i = 0; i < mesh->indexes.size(); ++i) sums[mesh->indexes[i]] = add(sums[mesh->indexes[i]], triangle_tangents[i / 3]);
        mesh->tangents.resize(mesh->positions.size());
        for (size_t v = 0; v < mesh->positions.size(); ++v) {
            const vec3f_t n = mesh->normals[v];
            vec3f_t t = normalized_or_zero(sub(sums[v], scale(n, dot(n, sums[v]))));
            if (dot(t, t) == 0.0f) t = any_perpendicular(n);
            mesh->tangents[v] = {t.x, t.y, t.z, vertex_handedness[v]};
        }
    }

    // how the triangles reflect light: each of the materials' surfaces once
    {
        std::map<std::array<uint32_t, sizeof(surface_t) / sizeof(uint32_t)>, uint32_t> known; // by the bits of their numbers
        const auto index_of = [&](const uint32_t material) {
            surface_t surface;
            if (material != NONE) {
                surface = library->materials[material].surface;
                surface.surface_map = maps[material].surface;
                surface.emissive_map = maps[material].emissive;
            } else if (library) {
                surface = library->default_surface;
                surface.surface_map = surface.emissive_map = -1; // these triangles have no texture coordinates
            }
            // the bytes behind the last member can be anything
            std::array<uint32_t, sizeof(surface_t) / sizeof(uint32_t)> bits;
            static_assert(sizeof(bits) == offsetof(surface_t, unlit) + sizeof(uint32_t), "all of the surface has to be compared");
            std::memcpy(bits.data(), &surface, offsetof(surface_t, unlit));
            bits.back() = surface.unlit;
            const auto entry = known.try_emplace(bits, static_cast<uint32_t>(mesh->surfaces.size()));
            if (entry.second) mesh->surfaces.push_back(surface);
            return entry.first->second;
        };

        // one more for the triangles without a material
        std::vector<uint32_t> surface_of((library ? library->materials.size() : 0) + 1, NONE);
        mesh->triangle_surfaces.resize(triangle_count);
        for (size_t t = 0; t < triangle_count; ++t) {
            const uint32_t material = triangle_materials[t];
            uint32_t &surface = surface_of[material == NONE ? surface_of.size() - 1 : material];
            if (surface == NONE) surface = index_of(material);
            mesh->triangle_surfaces[t] = surface;
        }
        if (mesh->surfaces.size() <= 1) mesh->triangle_surfaces = {};
        if (mesh->surfaces.empty()) mesh->surfaces.emplace_back();
    }

    mesh->face_colors.resize(triangle_count);
    for (size_t t = 0; t < triangle_count; ++t) {
        const vec3f_t sum = add(add(mesh->colors[mesh->indexes[t * 3]], mesh->colors[mesh->indexes[t * 3 + 1]]),
                                mesh->colors[mesh->indexes[t * 3 + 2]]);
        mesh->face_colors[t] = scale(sum, 1.0f / 3.0f);
    }

    if (!mesh->colors.empty()) {
        mesh->uniform_rgb = mesh->colors[0];
        for (const vec3f_t &c : mesh->colors) {
            if (!same_bits(c, mesh->uniform_rgb)) {
                mesh->uniform_color = false;
                break;
            }
        }
    }

    mesh_sample(mesh);
    if (animation && !animation->empty()) animation_bind(animation, mesh, sources);
    return true;

} catch (const std::bad_alloc &) {
    *mesh = mesh_t{};
    if (animation) *animation = animation_t{};
    return false;
}

void mesh_sample(mesh_t *mesh) {
    mesh->samples.clear();
    const size_t count = mesh->solid_triangles();
    const size_t wanted = std::clamp(count / TRIANGLES_PER_SAMPLE, MIN_SAMPLES, MAX_SAMPLES);
    if (count <= wanted) {
        for (size_t t = 0; t < count; ++t) mesh->samples.push_back({static_cast<uint32_t>(t), 1.0f});
        return;
    }

    // twice the area, 0 for broken triangles
    const auto area_of = [&](const size_t t) {
        const vec3f_t &a = mesh->positions[mesh->indexes[t * 3]], &b = mesh->positions[mesh->indexes[t * 3 + 1]], &c = mesh->positions[mesh->indexes[t * 3 + 2]];
        const double ux = static_cast<double>(b.x) - a.x, uy = static_cast<double>(b.y) - a.y, uz = static_cast<double>(b.z) - a.z;
        const double vx = static_cast<double>(c.x) - a.x, vy = static_cast<double>(c.y) - a.y, vz = static_cast<double>(c.z) - a.z;
        const double x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
        const double area = std::sqrt(x * x + y * y + z * z);
        return area < DBL_MAX ? area : 0.0;
    };
    double total = 0.0;
    for (size_t t = 0; t < count; ++t) total += area_of(t);

    // half of them go by the area and half by the number, so there are enough big triangles and also enough small ones. a triangle
    // with more than one sample's share speaks for itself alone. the others share one for every step, and which of them gets it
    // changes from step to step: every 16th triangle of a ball would always be at the same place of its rings
    const double step = 2.0 / static_cast<double>(wanted);
    double sum = 0.0, place = 0.5, next = 0.5 * step;
    for (size_t t = 0; t < count; ++t) {
        const double share = (total > 0.0 ? area_of(t) / total : 0.0) + 1.0 / static_cast<double>(count);
        if (share >= step) {
            mesh->samples.push_back({static_cast<uint32_t>(t), 1.0f});
            continue;
        }
        sum += share;
        double taken = 0.0;
        for (; sum >= next; ++taken) {
            const double before = place;
            place += 0.6180339887498949; // the golden ratio spreads them best
            place -= std::floor(place);
            next += (1.0 + place - before) * step;
        }
        if (taken > 0.0) mesh->samples.push_back({static_cast<uint32_t>(t), static_cast<float>(taken * step / share)});
    }
}

bool mesh_load_obj(const char *path, mesh_t *mesh, std::vector<std::string> *warnings, std::string *error) {
    std::string unused_error;
    std::string &reason = error ? *error : unused_error;
    std::vector<std::string> unused_warnings;

    obj_model model{};
    if (!obj_load(path, &model)) {
        reason = model.error;
        obj_free(&model);
        return false;
    }

    material_library_t library;
    const bool built = materials_load(path, &model, &library, warnings ? warnings : &unused_warnings) &&
                       mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, mesh);
    obj_free(&model);
    if (!built) reason = "out of memory while loading the model";
    return built;
}

bool is_gltf_path(const char *path) {
    const size_t length = std::strlen(path);
    const auto ends_with = [path, length](const char *suffix) {
        const size_t n = std::strlen(suffix);
        return length >= n && strcasecmp(path + length - n, suffix) == 0;
    };
    return ends_with(".gltf") || ends_with(".glb");
}

bool mesh_load(const char *path, mesh_t *mesh, std::vector<std::string> *warnings, std::string *error, animation_t *animation) {
    if (animation) *animation = animation_t{};
    if (!is_gltf_path(path)) return mesh_load_obj(path, mesh, warnings, error);

    std::string unused_error;
    std::string &reason = error ? *error : unused_error;
    std::vector<std::string> unused_warnings;

    obj_model model{};
    material_library_t library;
    if (!gltf_load(path, &model, &library, warnings ? warnings : &unused_warnings, &reason, animation)) {
        obj_free(&model);
        return false;
    }
    const bool built = mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, mesh, animation);
    obj_free(&model);
    if (!built) reason = "out of memory while loading the model";
    return built;
}

} // namespace openrast
