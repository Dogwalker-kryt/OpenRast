/**
 * @file
 * @brief mtl parsing, finding texture files also when their case or slashes differ, loading the images
 */

#include "material.hpp"
#include "c_numbers.hpp"
#include "image_jobs.hpp"
#include "normal_map.hpp"
#include "surface_map.hpp"
#include <dirent.h>
#include <sys/stat.h>
#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <map>
#include <memory>
#include <new>
#include <set>
#include <sstream>
#include <strings.h>
#include <tuple>
#include <utility>

namespace openrast {

namespace {

std::vector<std::string> split_blank(const std::string &line) {
    std::vector<std::string> tokens;
    std::istringstream stream(line);
    std::string token;
    while (stream >> token) tokens.push_back(token);
    return tokens;
}

bool parse_float(const std::string &token, float *out) {
    if (token.empty()) return false;
    char *end = nullptr;
    errno = 0;
    const float value = std::strtof(token.c_str(), &end);
    if (end != token.c_str() + token.size() || errno != 0) return false;
    *out = value;
    return true;
}

/**
 * @brief the numbers after a keyword, Kd r g b for example
 * @return false when there are fewer or one of them isn't a number
 */
template <size_t N>
bool parse_numbers(const std::vector<std::string> &tokens, float (&out)[N]) {
    if (tokens.size() < N + 1) return false;
    for (size_t i = 0; i < N; ++i) {
        if (!parse_float(tokens[i + 1], &out[i])) return false;
    }
    return true;
}

/**
 * @brief map_Kd [options] file and the like: takes the -s, -o, -clamp, -imfchan and -bm options, skips the others with their
 *        arguments. whatever is left is the file name, it can contain blanks
 * @param bump_multiplier when not null, gets -bm, 1 without one
 */
mtl_map_t parse_map(const std::vector<std::string> &tokens, float *bump_multiplier = nullptr) {
    mtl_map_t map;
    if (bump_multiplier) *bump_multiplier = 1.0f;
    size_t i = 1;
    while (i < tokens.size() && tokens[i].size() > 1 && tokens[i][0] == '-' && !std::isdigit(static_cast<unsigned char>(tokens[i][1])) && tokens[i][1] != '.') {
        const std::string &option = tokens[i++];

        // up to 3 numbers follow the option (-o u v w, -s u v w, -mm base gain, -bm mult, ...)
        float numbers[3] = {0.0f, 0.0f, 0.0f};
        int count = 0;
        if (option == "-blendu" || option == "-blendv" || option == "-clamp" || option == "-cc" || option == "-imfchan" ||
            option == "-type" || option == "-texres") {
            if (option == "-imfchan" && i < tokens.size() && tokens[i].size() == 1) map.channel = tokens[i][0];
            if (option == "-clamp" && i < tokens.size()) map.clamp = tokens[i] == "on";
            if (i < tokens.size()) ++i; // one word argument
            continue;
        }
        while (count < 3 && i < tokens.size() && parse_float(tokens[i], &numbers[count])) {
            ++count;
            ++i;
        }

        if (option == "-s" && count >= 1) map.uv_scale = {numbers[0], count >= 2 ? numbers[1] : 1.0f};
        if (option == "-o" && count >= 1) map.uv_offset = {numbers[0], count >= 2 ? numbers[1] : 0.0f};
        if (option == "-bm" && count >= 1 && bump_multiplier) *bump_multiplier = numbers[0];
    }

    for (; i < tokens.size(); ++i) {
        if (!map.file.empty()) map.file += ' ';
        map.file += tokens[i];
    }
    for (char &c : map.file) {
        if (c == '\\') c = '/';
    }
    return map;
}

/**
 * @brief the statements that together say how shiny a material is and how much shows through it, -1 for those it doesn't have
 */
struct shine_t {
    float exponent = -1.0f;  // Ns
    float roughness = -1.0f; // Pr
    float metallic = -1.0f;  // Pm
    float ambient = -1.0f;   // Ka, the average
    float highlight = -1.0f; // Ks, the brightest channel
    int illumination = -1;   // illum
    float dissolve = -1.0f;     // d
    float transparency = -1.0f; // Tr
};

float share(const float v) {
    return v > 0.0f ? std::min(v, 1.0f) : 0.0f; // nan is 0
}

/**
 * @brief how rough and how metallic a material is and how much it hides, see mtl_material_t
 * @param from_blender its file was written by Blender 3 or later, with the exporter that says its version in the first line
 */
void put_shine(const shine_t &shine, const bool from_blender, mtl_material_t *material) {
    if (shine.roughness >= 0.0f) {
        material->roughness = share(shine.roughness);
    } else if (shine.highlight == 0.0f || shine.illumination == 0 || shine.illumination == 1) {
        material->roughness = 1.0f;
    } else if (shine.exponent >= 0.0f) {
        material->roughness = from_blender ? 1.0f - std::sqrt(share(shine.exponent / 1000.0f)) : std::pow(2.0f / (shine.exponent + 2.0f), 0.25f);
    }

    if (shine.metallic >= 0.0f) {
        material->metallic = share(shine.metallic);
    } else if (from_blender && (shine.illumination == 3 || shine.illumination == 6)) {
        material->metallic = share(shine.ambient);
    }

    if (shine.dissolve >= 0.0f) {
        material->alpha = share(shine.dissolve);
    } else if (shine.transparency < 1.0f) {
        material->alpha = 1.0f - share(shine.transparency);
    }
}

/**
 * @brief the light a material gives off, linear, from the color of its Ke statement
 * @note up to 1 it is a color of the screen like Kd, brighter ones only make sense as light
 */
vec3f_t emissive_light(const vec3f_t color) {
    const auto light = [](const float c) {
        if (!(c > 0.0f)) return 0.0f;
        return c <= 0.04045f ? c / 12.92f : c < 1.0f ? std::pow((c + 0.055f) / 1.055f, 2.4f) : std::min(c, 1e6f);
    };
    return {light(color.x), light(color.y), light(color.z)};
}

bool is_file(const std::string &path) {
    struct stat info;
    return !path.empty() && stat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode);
}

std::string directory_of(const std::string &path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
}

std::string file_name_of(const std::string &path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

bool same_transform(const mtl_map_t &a, const mtl_map_t &b) {
    return a.uv_scale.x == b.uv_scale.x && a.uv_scale.y == b.uv_scale.y && a.uv_offset.x == b.uv_offset.x && a.uv_offset.y == b.uv_offset.y;
}

/**
 * @brief the channel of a roughness or metallic map: the one -imfchan names. without it the image is gray, any channel will
 *        do, or it has both of them in different channels
 * @param packed where it is then, as glTF has it: 8 (green) for roughness, 0 (blue) for metallic
 */
image_channel_t map_channel(const image_t &image, const char channel, const int packed) {
    switch (channel) {
        case 'r': return {&image, 16};
        case 'g': return {&image, 8};
        case 'b': return {&image, 0};
        case 'm': return {&image, 24};
        default: return {&image, packed};
    }
}

/**
 * @brief puts a channel of mask into the alpha of color, nearest texel where the sizes differ
 * @param channel -imfchan of map_d: r, g or b, m for the alpha, l for the brightness. anything else picks the alpha
 *        of a mask that has one and the brightness of one that doesn't
 */
void put_alpha(image_t *color, const image_t &mask, char channel) {
    if (channel != 'r' && channel != 'g' && channel != 'b' && channel != 'm' && channel != 'l') {
        const bool see_through = std::any_of(mask.pixels.begin(), mask.pixels.end(), [](const uint32_t p) { return (p >> 24) != 0xFF; });
        channel = see_through ? 'm' : 'l';
    }
    // the one of from texels that is below the middle of texel i, of to texels that cover the same image
    const auto nearest = [](const uint32_t i, const uint32_t from, const uint32_t to) {
        return static_cast<uint32_t>((uint64_t{i} * 2 + 1) * from / (uint64_t{to} * 2));
    };
    std::vector<uint32_t> columns(color->width);
    for (uint32_t x = 0; x < color->width; ++x) columns[x] = nearest(x, mask.width, color->width);
    for (uint32_t y = 0; y < color->height; ++y) {
        const uint32_t *row = &mask.pixels[static_cast<size_t>(nearest(y, mask.height, color->height)) * mask.width];
        uint32_t *out = &color->pixels[static_cast<size_t>(y) * color->width];
        for (uint32_t x = 0; x < color->width; ++x) {
            const uint32_t p = row[columns[x]];
            const uint32_t r = (p >> 16) & 0xFF, g = (p >> 8) & 0xFF, b = p & 0xFF;
            const uint32_t alpha = channel == 'r' ? r : channel == 'g' ? g : channel == 'b' ? b : channel == 'm' ? p >> 24
                                                                                                  : (r * 299 + g * 587 + b * 114 + 500) / 1000;
            out[x] = (out[x] & 0x00FFFFFFu) | (alpha << 24);
        }
    }
}

/**
 * @brief a file next to base_directory, as written or with only its file name (for absolute windows paths)
 */
std::string locate(const std::string &base_directory, const std::string &name) {
    if (name.empty()) return {};
    const bool absolute = name[0] == '/';
    std::string found = find_file(absolute ? name : base_directory + name);
    if (found.empty() && name.find('/') != std::string::npos) found = find_file(base_directory + file_name_of(name));
    return found;
}

} // namespace

std::vector<mtl_material_t> mtl_parse(const std::string &text) {
    const c_numbers_t c_numbers;
    std::vector<mtl_material_t> materials;
    std::vector<shine_t> shines; // of the materials
    std::istringstream stream(text);
    std::string line;

    // "# Blender 4.2.0 MTL File: 'scene.blend'". older exporters have no version there, and wrote Ns in other ways
    constexpr char BLENDER[] = "# Blender ";
    const bool from_blender = text.compare(0, sizeof(BLENDER) - 1, BLENDER) == 0 && text.size() > sizeof(BLENDER) - 1 &&
                              std::isdigit(static_cast<unsigned char>(text[sizeof(BLENDER) - 1]));

    while (std::getline(stream, line)) {
        const size_t comment = line.find('#');
        if (comment != std::string::npos) line.resize(comment);
        const std::vector<std::string> tokens = split_blank(line);
        if (tokens.empty()) continue;

        const std::string &keyword = tokens[0];
        if (keyword == "newmtl") {
            mtl_material_t material;
            // names can contain blanks, take everything after the keyword
            const size_t start = line.find_first_not_of(" \t", line.find("newmtl") + 6);
            const size_t end = line.find_last_not_of(" \t\r");
            if (start != std::string::npos && end != std::string::npos && end >= start) material.name = line.substr(start, end - start + 1);
            materials.push_back(material);
            shines.emplace_back();
            continue;
        }
        if (materials.empty()) continue;

        mtl_material_t &material = materials.back();
        shine_t &shine = shines.back();
        float number[1];
        float rgb[3];
        if (keyword == "Kd") {
            if (parse_numbers(tokens, rgb)) material.diffuse = {rgb[0], rgb[1], rgb[2]};
        } else if (keyword == "Ka") {
            if (parse_numbers(tokens, rgb)) shine.ambient = (rgb[0] + rgb[1] + rgb[2]) / 3.0f;
        } else if (keyword == "Ks") {
            if (parse_numbers(tokens, rgb)) shine.highlight = std::max({rgb[0], rgb[1], rgb[2]});
        } else if (keyword == "Ke") {
            if (parse_numbers(tokens, rgb)) material.emissive = {rgb[0], rgb[1], rgb[2]};
        } else if (keyword == "Ns") {
            if (parse_numbers(tokens, number)) shine.exponent = number[0];
        } else if (keyword == "Pr") {
            if (parse_numbers(tokens, number)) shine.roughness = number[0];
        } else if (keyword == "Pm") {
            if (parse_numbers(tokens, number)) shine.metallic = number[0];
        } else if (keyword == "illum") {
            if (parse_numbers(tokens, number)) shine.illumination = number[0] >= 0.0f && number[0] <= 10.0f ? static_cast<int>(number[0]) : -1;
        } else if (keyword == "d") {
            if (parse_numbers(tokens, number)) shine.dissolve = number[0];
        } else if (keyword == "Tr") {
            if (parse_numbers(tokens, number)) shine.transparency = number[0];
        } else if (keyword == "map_Kd") {
            material.diffuse_map = parse_map(tokens);
        } else if (strcasecmp(keyword.c_str(), "map_Bump") == 0 || strcasecmp(keyword.c_str(), "bump") == 0 || keyword == "norm") {
            // an explicit normal map (norm) wins over a bump map that may hold heights
            const bool normal_map = keyword == "norm";
            if (material.bump_is_normal_map && !normal_map) continue;
            material.bump_map = parse_map(tokens, &material.bump_multiplier);
            material.bump_is_normal_map = normal_map;
        } else if (keyword == "map_d") {
            material.alpha_map = parse_map(tokens);
        } else if (keyword == "map_Pr") {
            material.roughness_map = parse_map(tokens);
        } else if (keyword == "map_Pm") {
            material.metallic_map = parse_map(tokens);
        } else if (keyword == "map_Ke") {
            material.emissive_map = parse_map(tokens);
        }
    }

    for (size_t i = 0; i < materials.size(); ++i) {
        mtl_material_t &material = materials[i];
        put_shine(shines[i], from_blender, &material);
        // black times a map would be a lot of trouble for nothing: files without a Ke mean the colors of the map
        const vec3f_t e = material.emissive;
        if (!material.emissive_map.file.empty() && !(e.x > 0.0f) && !(e.y > 0.0f) && !(e.z > 0.0f)) material.emissive = {1.0f, 1.0f, 1.0f};
    }
    return materials;
}

std::string find_file(const std::string &path) {
    if (path.empty()) return {};
    if (is_file(path)) return path;

    // walk the path one part at a time, when a part doesn't exist look for one that only differs in case
    std::string resolved = path[0] == '/' ? "/" : "";
    size_t start = path[0] == '/' ? 1 : 0;
    while (start <= path.size()) {
        size_t end = path.find('/', start);
        if (end == std::string::npos) end = path.size();
        const std::string part = path.substr(start, end - start);
        start = end + 1;
        if (part.empty() || part == ".") continue;

        std::string candidate = resolved + part;
        struct stat info;
        if (part != ".." && stat(candidate.c_str(), &info) != 0) {
            DIR *dir = opendir(resolved.empty() ? "." : resolved.c_str());
            if (!dir) return {};
            bool found = false;
            while (const dirent *entry = readdir(dir)) {
                if (strcasecmp(entry->d_name, part.c_str()) == 0) {
                    candidate = resolved + entry->d_name;
                    found = true;
                    break;
                }
            }
            closedir(dir);
            if (!found) return {};
        }
        resolved = candidate;
        if (end < path.size()) resolved += '/';
    }

    return is_file(resolved) ? resolved : std::string();
}

bool read_file(const std::string &path, std::vector<uint8_t> *bytes) {
    bytes->clear();
    // stdio rather than a stream: a stream throws from its buffer when reading fails, a directory for example
    struct closer_t {
        void operator()(FILE *file) const { std::fclose(file); }
    };
    const std::unique_ptr<FILE, closer_t> file(std::fopen(path.c_str(), "rb"));
    if (!file) return false;
    uint8_t chunk[1 << 16];
    size_t n;
    while ((n = std::fread(chunk, 1, sizeof(chunk), file.get())) > 0) bytes->insert(bytes->end(), chunk, chunk + n);
    return !std::ferror(file.get());
}

bool materials_load(const char *obj_path, const obj_model *model, material_library_t *library,
                    std::vector<std::string> *warnings) try {
    *library = material_library_t{};
    library->materials.resize(model->material_name_count);
    if (model->material_name_count == 0) return true;

    const std::string obj_directory = directory_of(obj_path);

    // every mtllib, a line with several file names gets split when there is no file with the whole line as name
    struct parsed_t {
        mtl_material_t material;
        std::string directory; // texture names are relative to the mtl file
    };
    std::vector<parsed_t> parsed;

    for (size_t i = 0; i < model->material_lib_count; ++i) {
        const std::string argument = model->material_libs[i];
        std::vector<std::string> names = {argument};
        if (locate(obj_directory, argument).empty()) names = split_blank(argument);

        for (const std::string &name : names) {
            const std::string path = locate(obj_directory, name);
            std::vector<uint8_t> bytes;
            if (path.empty() || !read_file(path, &bytes)) {
                warnings->push_back("material library " + name + " not found");
                continue;
            }
            for (const mtl_material_t &m : mtl_parse(std::string(bytes.begin(), bytes.end()))) parsed.push_back({m, directory_of(path)});
        }
    }

    // what the materials of the model say, and where the files of their maps are
    struct description_t {
        const mtl_material_t *mtl = nullptr; // null when no mtllib has the material
        std::string diffuse, alpha, bump, roughness, metallic, emissive; // empty when there is no such file
    };
    std::vector<description_t> descriptions(model->material_name_count);
    struct file_t {
        image_t image;
        std::string error;
        bool ok = false;
    };
    std::map<std::string, file_t> files; // by path
    for (size_t i = 0; i < model->material_name_count; ++i) {
        const auto found = std::find_if(parsed.begin(), parsed.end(), [&](const parsed_t &p) { return p.material.name == model->material_names[i]; });
        if (found == parsed.end()) continue;
        const auto path_of = [&](const mtl_map_t &map) {
            std::string path = locate(found->directory, map.file);
            if (!path.empty()) files.try_emplace(path);
            return path;
        };
        const mtl_material_t &mtl = found->material;
        descriptions[i] = {&mtl, path_of(mtl.diffuse_map), path_of(mtl.alpha_map), path_of(mtl.bump_map), path_of(mtl.roughness_map), path_of(mtl.metallic_map),
                           path_of(mtl.emissive_map)};
    }

    // each of them once, side by side
    std::vector<std::pair<const std::string, file_t> *> to_decode;
    to_decode.reserve(files.size());
    for (auto &file : files) to_decode.push_back(&file);
    parallel_for(to_decode.size(), 0, [&](const size_t i) {
        file_t &file = to_decode[i]->second;
        file.ok = image_load(to_decode[i]->first.c_str(), &file.image, &file.error);
    });

    // which files the images in the library are made from, how and with which numbers, to make each once
    enum recipe_t { PLAIN, NORMAL_MAP, CUTOUT, SURFACE };
    std::map<std::tuple<recipe_t, std::string, std::string, char, char, uint32_t>, int> made;
    image_jobs_t jobs(library);

    std::set<std::string> broken; // a broken file gets its warning only once
    for (size_t i = 0; i < model->material_name_count; ++i) {
        const char *name = model->material_names[i];
        const description_t &d = descriptions[i];
        if (!d.mtl) {
            warnings->push_back(std::string("material ") + name + " is not defined in any mtllib, it gets white");
            continue;
        }

        material_t &material = library->materials[i];
        const mtl_material_t &mtl = *d.mtl;
        material.diffuse = mtl.diffuse;
        material.alpha = mtl.alpha;
        material.blended = mtl.alpha < 1.0f;
        if (mtl.alpha == 0.0f) warnings->push_back(std::string("material ") + name + " is see-through all over (d 0), nothing can be seen of it");

        // the -s and -o of the first map a material has count for all of them
        const mtl_map_t *first = nullptr;
        const char *first_name = nullptr;
        const auto use = [&](const mtl_map_t &map, const char *kind, const char *statement) {
            if (map.file.empty()) return false;
            if (!first) {
                first = &map;
                first_name = statement;
                material.uv_scale = map.uv_scale;
                material.uv_offset = map.uv_offset;
            } else if (!same_transform(map, *first)) {
                warnings->push_back(std::string("the ") + kind + " of material " + name + " has other -s or -o options than its " + first_name +
                                    ", it uses those of " + first_name);
            }
            return true;
        };
        // the image in the file of a map, null and a warning when there is none
        const auto image_of = [&](const mtl_map_t &map, const std::string &path, const char *kind) -> image_t * {
            if (path.empty()) {
                warnings->push_back(std::string(kind) + " " + map.file + " of material " + name + " not found");
                return nullptr;
            }
            file_t &file = files.at(path);
            if (file.ok) return &file.image;
            const std::string why = std::string(kind) + " " + path + ": " + file.error;
            if (broken.insert(why).second) warnings->push_back(why);
            return nullptr;
        };
        // the index of an image in the library. add_job gets the index of a new one
        const auto index_for = [&](const recipe_t recipe, const std::string &path, const std::string &second_path, const char channel, const char second_channel,
                                   const float number, const auto &add_job) {
            uint32_t bits;
            std::memcpy(&bits, &number, sizeof(bits));
            const auto entry = made.try_emplace({recipe, path, second_path, channel, second_channel, bits}, 0);
            if (entry.second) {
                entry.first->second = jobs.reserve(path.empty() ? second_path : path);
                add_job(static_cast<size_t>(entry.first->second));
            }
            return entry.first->second;
        };
        const auto plain_image = [&](const std::string &path, image_t *image) {
            return index_for(PLAIN, path, "", 0, 0, 0.0f, [&](const size_t index) { jobs.add_move(static_cast<int>(index), image); });
        };
        const auto sampler_of = [](const mtl_map_t &map) {
            texture_sampler_t sampler;
            if (map.clamp) sampler.wrap_u = sampler.wrap_v = WRAP_CLAMP;
            return sampler;
        };

        // the texture: map_Kd, for a cutout with the alpha of map_d, which also makes one on its own (white)
        const bool textured = use(mtl.diffuse_map, "texture", "map_Kd");
        const bool cutout = use(mtl.alpha_map, "alpha map", "map_d");
        image_t *color = textured ? image_of(mtl.diffuse_map, d.diffuse, "texture") : nullptr;
        const image_t *mask = cutout ? image_of(mtl.alpha_map, d.alpha, "alpha map") : nullptr;
        material.image_sampler = sampler_of(textured ? mtl.diffuse_map : mtl.alpha_map);
        if (mask && (color || !textured)) {
            const char channel = mtl.alpha_map.channel;
            material.image = index_for(CUTOUT, d.diffuse, d.alpha, channel, 0, 0.0f, [&](const size_t index) {
                jobs.add([index, color, mask, channel](std::vector<image_t> &images) {
                    image_t &image = images[index];
                    image = color ? *color : image_t{mask->width, mask->height, std::vector<uint32_t>(mask->pixels.size(), 0xFFFFFFFFu)};
                    put_alpha(&image, *mask, channel);
                });
            });
            if (!material.blended) material.alpha_cutoff = 0.5f;
        } else if (color) {
            material.image = plain_image(d.diffuse, color);
        }

        if (use(mtl.bump_map, "bump map", "bump map")) {
            if (const image_t *image = image_of(mtl.bump_map, d.bump, "bump map")) {
                const float multiplier = mtl.bump_multiplier;
                const bool normals = mtl.bump_is_normal_map, repeats = !mtl.bump_map.clamp;
                material.normal_sampler = sampler_of(mtl.bump_map);
                material.normal_image = index_for(NORMAL_MAP, d.bump, "", normals, repeats, multiplier, [&](const size_t index) {
                    jobs.add([index, image, normals, repeats, multiplier](std::vector<image_t> &images) {
                        images[index] = !normals && image_is_gray(*image) ? normal_map_from_heights(*image, multiplier, repeats)
                                                                         : normal_map_from_normals(*image, multiplier);
                    });
                });
            }
        }

        // how it reflects light, a map takes the place of its number
        surface_t &surface = material.surface;
        surface.roughness = mtl.roughness;
        surface.metallic = mtl.metallic;
        surface.emissive = emissive_light(mtl.emissive);
        const bool rough_map = use(mtl.roughness_map, "roughness map", "map_Pr");
        const bool metal_map = use(mtl.metallic_map, "metallic map", "map_Pm");
        const image_t *rough = rough_map ? image_of(mtl.roughness_map, d.roughness, "roughness map") : nullptr;
        const bool same_file = rough_map && metal_map && !d.metallic.empty() && d.metallic == d.roughness;
        const image_t *metal = same_file ? rough : metal_map ? image_of(mtl.metallic_map, d.metallic, "metallic map") : nullptr;
        if (rough || metal) {
            const image_channel_t roughness = rough ? map_channel(*rough, mtl.roughness_map.channel, 8) : image_channel_t{};
            const image_channel_t metallic = metal ? map_channel(*metal, mtl.metallic_map.channel, 0) : image_channel_t{};
            surface.surface_map = index_for(SURFACE, rough ? d.roughness : "", metal ? d.metallic : "", static_cast<char>(roughness.shift),
                                            static_cast<char>(metallic.shift), 0.0f, [&](const size_t index) {
                jobs.add([index, roughness, metallic](std::vector<image_t> &images) { images[index] = surface_map_build({}, 0.0f, roughness, metallic); });
            });
            material.surface_sampler = sampler_of(rough ? mtl.roughness_map : mtl.metallic_map);
            if (rough) surface.roughness = 1.0f;
            if (metal) surface.metallic = 1.0f;
        }
        if (use(mtl.emissive_map, "emissive map", "map_Ke")) {
            image_t *image = image_of(mtl.emissive_map, d.emissive, "emissive map");
            material.emissive_sampler = sampler_of(mtl.emissive_map);
            // without its map a material would shine all over
            if (image) surface.emissive_map = plain_image(d.emissive, image);
            else surface.emissive = {0.0f, 0.0f, 0.0f};
        }
    }

    size_t texels = 0;
    for (const auto &file : files) texels += file.second.image.pixels.size();
    jobs.run(texels);
    return true;

} catch (const std::bad_alloc &) {
    *library = material_library_t{};
    return false;
}

} // namespace openrast
