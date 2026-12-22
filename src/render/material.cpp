/**
 * @file
 * @brief mtl parsing, finding texture files also when their case or slashes differ, loading the images
 */

#include "material.hpp"
#include "c_numbers.hpp"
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
#include <memory>
#include <new>
#include <sstream>
#include <strings.h>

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
 * @brief map_Kd [options] file and the like: takes the -s, -o, -imfchan and -bm options, skips the others with their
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
 * @brief the statements that say how shiny a material is, -1 for those it doesn't have
 */
struct shine_t {
    float exponent = -1.0f;  // Ns
    float roughness = -1.0f; // Pr
    float metallic = -1.0f;  // Pm
    float ambient = -1.0f;   // Ka, the average
    float highlight = -1.0f; // Ks, the brightest channel
    int illumination = -1;   // illum
};

/**
 * @brief how rough and how metallic a material is, see mtl_material_t
 * @param from_blender its file was written by Blender 3 or later, with the exporter that says its version in the first line
 */
void put_shine(const shine_t &shine, const bool from_blender, mtl_material_t *material) {
    const auto share = [](const float v) { return v > 0.0f ? std::min(v, 1.0f) : 0.0f; };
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
    for (uint32_t y = 0; y < color->height; ++y) {
        const uint64_t my = (uint64_t{y} * 2 + 1) * mask.height / (uint64_t{color->height} * 2);
        for (uint32_t x = 0; x < color->width; ++x) {
            const uint64_t mx = (uint64_t{x} * 2 + 1) * mask.width / (uint64_t{color->width} * 2);
            const uint32_t p = mask.pixels[static_cast<size_t>(my * mask.width + mx)];
            const uint32_t r = (p >> 16) & 0xFF, g = (p >> 8) & 0xFF, b = p & 0xFF;
            const uint32_t alpha = channel == 'r' ? r : channel == 'g' ? g : channel == 'b' ? b : channel == 'm' ? p >> 24
                                                                                                  : (r * 299 + g * 587 + b * 114 + 500) / 1000;
            uint32_t &out = color->pixels[static_cast<size_t>(y) * color->width + x];
            out = (out & 0x00FFFFFFu) | (alpha << 24);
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

    // every image once: textures by path, normal maps by path, kind and multiplier
    struct loaded_t {
        std::string path;
        bool normal_map;
        bool forced_normal_map;
        float multiplier;
        int image;
    };
    std::vector<loaded_t> loaded;

    // the index in library->images of the file, as a texture or turned into a normal map, -1 when it can't be read
    const auto load_texture = [&](const std::string &directory, const std::string &file, const char *material_name, const bool normal_map,
                                  const bool forced_normal_map, const float multiplier) {
        const std::string path = locate(directory, file);
        if (path.empty()) {
            warnings->push_back(std::string(normal_map ? "bump map " : "texture ") + file + " of material " + material_name + " not found");
            return -1;
        }
        for (const loaded_t &l : loaded) {
            if (l.path == path && l.normal_map == normal_map &&
                (!normal_map || (l.forced_normal_map == forced_normal_map && std::memcmp(&l.multiplier, &multiplier, sizeof(float)) == 0))) {
                return l.image;
            }
        }

        image_t image;
        std::string error;
        int index = -1;
        if (!image_load(path.c_str(), &image, &error)) {
            warnings->push_back(std::string(normal_map ? "bump map " : "texture ") + path + ": " + error);
        } else {
            if (normal_map) {
                image = !forced_normal_map && image_is_gray(image) ? normal_map_from_heights(image, multiplier)
                                                                   : normal_map_from_normals(image, multiplier);
            }
            index = static_cast<int>(library->images.size());
            library->images.push_back(std::move(image));
            library->image_paths.push_back(path);
        }
        // a broken file gets its warning only once too
        loaded.push_back({path, normal_map, forced_normal_map, multiplier, index});
        return index;
    };

    // roughness and metallic maps, each combination once
    struct surface_maps_t {
        std::string roughness_path;
        std::string metallic_path;
        char roughness_channel;
        char metallic_channel;
        int image;
        bool has_roughness; // the file could be read
        bool has_metallic;
    };
    std::vector<surface_maps_t> surface_maps;

    // puts them into one image in library->images
    const auto load_surface_map = [&](const std::string &directory, const mtl_material_t &mtl, const char *material_name) -> surface_maps_t {
        const auto locate_map = [&](const mtl_map_t &map, const char *kind) {
            const std::string path = locate(directory, map.file);
            if (path.empty() && !map.file.empty()) warnings->push_back(std::string(kind) + " map " + map.file + " of material " + material_name + " not found");
            return path;
        };
        surface_maps_t maps = {locate_map(mtl.roughness_map, "roughness"), locate_map(mtl.metallic_map, "metallic"), mtl.roughness_map.channel,
                               mtl.metallic_map.channel, -1, false, false};
        for (const surface_maps_t &m : surface_maps) {
            if (m.roughness_path == maps.roughness_path && m.metallic_path == maps.metallic_path && m.roughness_channel == maps.roughness_channel &&
                m.metallic_channel == maps.metallic_channel) {
                return m;
            }
        }

        image_t images[2];
        const auto load_map = [&](const std::string &path, const char *kind, image_t *image) {
            std::string error;
            if (path.empty()) return false;
            if (image_load(path.c_str(), image, &error)) return true;
            warnings->push_back(std::string(kind) + " map " + path + ": " + error);
            return false;
        };
        const bool same_file = maps.roughness_path == maps.metallic_path;
        maps.has_roughness = load_map(maps.roughness_path, "roughness", &images[0]);
        maps.has_metallic = same_file ? maps.has_roughness : load_map(maps.metallic_path, "metallic", &images[1]);
        if (maps.has_roughness || maps.has_metallic) {
            const image_t &metallic = images[same_file ? 0 : 1];
            maps.image = static_cast<int>(library->images.size());
            library->images.push_back(surface_map_build({}, 0.0f, maps.has_roughness ? map_channel(images[0], maps.roughness_channel, 8) : image_channel_t{},
                                                        maps.has_metallic ? map_channel(metallic, maps.metallic_channel, 0) : image_channel_t{}));
            library->image_paths.push_back(maps.has_roughness ? maps.roughness_path : maps.metallic_path);
        }
        surface_maps.push_back(maps);
        return maps;
    };

    // cutout textures, each combination once: the color of map_Kd (white without one) and the alpha of map_d
    struct cutout_t {
        std::string color_path;
        std::string alpha_path;
        char channel;
        int image;
    };
    std::vector<cutout_t> cutouts;

    // the index in library->images, -1 when a file is missing or broken: then the material gets its plain texture
    const auto cutout_texture = [&](const std::string &directory, const std::string &color_file, const std::string &alpha_file,
                                    const char channel, const char *material_name) {
        const std::string alpha_path = locate(directory, alpha_file);
        if (alpha_path.empty()) {
            warnings->push_back("alpha map " + alpha_file + " of material " + material_name + " not found");
            return -1;
        }
        // a missing map_Kd gets its warning from load_texture()
        const std::string color_path = color_file.empty() ? std::string() : locate(directory, color_file);
        if (!color_file.empty() && color_path.empty()) return -1;
        for (const cutout_t &c : cutouts) {
            if (c.color_path == color_path && c.alpha_path == alpha_path && c.channel == channel) return c.image;
        }

        image_t mask;
        image_t color;
        std::string error;
        int index = -1;
        if (!image_load(alpha_path.c_str(), &mask, &error)) {
            warnings->push_back("alpha map " + alpha_path + ": " + error);
        } else if (color_path.empty() || image_load(color_path.c_str(), &color, &error)) {
            if (color_path.empty()) {
                color.width = mask.width;
                color.height = mask.height;
                color.pixels.assign(mask.pixels.size(), 0xFFFFFFFFu);
            }
            put_alpha(&color, mask, channel);
            index = static_cast<int>(library->images.size());
            library->images.push_back(std::move(color));
            library->image_paths.push_back(color_path.empty() ? alpha_path : color_path);
        }
        cutouts.push_back({color_path, alpha_path, channel, index});
        return index;
    };

    for (size_t i = 0; i < model->material_name_count; ++i) {
        const char *name = model->material_names[i];
        const parsed_t *source = nullptr;
        for (const parsed_t &p : parsed) {
            if (p.material.name == name) {
                source = &p;
                break;
            }
        }
        if (!source) {
            warnings->push_back(std::string("material ") + name + " is not defined in any mtllib, it gets white");
            continue;
        }

        material_t &material = library->materials[i];
        const mtl_material_t &mtl = source->material;
        material.diffuse = mtl.diffuse;

        // the -s and -o of the first map a material has count for all of them
        const mtl_map_t *first = nullptr;
        const char *first_name = nullptr;
        const auto use = [&](const mtl_map_t &map, const char *map_name, const char *statement) {
            if (map.file.empty()) return false;
            if (!first) {
                first = &map;
                first_name = statement;
                material.uv_scale = map.uv_scale;
                material.uv_offset = map.uv_offset;
            } else if (!same_transform(map, *first)) {
                warnings->push_back(std::string("the ") + map_name + " of material " + name + " has other -s or -o options than its " + first_name +
                                    ", it uses those of " + first_name);
            }
            return true;
        };

        // the texture: map_Kd, for a cutout with the alpha of map_d, which also makes one on its own (white)
        const bool textured = use(mtl.diffuse_map, "texture", "map_Kd");
        if (use(mtl.alpha_map, "alpha map", "map_d")) {
            const int image = cutout_texture(source->directory, mtl.diffuse_map.file, mtl.alpha_map.file, mtl.alpha_map.channel, name);
            if (image >= 0) {
                material.image = image;
                material.alpha_cutoff = 0.5f;
            }
        }
        if (textured && material.image < 0) material.image = load_texture(source->directory, mtl.diffuse_map.file, name, false, false, 1.0f);

        if (use(mtl.bump_map, "bump map", "bump map")) {
            material.normal_image = load_texture(source->directory, mtl.bump_map.file, name, true, mtl.bump_is_normal_map, mtl.bump_multiplier);
        }

        // how it reflects light, a map takes the place of its number
        surface_t &surface = material.surface;
        surface.roughness = mtl.roughness;
        surface.metallic = mtl.metallic;
        surface.emissive = emissive_light(mtl.emissive);
        const bool rough_map = use(mtl.roughness_map, "roughness map", "map_Pr");
        const bool metal_map = use(mtl.metallic_map, "metallic map", "map_Pm");
        if (rough_map || metal_map) {
            const surface_maps_t maps = load_surface_map(source->directory, mtl, name);
            surface.surface_map = maps.image;
            if (maps.has_roughness) surface.roughness = 1.0f;
            if (maps.has_metallic) surface.metallic = 1.0f;
        }
        if (use(mtl.emissive_map, "emissive map", "map_Ke")) {
            surface.emissive_map = load_texture(source->directory, mtl.emissive_map.file, name, false, false, 1.0f);
            // without its map a material would shine all over
            if (surface.emissive_map < 0) surface.emissive = {0.0f, 0.0f, 0.0f};
        }
    }

    return true;

} catch (const std::bad_alloc &) {
    *library = material_library_t{};
    return false;
}

} // namespace openrast
