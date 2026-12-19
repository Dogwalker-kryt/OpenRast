/**
 * @file
 * @brief mtl parsing, finding texture files also when their case or slashes differ, loading the images
 */

#include "material.hpp"
#include "c_numbers.hpp"
#include "normal_map.hpp"
#include <dirent.h>
#include <sys/stat.h>
#include <cerrno>
#include <cctype>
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
 * @brief what a texture statement of an mtl file says
 */
struct texture_statement_t {
    std::string file;
    vec2f_t scale = {1.0f, 1.0f};
    vec2f_t offset = {0.0f, 0.0f};
    float bump_multiplier = 1.0f;
};

/**
 * @brief map_Kd [options] file and the like: takes the -s, -o and -bm options, skips the others with their
 *        arguments. whatever is left is the file name, it can contain blanks
 */
texture_statement_t parse_texture_statement(const std::vector<std::string> &tokens) {
    texture_statement_t statement;
    size_t i = 1;
    while (i < tokens.size() && tokens[i].size() > 1 && tokens[i][0] == '-' && !std::isdigit(static_cast<unsigned char>(tokens[i][1])) && tokens[i][1] != '.') {
        const std::string &option = tokens[i++];

        // up to 3 numbers follow the option (-o u v w, -s u v w, -mm base gain, -bm mult, ...)
        float numbers[3] = {0.0f, 0.0f, 0.0f};
        int count = 0;
        if (option == "-blendu" || option == "-blendv" || option == "-clamp" || option == "-cc" || option == "-imfchan" ||
            option == "-type" || option == "-texres") {
            if (i < tokens.size()) ++i; // one word argument
            continue;
        }
        while (count < 3 && i < tokens.size() && parse_float(tokens[i], &numbers[count])) {
            ++count;
            ++i;
        }

        if (option == "-s" && count >= 1) statement.scale = {numbers[0], count >= 2 ? numbers[1] : 1.0f};
        if (option == "-o" && count >= 1) statement.offset = {numbers[0], count >= 2 ? numbers[1] : 0.0f};
        if (option == "-bm" && count >= 1) statement.bump_multiplier = numbers[0];
    }

    std::string name;
    for (; i < tokens.size(); ++i) {
        if (!name.empty()) name += ' ';
        name += tokens[i];
    }
    for (char &c : name) {
        if (c == '\\') c = '/';
    }
    statement.file = name;
    return statement;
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

bool same_transform(const vec2f_t a, const vec2f_t b) {
    return a.x == b.x && a.y == b.y;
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
    std::istringstream stream(text);
    std::string line;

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
            continue;
        }
        if (materials.empty()) continue;

        mtl_material_t &material = materials.back();
        if (keyword == "Kd" && tokens.size() >= 4) {
            float rgb[3];
            if (parse_float(tokens[1], &rgb[0]) && parse_float(tokens[2], &rgb[1]) && parse_float(tokens[3], &rgb[2])) {
                material.diffuse = {rgb[0], rgb[1], rgb[2]};
            }
        } else if (keyword == "map_Kd") {
            const texture_statement_t statement = parse_texture_statement(tokens);
            material.diffuse_map = statement.file;
            material.uv_scale = statement.scale;
            material.uv_offset = statement.offset;
        } else if (strcasecmp(keyword.c_str(), "map_Bump") == 0 || strcasecmp(keyword.c_str(), "bump") == 0 || keyword == "norm") {
            // an explicit normal map (norm) wins over a bump map that may hold heights
            const bool normal_map = keyword == "norm";
            if (material.bump_is_normal_map && !normal_map) continue;
            const texture_statement_t statement = parse_texture_statement(tokens);
            material.bump_map = statement.file;
            material.bump_is_normal_map = normal_map;
            material.bump_multiplier = statement.bump_multiplier;
            material.bump_uv_scale = statement.scale;
            material.bump_uv_offset = statement.offset;
        }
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
        material.uv_scale = mtl.uv_scale;
        material.uv_offset = mtl.uv_offset;
        if (!mtl.diffuse_map.empty()) material.image = load_texture(source->directory, mtl.diffuse_map, name, false, false, 1.0f);

        if (mtl.bump_map.empty()) continue;
        if (mtl.diffuse_map.empty()) {
            material.uv_scale = mtl.bump_uv_scale;
            material.uv_offset = mtl.bump_uv_offset;
        } else if (!same_transform(mtl.uv_scale, mtl.bump_uv_scale) || !same_transform(mtl.uv_offset, mtl.bump_uv_offset)) {
            warnings->push_back(std::string("the bump map of material ") + name + " has other -s or -o options than its map_Kd, it uses those of map_Kd");
        }
        material.normal_image = load_texture(source->directory, mtl.bump_map, name, true, mtl.bump_is_normal_map, mtl.bump_multiplier);
    }

    return true;

} catch (const std::bad_alloc &) {
    *library = material_library_t{};
    return false;
}

} // namespace openrast
