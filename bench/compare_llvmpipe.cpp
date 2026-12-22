// Compares OpenRast with Mesa's llvmpipe, a JIT compiled, multithreaded CPU implementation of OpenGL.
// Both get the same mesh, matrices, light and shader math (OpenGL 3.3 core through EGL, no window needed),
// the same buffers (8 bit color, 32 bit float depth) and the same textures with the same mip levels.
//
//   compare_llvmpipe bench <openrast|llvmpipe> <model> <width> <height> [options]
//       renders the frames of one camera turn like -bench and prints one line of frame time stats
//   compare_llvmpipe check <model> <width> <height> [options]
//       renders one frame with both and fails when the images differ more than rounding and edge pixels can explain
//
//   options: -frames <n> (100)  -threads <n> (0 = one per cpu core)  -shade <smooth|normals>  -zoom <f> (1, < 1 is closer)
//            -ppm <prefix>  writes <prefix>openrast.ppm, <prefix>llvmpipe.ppm and, for check, <prefix>diff.ppm
//
// -threads 1 runs llvmpipe with LP_NUM_THREADS=0, so it does everything on the calling thread like OpenRast does.
#define GL_GLEXT_PROTOTYPES 1
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>

#include "rasterizer/openrast_rasterizer.hpp"
#include "application.hpp"
#include "render/shading.hpp"
#include "render/thread_pool.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t WARMUP_FRAMES = 5;
constexpr float TWO_PI = 6.28318530718f;

// check fails above these. all three are measured over the pixels at least one of them drew, the empty background
// would hide a difference. the test models stay below 0.3 (textures pick slightly different mip levels), 0.05 % and 0.05 %
constexpr double CHECK_MAX_MEAN_DIFF = 1.0;     // average difference per channel, of 255
constexpr double CHECK_MAX_BAD_PIXELS = 0.5;    // % of pixels with a channel more than 16 apart
constexpr double CHECK_MAX_COVERAGE_DIFF = 0.5; // % of pixels only one of them drew

struct options_t {
    const char *model = nullptr;
    uint64_t width = 0;
    uint64_t height = 0;
    uint32_t frames = 100;
    unsigned threads = 0;
    shade_mode_t shade = SHADE_SMOOTH;
    culling_t culling = CULLING_OFF;
    float zoom = 1.0f;
    const char *ppm_prefix = nullptr;
};

bool write_ppm(const std::string &path, const std::vector<uint32_t> &argb, const uint64_t width, const uint64_t height) {
    FILE *file = fopen(path.c_str(), "wb");
    if (!file) return false;
    fprintf(file, "P6\n%lu %lu\n255\n", width, height);
    std::vector<uint8_t> rgb(argb.size() * 3);
    for (size_t i = 0; i < argb.size(); ++i) {
        rgb[i * 3 + 0] = static_cast<uint8_t>(argb[i] >> 16);
        rgb[i * 3 + 1] = static_cast<uint8_t>(argb[i] >> 8);
        rgb[i * 3 + 2] = static_cast<uint8_t>(argb[i]);
    }
    const bool ok = fwrite(rgb.data(), 1, rgb.size(), file) == rgb.size();
    return fclose(file) == 0 && ok;
}

// ---------------------------------------------------------------------------------------------- llvmpipe

// the same math as light8_t::terms() with phong_shader_t, textured_shader_t and normal_shader_t
const char *VERTEX_SHADER = R"(
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_color;
layout(location = 3) in vec2 a_uv;
uniform mat4 u_mvp;
uniform mat3 u_normal_matrix;
out vec3 v_normal;
#if VERTEX_COLOR
out vec3 v_color;
#endif
#if TEXTURED
out vec2 v_uv;
#endif
void main() {
    gl_Position = u_mvp * vec4(a_position, 1.0);
    v_normal = u_normal_matrix * a_normal;
#if VERTEX_COLOR
    v_color = a_color;
#endif
#if TEXTURED
    v_uv = a_uv;
#endif
}
)";

const char *FRAGMENT_SHADER = R"(
in vec3 v_normal;
#if VERTEX_COLOR
in vec3 v_color;
#endif
#if TEXTURED
in vec2 v_uv;
uniform sampler2D u_texture;
#endif
uniform vec3 u_light;
uniform vec3 u_half;
uniform vec3 u_terms; // ambient, diffuse, specular
uniform vec3 u_base;
out vec4 o_color;
void main() {
    // two sided lighting: the back side gets the flipped normal
    vec3 n = normalize(v_normal) * (gl_FrontFacing ? 1.0 : -1.0);
#if NORMALS
    o_color = vec4(n * 0.5 + 0.5, 1.0);
#else
    float n_dot_l = max(dot(n, u_light), 0.0);
    float h = max(dot(n, u_half), 0.0);
    h *= h; h *= h; h *= h; h *= h; h *= h; // ^32
    float intensity = u_terms.x + u_terms.y * n_dot_l;
    float highlight = u_terms.z * h;
#if VERTEX_COLOR
    vec3 base = v_color;
#else
    vec3 base = u_base;
#endif
#if TEXTURED
    base *= texture(u_texture, v_uv).rgb;
#endif
    o_color = vec4(clamp(base * intensity + highlight, 0.0, 1.0), 1.0);
#endif
}
)";

struct draw_range_t {
    GLuint texture;
    size_t first; // triangles
    size_t count;
};

struct llvmpipe_t {
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLContext context = EGL_NO_CONTEXT;
    GLuint program = 0;
    GLint mvp_location = -1;
    GLint normal_matrix_location = -1;
    std::vector<draw_range_t> ranges; // triangles grouped by texture, one draw call each
    std::string renderer;
    std::string version;
};

bool compile_shader(const GLuint program, const GLenum type, const std::string &source) {
    const GLuint shader = glCreateShader(type);
    const char *text = source.c_str();
    glShaderSource(shader, 1, &text, nullptr);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char info[4096];
        glGetShaderInfoLog(shader, sizeof info, nullptr, info);
        fprintf(stderr, "shader does not compile: %s\n", info);
        return false;
    }
    glAttachShader(program, shader);
    glDeleteShader(shader);
    return true;
}

/**
 * @brief the display of Mesa's software device. the plain surfaceless display can belong to a hardware driver, with
 *        NVIDIA's installed EGL picks that one, so it's only the fallback for a Mesa that doesn't list the device
 */
EGLDisplay software_display(const PFNEGLGETPLATFORMDISPLAYEXTPROC get_platform_display) {
    const auto query_devices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(eglGetProcAddress("eglQueryDevicesEXT"));
    const auto query_device_string = reinterpret_cast<PFNEGLQUERYDEVICESTRINGEXTPROC>(eglGetProcAddress("eglQueryDeviceStringEXT"));
    EGLDeviceEXT devices[32];
    EGLint count = 0;
    if (query_devices && query_device_string && query_devices(32, devices, &count)) {
        for (EGLint i = 0; i < count; ++i) {
            const char *extensions = query_device_string(devices[i], EGL_EXTENSIONS);
            if (extensions && strstr(extensions, "EGL_MESA_device_software")) {
                return get_platform_display(EGL_PLATFORM_DEVICE_EXT, devices[i], nullptr);
            }
        }
    }
    return get_platform_display(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
}

/**
 * @brief creates a surfaceless OpenGL 3.3 core context on llvmpipe
 * @param threads llvmpipe's render threads, 0 = it renders on the calling thread
 */
bool llvmpipe_init(llvmpipe_t *gl, const unsigned threads) {
    // read when the driver loads, so before eglInitialize()
    setenv("LP_NUM_THREADS", std::to_string(threads).c_str(), 1);
    setenv("GALLIUM_DRIVER", "llvmpipe", 1);

    const auto get_platform_display = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
    if (!get_platform_display) {
        fprintf(stderr, "EGL has no eglGetPlatformDisplayEXT, is Mesa's EGL installed?\n");
        return false;
    }
    gl->display = software_display(get_platform_display);
    EGLint major = 0, minor = 0;
    if (gl->display == EGL_NO_DISPLAY || !eglInitialize(gl->display, &major, &minor)) {
        fprintf(stderr, "no EGL display without a window, is Mesa's EGL installed (libegl-mesa0)?\n");
        return false;
    }
    if (!eglBindAPI(EGL_OPENGL_API)) return false;

    const EGLint attributes[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE
    };
    gl->context = eglCreateContext(gl->display, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attributes);
    if (gl->context == EGL_NO_CONTEXT || !eglMakeCurrent(gl->display, EGL_NO_SURFACE, EGL_NO_SURFACE, gl->context)) {
        fprintf(stderr, "could not create an OpenGL 3.3 core context\n");
        return false;
    }

    gl->renderer = reinterpret_cast<const char *>(glGetString(GL_RENDERER));
    gl->version = reinterpret_cast<const char *>(glGetString(GL_VERSION));
    if (gl->renderer.find("llvmpipe") == std::string::npos) {
        fprintf(stderr, "the OpenGL driver is %s, not llvmpipe\n", gl->renderer.c_str());
        return false;
    }
    return true;
}

void llvmpipe_destroy(llvmpipe_t *gl) {
    if (gl->display == EGL_NO_DISPLAY) return;
    eglMakeCurrent(gl->display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (gl->context != EGL_NO_CONTEXT) eglDestroyContext(gl->display, gl->context);
    eglTerminate(gl->display);
}

/**
 * @brief uploads the mesh and its textures, builds the shader and an offscreen framebuffer like OpenRast's
 */
bool llvmpipe_setup(llvmpipe_t *gl, const application_t &state) {
    const mesh_t &mesh = state.mesh;
    const bool normals = state.settings.shade == SHADE_NORMALS;
    const bool textured = mesh.textured() && !normals;
    const bool vertex_color = !mesh.uniform_color && !normals;

    const std::string defines = std::string("#version 330 core\n") +
                                "#define TEXTURED " + (textured ? "1" : "0") + "\n" +
                                "#define VERTEX_COLOR " + (vertex_color ? "1" : "0") + "\n" +
                                "#define NORMALS " + (normals ? "1" : "0") + "\n";

    gl->program = glCreateProgram();
    if (!compile_shader(gl->program, GL_VERTEX_SHADER, defines + VERTEX_SHADER) ||
        !compile_shader(gl->program, GL_FRAGMENT_SHADER, defines + FRAGMENT_SHADER)) {
        return false;
    }
    glLinkProgram(gl->program);
    GLint linked = 0;
    glGetProgramiv(gl->program, GL_LINK_STATUS, &linked);
    if (!linked) {
        fprintf(stderr, "shader program does not link\n");
        return false;
    }
    glUseProgram(gl->program);

    gl->mvp_location = glGetUniformLocation(gl->program, "u_mvp");
    gl->normal_matrix_location = glGetUniformLocation(gl->program, "u_normal_matrix");
    // the default lighting: one white light that moves with the camera
    const frame_lights_t lights = lights_in_view(lighting_t{}, mat4f_identity());
    const view_light_t &light = lights.lights[0];
    glUniform3f(glGetUniformLocation(gl->program, "u_light"), light.direction.x, light.direction.y, light.direction.z);
    glUniform3f(glGetUniformLocation(gl->program, "u_half"), light.half.x, light.half.y, light.half.z);
    glUniform3f(glGetUniformLocation(gl->program, "u_terms"), lights.ambient.x, light.diffuse.x, light.specular.x);
    glUniform3f(glGetUniformLocation(gl->program, "u_base"), mesh.uniform_rgb.x, mesh.uniform_rgb.y, mesh.uniform_rgb.z);
    glUniform1i(glGetUniformLocation(gl->program, "u_texture"), 0);

    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    static_assert(sizeof(vec3f_t) == 3 * sizeof(float) && sizeof(vec2f_t) == 2 * sizeof(float), "tightly packed vectors");
    const auto attribute = [](const GLuint index, const void *data, const size_t bytes, const GLint components) {
        GLuint buffer = 0;
        glGenBuffers(1, &buffer);
        glBindBuffer(GL_ARRAY_BUFFER, buffer);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(bytes), data, GL_STATIC_DRAW);
        glVertexAttribPointer(index, components, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray(index);
    };
    attribute(0, mesh.positions.data(), mesh.positions.size() * sizeof(vec3f_t), 3);
    attribute(1, mesh.normals.data(), mesh.normals.size() * sizeof(vec3f_t), 3);
    if (vertex_color) attribute(2, mesh.colors.data(), mesh.colors.size() * sizeof(vec3f_t), 3);
    if (textured) attribute(3, mesh.uvs.data(), mesh.uvs.size() * sizeof(vec2f_t), 2);

    std::vector<uint32_t> indexes;
    if (textured) {
        // sorted by texture, so every texture is one draw call. the depth test makes the order irrelevant
        indexes.reserve(mesh.indexes.size());
        for (size_t t = 0; t < mesh.textures.size(); ++t) {
            const texture_t &texture = mesh.textures[t];
            GLuint name = 0;
            glGenTextures(1, &name);
            glBindTexture(GL_TEXTURE_2D, name);
            // OpenRast's own mip levels, so both filter the same texels. ARGB in a uint32_t is BGRA in memory
            for (int level = 0; level < texture.levels; ++level) {
                glTexImage2D(GL_TEXTURE_2D, level, GL_RGBA8, texture.level_width[level], texture.level_height[level], 0,
                             GL_BGRA, GL_UNSIGNED_BYTE, texture.texels.data() + texture.level_offset[level]);
            }
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, texture.levels - 1);
            const GLint min_filter = state.settings.filter == FILTER_TRILINEAR ? GL_LINEAR_MIPMAP_LINEAR
                                   : state.settings.filter == FILTER_BILINEAR ? GL_LINEAR : GL_NEAREST;
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, min_filter);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, state.settings.filter == FILTER_NEAREST ? GL_NEAREST : GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);

            const size_t first = indexes.size() / 3;
            for (size_t triangle = 0; triangle < mesh.triangle_count(); ++triangle) {
                if (mesh.triangle_textures[triangle] != t) continue;
                indexes.insert(indexes.end(), mesh.indexes.begin() + triangle * 3, mesh.indexes.begin() + triangle * 3 + 3);
            }
            if (indexes.size() / 3 > first) gl->ranges.push_back({name, first, indexes.size() / 3 - first});
        }
    } else {
        indexes = mesh.indexes;
        gl->ranges.push_back({0, 0, mesh.triangle_count()});
    }
    GLuint index_buffer = 0;
    glGenBuffers(1, &index_buffer);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffer);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(indexes.size() * sizeof(uint32_t)), indexes.data(), GL_STATIC_DRAW);

    const auto width = static_cast<GLsizei>(state.width);
    const auto height = static_cast<GLsizei>(state.height);
    GLuint color = 0, depth = 0, framebuffer = 0;
    glGenRenderbuffers(1, &color);
    glBindRenderbuffer(GL_RENDERBUFFER, color);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, width, height);
    glGenRenderbuffers(1, &depth);
    glBindRenderbuffer(GL_RENDERBUFFER, depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT32F, width, height);
    glGenFramebuffers(1, &framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "offscreen framebuffer is incomplete\n");
        return false;
    }

    glViewport(0, 0, width, height);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    if (state.settings.culling == CULLING_ON) glEnable(GL_CULL_FACE);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClearDepth(1.0);
    glFinish();
    return glGetError() == GL_NO_ERROR;
}

/**
 * @brief clears and draws one frame and waits until it is done
 */
void llvmpipe_frame(const llvmpipe_t &gl, const application_t &state) {
    // the same matrices renderer_t::render_mesh() builds
    const float aspect = static_cast<float>(state.width) / static_cast<float>(state.height);
    const mat4f_t model_view = mat4f_mul(camera_view(&state.camera), state.model_matrix);
    const mat4f_t mvp = mat4f_mul(camera_projection(&state.camera, aspect), model_view);
    const float scale = std::sqrt(model_view.m[0][0] * model_view.m[0][0] + model_view.m[1][0] * model_view.m[1][0] +
                                  model_view.m[2][0] * model_view.m[2][0]);
    float normal_matrix[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) normal_matrix[r * 3 + c] = model_view.m[r][c] / scale;
    }

    // OpenRast's matrices are row major
    glUniformMatrix4fv(gl.mvp_location, 1, GL_TRUE, &mvp.m[0][0]);
    glUniformMatrix3fv(gl.normal_matrix_location, 1, GL_TRUE, normal_matrix);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    for (const draw_range_t &range : gl.ranges) {
        if (range.texture) glBindTexture(GL_TEXTURE_2D, range.texture);
        glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(range.count * 3), GL_UNSIGNED_INT,
                       reinterpret_cast<const void *>(range.first * 3 * sizeof(uint32_t)));
    }
    glFinish();
}

/**
 * @brief the frame as ARGB rows from top to bottom, like OpenRast's framebuffer
 */
std::vector<uint32_t> llvmpipe_read(const application_t &state) {
    const size_t width = state.width;
    const size_t height = state.height;
    std::vector<uint32_t> bottom_up(width * height);
    glReadPixels(0, 0, static_cast<GLsizei>(width), static_cast<GLsizei>(height), GL_BGRA, GL_UNSIGNED_BYTE, bottom_up.data());
    std::vector<uint32_t> pixels(width * height);
    for (size_t y = 0; y < height; ++y) {
        memcpy(&pixels[y * width], &bottom_up[(height - 1 - y) * width], width * sizeof(uint32_t));
    }
    return pixels;
}

// ---------------------------------------------------------------------------------------------- OpenRast

void openrast_setup(application_t *state, const unsigned threads) {
    state->frame_buffer_ = openrast::create_FB2(state->width, state->height);
    state->depth_buffer = openrast::create_DB(state->width, state->height);
    state->renderer = std::make_unique<renderer_t>(threads);
}

std::vector<uint32_t> openrast_read(const application_t &state) {
    const uint32_t *buffer = state.frame_buffer_->buffer;
    return std::vector<uint32_t>(buffer, buffer + state.width * state.height);
}

// ---------------------------------------------------------------------------------------------- modes

const char *model_name(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

const char *shade_name(const shade_mode_t shade) {
    return shade == SHADE_NORMALS ? "normals" : "smooth";
}

/**
 * @brief the frame loop of run_benchmark(): warmup, then one full camera turn, one frame at a time
 */
template <typename Frame>
std::vector<double> time_camera_turn(application_t *state, const uint32_t frames, Frame frame) {
    const float start_yaw = state->camera.yaw;
    for (uint32_t i = 0; i < WARMUP_FRAMES; ++i) frame();

    std::vector<double> times(frames);
    for (uint32_t i = 0; i < frames; ++i) {
        state->camera.yaw = start_yaw + TWO_PI * static_cast<float>(i) / static_cast<float>(frames);
        const auto start = std::chrono::steady_clock::now();
        frame();
        times[i] = elapsed_ms(start);
    }

    state->camera.yaw = start_yaw;
    return times;
}

int run_bench(application_t *state, const options_t &options, const bool use_llvmpipe) {
    // 0 means the same for both: one thread per physical core, what openrast picks by itself
    const unsigned threads = options.threads ? options.threads : thread_pool_t::physical_cores();
    llvmpipe_t gl;
    std::vector<double> times;
    std::vector<uint32_t> pixels;
    double readback_ms = 0.0;

    if (use_llvmpipe) {
        if (!llvmpipe_init(&gl, threads == 1 ? 0 : threads) || !llvmpipe_setup(&gl, *state)) return 1;
        times = time_camera_turn(state, options.frames, [&] { llvmpipe_frame(gl, *state); });
        llvmpipe_frame(gl, *state);
        const auto start = std::chrono::steady_clock::now();
        pixels = llvmpipe_read(*state);
        readback_ms = elapsed_ms(start);
    } else {
        openrast_setup(state, threads);
        times = time_camera_turn(state, options.frames, [&] { rasterize_frame(state); });
        rasterize_frame(state);
        pixels = openrast_read(*state);
    }

    if (options.ppm_prefix) {
        write_ppm(std::string(options.ppm_prefix) + (use_llvmpipe ? "llvmpipe.ppm" : "openrast.ppm"), pixels, state->width, state->height);
    }

    double total = 0.0;
    for (const double t : times) total += t;
    std::sort(times.begin(), times.end());

    // readback_ms is not part of the frame times: OpenRast draws straight into memory the caller can read
    printf("RESULT engine=%s threads=%u model=%s size=%lux%lu shade=%s zoom=%.2f triangles=%zu frames=%u "
           "avg_ms=%.3f median_ms=%.3f min_ms=%.3f max_ms=%.3f readback_ms=%.3f gl_renderer=\"%s\" gl_version=\"%s\"\n",
           use_llvmpipe ? "llvmpipe" : "openrast", threads, model_name(options.model), state->width, state->height,
           shade_name(state->settings.shade), options.zoom, state->mesh.triangle_count(), options.frames,
           total / times.size(), times[times.size() / 2], times.front(), times.back(), readback_ms,
           gl.renderer.c_str(), gl.version.c_str());

    llvmpipe_destroy(&gl);
    return 0;
}

int run_check(application_t *state, const options_t &options) {
    llvmpipe_t gl;
    if (!llvmpipe_init(&gl, 0) || !llvmpipe_setup(&gl, *state)) return 1;
    llvmpipe_frame(gl, *state);
    const std::vector<uint32_t> reference = llvmpipe_read(*state);

    openrast_setup(state, options.threads);
    rasterize_frame(state);
    const std::vector<uint32_t> pixels = openrast_read(*state);

    double diff_sum = 0.0;
    size_t bad = 0, only_one = 0, drawn_by_any = 0;
    std::vector<uint32_t> diff_image(pixels.size());
    for (size_t i = 0; i < pixels.size(); ++i) {
        const bool drawn = (pixels[i] & 0xFFFFFF) != 0;
        const bool drawn_reference = (reference[i] & 0xFFFFFF) != 0;
        if (!drawn && !drawn_reference) {
            diff_image[i] = 0xFF000000u;
            continue;
        }

        int max_diff = 0;
        for (int shift = 0; shift < 24; shift += 8) {
            const int d = std::abs(static_cast<int>((pixels[i] >> shift) & 0xFF) - static_cast<int>((reference[i] >> shift) & 0xFF));
            diff_sum += d;
            max_diff = std::max(max_diff, d);
        }
        drawn_by_any += 1;
        bad += max_diff > 16;
        only_one += drawn != drawn_reference;
        const uint32_t gray = static_cast<uint32_t>(std::min(max_diff * 8, 255));
        diff_image[i] = 0xFF000000u | gray << 16 | gray << 8 | gray;
    }

    const double n = static_cast<double>(std::max<size_t>(drawn_by_any, 1));
    const double mean_diff = diff_sum / (n * 3.0);
    const double bad_percent = 100.0 * static_cast<double>(bad) / n;
    const double only_one_percent = 100.0 * static_cast<double>(only_one) / n;
    const bool pass = drawn_by_any > 0 && mean_diff <= CHECK_MAX_MEAN_DIFF && bad_percent <= CHECK_MAX_BAD_PIXELS &&
                      only_one_percent <= CHECK_MAX_COVERAGE_DIFF;

    // percentages of the drawn pixels
    printf("CHECK %s model=%s size=%lux%lu shade=%s zoom=%.2f drawn=%.1f%%_of_the_image mean_diff=%.3f "
           "off_by_more_than_16=%.3f%% drawn_by_only_one=%.3f%% (limits %.1f, %.1f%%, %.1f%%) gl_renderer=\"%s\"\n",
           pass ? "pass" : "FAIL", model_name(options.model), state->width, state->height, shade_name(state->settings.shade),
           options.zoom, 100.0 * static_cast<double>(drawn_by_any) / static_cast<double>(pixels.size()), mean_diff, bad_percent,
           only_one_percent, CHECK_MAX_MEAN_DIFF, CHECK_MAX_BAD_PIXELS, CHECK_MAX_COVERAGE_DIFF, gl.renderer.c_str());

    if (options.ppm_prefix) {
        const std::string prefix = options.ppm_prefix;
        write_ppm(prefix + "openrast.ppm", pixels, state->width, state->height);
        write_ppm(prefix + "llvmpipe.ppm", reference, state->width, state->height);
        write_ppm(prefix + "diff.ppm", diff_image, state->width, state->height); // differences times 8
    }

    llvmpipe_destroy(&gl);
    return pass ? 0 : 1;
}

void usage() {
    fprintf(stderr,
            "usage: compare_llvmpipe bench <openrast|llvmpipe> <model> <width> <height> [options]\n"
            "       compare_llvmpipe check <model> <width> <height> [options]\n"
            "options: -frames <n> (100)  -threads <n> (0 = one per cpu core)  -shade <smooth|normals>\n"
            "         -cull <off|on> (off)  -zoom <f> (1, smaller is closer)  -ppm <prefix>\n");
}

bool parse_options(const int argc, char **argv, int first, options_t *options) {
    for (int i = first; i < argc; i += 2) {
        if (i + 1 >= argc) return false;
        const char *name = argv[i];
        const char *value = argv[i + 1];
        if (strcmp(name, "-frames") == 0) {
            options->frames = static_cast<uint32_t>(strtoul(value, nullptr, 10));
            if (options->frames == 0) return false;
        } else if (strcmp(name, "-threads") == 0) {
            options->threads = static_cast<unsigned>(strtoul(value, nullptr, 10));
        } else if (strcmp(name, "-shade") == 0) {
            if (strcmp(value, "smooth") == 0) options->shade = SHADE_SMOOTH;
            else if (strcmp(value, "normals") == 0) options->shade = SHADE_NORMALS;
            else return false; // flat needs per triangle data a plain OpenGL draw doesn't have
        } else if (strcmp(name, "-cull") == 0) {
            // not auto: OpenGL has nothing that knows which back faces can't be seen
            if (!culling_parse(value, &options->culling) || options->culling == CULLING_AUTO) return false;
        } else if (strcmp(name, "-zoom") == 0) {
            options->zoom = strtof(value, nullptr);
            if (!(options->zoom > 0.0f)) return false;
        } else if (strcmp(name, "-ppm") == 0) {
            options->ppm_prefix = value;
        } else {
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    const bool bench = argc >= 6 && strcmp(argv[1], "bench") == 0;
    const bool check = argc >= 5 && strcmp(argv[1], "check") == 0;
    if (!bench && !check) {
        usage();
        return 2;
    }

    bool use_llvmpipe = false;
    if (bench) {
        use_llvmpipe = strcmp(argv[2], "llvmpipe") == 0;
        if (!use_llvmpipe && strcmp(argv[2], "openrast") != 0) {
            usage();
            return 2;
        }
    }

    const int at = bench ? 3 : 2; // where <model> is
    options_t options;
    options.model = argv[at];
    options.width = strtoull(argv[at + 1], nullptr, 10);
    options.height = strtoull(argv[at + 2], nullptr, 10);
    if (options.width == 0 || options.height == 0 || options.width > 16384 || options.height > 16384 ||
        !parse_options(argc, argv, at + 3, &options)) {
        usage();
        return 2;
    }

    application_t state{};
    state.model_path = options.model;
    state.width = options.width;
    state.height = options.height;
    state.settings.shade = options.shade;
    state.settings.culling = options.culling;
    if (!load_model(&state)) return 1;
    state.camera.distance *= options.zoom;

    const int result = bench ? run_bench(&state, options, use_llvmpipe) : run_check(&state, options);
    free_state(&state);
    return result;
}
