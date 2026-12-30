#pragma once

/**
 * @file
 * @brief a wavefront obj model as it is in the file, before mesh_build() turns it into a mesh_t
 */

#include "../rasterizer/vector/triangle.h"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief marks a missing vt or vn index in a face (e.g. "f 1//3" has no vt)
 */
#define OBJ_IDX_NONE UINT32_MAX

/**
 * @brief one corner of a face, all indexes are 0 based (already converted from the 1 based obj format)
 */
typedef struct obj_list_idx {
    uint32_t v;
    uint32_t vt;
    uint32_t vn;

} obj_list_idx;

/**
 * @brief polygon with count corners (count >= 3), not triangulated
 */
typedef struct obj_face {
    obj_list_idx *indexes;   // its corners, a part of obj_model.corners
    size_t count;
    uint32_t material; // index into obj_model.material_names, OBJ_IDX_NONE before the first usemtl

} obj_face;

typedef struct obj_model {
    vertex_t *vertices;
    size_t vertex_count;

    vec2f_t *texcoords;
    size_t texcoords_count;

    vec3f_t *normals;
    size_t normals_count;

    obj_face *faces;
    size_t face_count;

    obj_list_idx *corners;   // the corners of all faces one after another, in one block instead of one per face
    size_t corner_count;

    char **material_libs;    // mtllib arguments as written, relative to the obj file
    size_t material_lib_count;

    char **material_names;   // every usemtl name once, in the order they first appear
    size_t material_name_count;

    char error[256];         // why obj_parse_file() or obj_load() failed, empty when they didn't
} obj_model;

/**
 * @brief parses v, vt, vn, f, mtllib and usemtl lines from an already opened obj file, everything else (o, g, s, ...) is skipped
 * @param file opened obj file
 * @param model gets zeroed and filled, must be freed with obj_free() even on failure
 * @return false on malformed input or out of memory, model->error then says which (nothing gets printed)
 * @note numbers are read with a '.' as the decimal point whatever the locale, also after gtk or qt switched to the
 *       system one (POSIX systems, where uselocale() exists)
 */
bool obj_parse_file(FILE *file, obj_model *model);

/**
 * @brief opens path and calls obj_parse_file(), model->error also tells when the file can't be opened
 */
bool obj_load(const char *path, obj_model *model);

void obj_free(obj_model *model);

#ifdef __cplusplus
}
#endif
