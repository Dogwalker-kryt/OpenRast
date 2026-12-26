#pragma once

/**
 * @file
 * @brief 4x4 matrices of doubles, for the nodes of a model: a chain of many transforms stays exact
 */

#include <cmath>

namespace openrast {

/**
 * @brief 4 x 4, m[row][column], points are columns: a node's transform takes its points to its parent's space
 */
struct mat4d_t {
    double m[4][4];
};

inline mat4d_t mat4d_identity() {
    mat4d_t r{};
    for (int i = 0; i < 4; ++i) r.m[i][i] = 1.0;
    return r;
}

/**
 * @return a * b, which does what b does first, then what a does
 */
inline mat4d_t mat4d_mul(const mat4d_t &a, const mat4d_t &b) {
    mat4d_t r{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 4; ++k) r.m[i][j] += a.m[i][k] * b.m[k][j];
        }
    }
    return r;
}

/**
 * @brief translation * rotation * scale, the rotation a quaternion (x, y, z, w) that gets made unit length
 */
inline mat4d_t mat4d_from_trs(const double (&t)[3], const double (&rotation)[4], const double (&s)[3]) {
    double q[4] = {rotation[0], rotation[1], rotation[2], rotation[3]};
    const double length = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (length > 0.0 && std::isfinite(length)) {
        for (double &c : q) c /= length;
    } else {
        q[0] = q[1] = q[2] = 0.0;
        q[3] = 1.0;
    }
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double r[3][3] = {
        {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
        {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
        {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)},
    };
    mat4d_t result = mat4d_identity();
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) result.m[row][column] = r[row][column] * s[column];
        result.m[row][3] = t[row];
    }
    return result;
}

/**
 * @brief the cofactors of the upper 3 x 3 of a matrix, which turn normals: that is its inverse transpose times its determinant, and
 *        it is there also where a matrix that squeezes everything flat has no inverse
 * @return the determinant, below 0 when the matrix mirrors
 */
inline double mat4d_cofactors(const mat4d_t &matrix, double (&cofactor)[3][3]) {
    const double (*m)[4] = matrix.m;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            const int r1 = (row + 1) % 3, r2 = (row + 2) % 3, c1 = (column + 1) % 3, c2 = (column + 2) % 3;
            cofactor[row][column] = m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1];
        }
    }
    return m[0][0] * cofactor[0][0] + m[0][1] * cofactor[0][1] + m[0][2] * cofactor[0][2];
}

} // namespace openrast
