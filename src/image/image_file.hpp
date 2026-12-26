#pragma once

/**
 * @file
 * @brief puts an encoded picture into a file, internal to png_write() and webp_write()
 */

#include <cstdint>
#include <string>
#include <vector>

namespace openrast {

/**
 * @brief makes a new file with the bytes in it
 */
bool image_file_write(const char *path, const std::vector<uint8_t> &bytes, std::string *error);

} // namespace openrast
