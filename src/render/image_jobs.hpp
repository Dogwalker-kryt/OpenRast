#pragma once

/**
 * @file
 * @brief makes the images of a material library side by side, for the loaders of glTF and MTL files
 */

#include "material.hpp"
#include "thread_pool.hpp"
#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace openrast {

// less than this isn't worth starting threads for: bytes of image files, and texels of images
constexpr size_t PARALLEL_IMAGE_BYTES = size_t{1} << 16;
constexpr size_t PARALLEL_IMAGE_TEXELS = size_t{1} << 16;

/**
 * @brief images that have a place in the library but are made later, all of them side by side. so a loader can go
 *        through the materials one after the other, and their images still get the order of the materials
 */
class image_jobs_t {
public:
    using images_t = std::vector<image_t>;

    explicit image_jobs_t(material_library_t *library) : library_(library) {}

    /**
     * @brief a place for one more image, empty until run()
     * @param path for material_library_t::image_paths
     * @return its index in material_library_t::images
     */
    int reserve(const std::string &path) {
        library_->images.emplace_back();
        library_->image_paths.push_back(path);
        return static_cast<int>(library_->images.size() - 1);
    }

    /**
     * @param job makes one or more images and puts them into their places in the library's images, on any thread
     */
    void add(std::function<void(images_t &)> job) { jobs_.push_back(std::move(job)); }

    /**
     * @brief moves an image to its place once every job is done, so jobs can still read it
     */
    void add_move(const int index, image_t *image) { moves_.emplace_back(static_cast<size_t>(index), image); }

    /**
     * @param texels about how many the jobs go through
     */
    void run(const size_t texels) {
        parallel_for(jobs_.size(), texels < PARALLEL_IMAGE_TEXELS ? 1 : 0, [this](const size_t i) { jobs_[i](library_->images); });
        for (const std::pair<size_t, image_t *> &move : moves_) library_->images[move.first] = std::move(*move.second);
        jobs_.clear();
        moves_.clear();
    }

private:
    material_library_t *library_;
    std::vector<std::function<void(images_t &)>> jobs_;
    std::vector<std::pair<size_t, image_t *>> moves_;
};

} // namespace openrast
