#ifndef SLIME_RESOURCE_PATH_H
#define SLIME_RESOURCE_PATH_H

#include <filesystem>

namespace slime {

// Relative resource paths are anchored to the executable, not the working directory.
std::filesystem::path resourcePath(const std::filesystem::path &path);

} // namespace slime

#endif
