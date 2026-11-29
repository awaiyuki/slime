#include "resource_path.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

std::filesystem::path executableDirectory() {
#if defined(__APPLE__)
  std::uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::vector<char> path(size);
  if (_NSGetExecutablePath(path.data(), &size) != 0)
    throw std::runtime_error("Cannot locate the executable");
  return std::filesystem::canonical(path.data()).parent_path();
#elif defined(_WIN32)
  std::vector<wchar_t> path(256);
  for (;;) {
    const DWORD length = GetModuleFileNameW(nullptr, path.data(),
                                           static_cast<DWORD>(path.size()));
    if (length == 0)
      throw std::runtime_error("Cannot locate the executable");
    if (length < path.size())
      return std::filesystem::path(std::wstring(path.data(), length)).parent_path();
    path.resize(path.size() * 2);
  }
#elif defined(__linux__)
  return std::filesystem::read_symlink("/proc/self/exe").parent_path();
#else
#error Unsupported platform for executable-relative resource paths
#endif
}

} // namespace

std::filesystem::path slime::resourcePath(const std::filesystem::path &path) {
  if (path.is_absolute())
    return path;
  static const auto directory = executableDirectory();
  return (directory / path).lexically_normal();
}
