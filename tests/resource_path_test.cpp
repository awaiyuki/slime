#include <slime/utility/resource_path.h>

#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  const auto workingDirectory = std::filesystem::current_path();
  const auto executableDirectory = std::filesystem::canonical(argv[1]);
  for (const char *name : {"slime.vert", "slime.frag", "plane.vert", "plane.frag"}) {
    const auto relative = std::filesystem::path("./shaders") / name;
    const auto expected = executableDirectory / "shaders" / name;
    const auto resolved = slime::resourcePath(relative);
    std::ifstream shader(resolved);
    std::string firstLine;
    std::getline(shader, firstLine);
    if (resolved != expected || firstLine != "#version 330 core" ||
        slime::resourcePath(expected) != expected) {
      std::cerr << "Cannot resolve shader from " << workingDirectory << ": "
                << resolved << '\n';
      return 1;
    }
  }
  return std::filesystem::current_path() == workingDirectory ? 0 : 1;
}
