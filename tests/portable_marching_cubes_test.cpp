#include <slime/renderer/portable_marching_cubes.h>

#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <string>

namespace {

using PointKey = std::array<float, 3>;
using EdgeKey = std::array<PointKey, 2>;

PointKey pointKey(const glm::vec3 &point) {
  return {point.x, point.y, point.z};
}

bool checkClosedSurface(const std::string &name,
                        const std::vector<glm::vec3> &particles) {
  slime::PortableMarchingCubes surface;
  surface.rebuild(particles);
  const auto &vertices = surface.vertices();
  if (vertices.empty() || vertices.size() % 3 != 0) {
    std::cerr << name << ": invalid triangle count\n";
    return false;
  }

  std::map<EdgeKey, int> edgeUses;
  for (std::size_t i = 0; i < vertices.size(); i += 3) {
    for (int j = 0; j < 3; ++j) {
      const auto &vertex = vertices[i + j];
      const float normalLength = glm::length(vertex.normal);
      if (!std::isfinite(normalLength) || std::abs(normalLength - 1.0f) > 1e-4f) {
        std::cerr << name << ": invalid surface normal\n";
        return false;
      }
      EdgeKey edge{pointKey(vertex.position),
                   pointKey(vertices[i + (j + 1) % 3].position)};
      if (edge[1] < edge[0])
        std::swap(edge[0], edge[1]);
      ++edgeUses[edge];
    }
  }

  std::size_t openEdges = 0;
  for (const auto &entry : edgeUses)
    if (entry.second != 2)
      ++openEdges;
  std::cout << name << ": " << vertices.size() / 3 << " triangles, "
            << openEdges << " unpaired/non-manifold edges\n";
  return openEdges == 0;
}

} // namespace

int main() {
  std::vector<glm::vec3> initialBlock;
  for (int z = 0; z < 16; ++z)
    for (int y = 0; y < 16; ++y)
      for (int x = 0; x < 16; ++x)
        initialBlock.emplace_back(-0.32f + (x + 0.5f) * 0.04f,
                                  -0.35f + (y + 0.5f) * 0.04f,
                                  -0.32f + (z + 0.5f) * 0.04f);

  std::vector<glm::vec3> settledSheet;
  for (int z = 0; z < 32; ++z)
    for (int y = 0; y < 4; ++y)
      for (int x = 0; x < 32; ++x)
        settledSheet.emplace_back(-0.8f + (x + 0.5f) * 0.05f,
                                  -0.96f + y * 0.04f,
                                  -0.8f + (z + 0.5f) * 0.05f);

  const bool blockClosed = checkClosedSurface("Initial block", initialBlock);
  const bool sheetClosed = checkClosedSurface("Settled sheet", settledSheet);
  return blockClosed && sheetClosed ? 0 : 1;
}
