#pragma once

#include <array>
#include <cstdint>
#include <vector>
#include <glm/glm.hpp>

namespace pathways {

enum class TetCageTopology : uint8_t {
    SingleTet = 0,
    SubdividedGrid = 1,
};

struct TetCageBuildConfig {
    TetCageTopology topology = TetCageTopology::SingleTet;
    uint32_t gridDimX = 1;
    uint32_t gridDimZ = 1;
    float padding = 0.02f;
};

struct TetCageTet {
    std::array<glm::vec3, 4> restVertices{};
    glm::mat3 invRestBasis{1.0f};
    float restDet = 0.0f;
    glm::vec3 centroid{0.0f};

    // Clipped sub-mesh geometry in rest-tet-local space (pos_local - restVertices[0])
    std::vector<glm::vec4> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec4> tangents;
    std::vector<glm::vec2> uvs;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> materialIndices;

    float clippedSurfaceArea = 0.0f;
};

struct TetCageAsset {
    TetCageTopology topology = TetCageTopology::SingleTet;
    uint32_t gridDimX = 1;
    uint32_t gridDimZ = 1;
    glm::vec3 boundsMin{0.0f};
    glm::vec3 boundsMax{0.0f};
    float sourceSurfaceArea = 0.0f;
    float clippedSurfaceArea = 0.0f;
    std::vector<TetCageTet> tets;

    [[nodiscard]] bool isValid() const noexcept { return !tets.empty(); }

    [[nodiscard]] float areaConservationRatio() const noexcept {
        return (sourceSurfaceArea > 1e-12f) ? (clippedSurfaceArea / sourceSurfaceArea) : 1.0f;
    }
};

class TetCageCooker {
public:
    static TetCageAsset build(
        const std::vector<glm::vec4>& positions,
        const std::vector<glm::vec3>& normals,
        const std::vector<glm::vec4>& tangents,
        const std::vector<glm::vec2>& uvs,
        const std::vector<uint32_t>& indices,
        const std::vector<uint32_t>& materialIndices,
        const TetCageBuildConfig& config = {});
};

} // namespace pathways
