#pragma once

#include <array>
#include <cstdint>
#include <vector>
#include <glm/glm.hpp>

namespace pathways {

enum class TetCageTopology : uint8_t {
    SingleTet = 0,
    SubdividedGrid = 1,
    VoxelGrid3D = 2,
};

struct TetCageBuildConfig {
    TetCageTopology topology = TetCageTopology::SingleTet;
    uint32_t gridDimX = 1;
    uint32_t gridDimY = 1;
    uint32_t gridDimZ = 1;
    float padding = 0.02f;
    // Outward normal ribbon inflation (e.g. 1/64 ≈ 0.015625 per GPC 2026 / HPG 2026 AMD paper)
    // applied to tet half-spaces before clipping so neighbouring deformed mini-BLASes overlap
    // slightly and stay watertight under FP32 ray-space transforms.
    float ribbonExpand = 0.0f;

    /// Returns a cage LOD ladder preset paired to mesh geometric LOD (0 = finest 3D voxel cage).
    [[nodiscard]] static constexpr TetCageBuildConfig forLodLevel(uint32_t lod, float ribbon = 1.0f / 64.0f) noexcept {
        TetCageBuildConfig cfg{};
        cfg.ribbonExpand = ribbon;
        if (lod == 0u) {
            cfg.topology = TetCageTopology::VoxelGrid3D;
            cfg.gridDimX = 3u;
            cfg.gridDimY = 3u;
            cfg.gridDimZ = 3u;
        } else if (lod == 1u) {
            cfg.topology = TetCageTopology::VoxelGrid3D;
            cfg.gridDimX = 2u;
            cfg.gridDimY = 2u;
            cfg.gridDimZ = 2u;
        } else {
            cfg.topology = TetCageTopology::SingleTet;
            cfg.gridDimX = 1u;
            cfg.gridDimY = 1u;
            cfg.gridDimZ = 1u;
        }
        return cfg;
    }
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
    uint32_t gridDimY = 1;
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
