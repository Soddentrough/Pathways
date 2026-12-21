#pragma once

#include "streaming/ClusterDag.hpp"

#include "scene/DynamicSceneRegistry.hpp"
#include "scene/Material.hpp"
#include "scene/Light.hpp"

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <cstdint>
#include <vector>

namespace pathways {

struct SectorCoord {
    int32_t x = 0;
    int32_t z = 0;

    constexpr bool operator==(const SectorCoord&) const noexcept = default;
};

struct SectorCoordHash {
    size_t operator()(const SectorCoord& c) const noexcept {
        const uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(c.x));
        const uint64_t uz = static_cast<uint64_t>(static_cast<uint32_t>(c.z));
        uint64_t k = (ux << 32u) | uz;
        k ^= k >> 33u;
        k *= 0xff51afd7ed558ccduLL;
        k ^= k >> 33u;
        k *= 0xc4ceb9fe1a85ec53uLL;
        k ^= k >> 33u;
        return static_cast<size_t>(k);
    }
};

struct HorizonTileCoord {
    int32_t x = 0;
    int32_t z = 0;
    uint32_t lod = 1u;

    constexpr bool operator==(const HorizonTileCoord&) const noexcept = default;
};

struct HorizonTileCoordHash {
    size_t operator()(const HorizonTileCoord& c) const noexcept {
        const uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(c.x));
        const uint64_t uz = static_cast<uint64_t>(static_cast<uint32_t>(c.z));
        const uint64_t ul = static_cast<uint64_t>(c.lod);
        uint64_t k = (ux << 32u) | uz;
        k ^= ul * 0x9e3779b97f4a7c15ull;
        k ^= k >> 33u;
        k *= 0xff51afd7ed558ccduLL;
        k ^= k >> 33u;
        k *= 0xc4ceb9fe1a85ec53uLL;
        k ^= k >> 33u;
        return static_cast<size_t>(k);
    }
};

struct SectorTextureAsset {
    uint32_t lowResWidth = 0u;
    uint32_t lowResHeight = 0u;
    std::vector<uint8_t> lowResPixels;

    uint32_t highResWidth = 0u;
    uint32_t highResHeight = 0u;
    std::vector<uint8_t> highResPixels;

    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    bool isHdr = false;
};

struct SectorMaterialAsset {
    MaterialGPU material{};
    int32_t albedoTextureIndex = -1;
};

struct SectorMeshAsset {
    MeshDesc mesh{};
    uint32_t lodLevel = 0u;
};

struct SectorInstanceAsset {
    uint32_t meshIndex = 0u;
    uint32_t materialIndex = 0u;
    glm::dmat4 worldTransform{1.0};
    uint32_t visibilityMask = 0xFFu;
    uint32_t flags = 0u;
    BvhDomain domain = BvhDomain::Both;
    ClusterLodCutMetadata clusterLodMeta{};
};

struct SectorLightAsset {
    LightGPU light{};
    glm::dvec3 worldPosition{0.0};
};

struct SectorClusterLodGroup {
    MeshDesc coarseMesh{};
    double coarseErrorMeters = 0.0;
    glm::vec3 localBoundsCenter{0.0f};
    float localBoundsRadius = 1.0f;
    std::vector<MeshDesc> fineClusterPages;
    uint32_t materialIndex = 0u;
    glm::dmat4 worldTransform{1.0};
    uint32_t visibilityMask = 0xFFu;
};

struct SharedDagPrototype {
    uint32_t prototypeId = 0u;
    ClusterDag dag;
};

struct SectorDagInstance {
    uint32_t prototypeId = 0u;
    uint32_t materialIndex = 0u;
    glm::dmat4 worldTransform{1.0};
    uint32_t visibilityMask = 0xFFu;
    BvhDomain domain = BvhDomain::Both;
};

struct SectorInlineDag {
    ClusterDag dag;
    uint32_t materialIndex = 0u;
    glm::dmat4 worldTransform{1.0};
    uint32_t visibilityMask = 0xFFu;
    BvhDomain domain = BvhDomain::Both;
};

struct SharedMeshPrototype {
    uint32_t prototypeId = 0u;
    uint32_t lodTier = 0u;        // 0..5 for Cluster LOD debug level visualization
    uint32_t treeCount = 0u;      // Exact number of 3D trees baked into this shared BLAS
    float footprintRadius = 0.0f; // Local XY patch half-extent in meters
    MeshDesc mesh;
};

struct SectorSharedMeshInstance {
    uint32_t prototypeId = 0u;
    uint32_t materialIndex = 0u;
    glm::dmat4 worldTransform{1.0};
    uint32_t visibilityMask = 0xFFu;
    uint32_t instanceSeed = 0u;
    bool gpuAnimated = false;
    glm::vec3 animParams{0.0f}; // x = orbitRadius (m), y = bobAmplitude (m), z = angularSpeed (rad/s)
    float cullProtectDist = 0.0f; // 0 = derive dynamically from streamer LOD 0 keep radius
};

struct MergedTreeSubclusterBounds {
    glm::dvec3 worldCenter{0.0};
    float boundsRadius = 1.0f;
    uint32_t treeCount = 0u;
};

struct SectorPayload {
    SectorCoord coord{};
    uint32_t lodLevel = 0u;
    uint64_t seed = 0u;
    glm::dvec3 worldCenter{0.0};
    double sectorSizeMeters = 250.0;

    std::vector<SectorTextureAsset> textures;
    std::vector<SectorMaterialAsset> materials;
    std::vector<SectorMeshAsset> meshes;
    std::vector<SectorInstanceAsset> instances;
    std::vector<SectorLightAsset> lights;
    std::vector<SectorClusterLodGroup> clusterLodGroups;
    std::vector<SectorDagInstance> dagInstances;
    std::vector<SectorInlineDag> inlineDags;
    std::vector<SectorSharedMeshInstance> sharedMeshInstances;
    std::vector<MergedTreeSubclusterBounds> mergedTreeClusters;
};

/// Thread-safe sector producer interface (procedural generators, .pwchunk readers, or USD payload loaders).
class IWorldSectorSource {
public:
    virtual ~IWorldSectorSource() = default;
    [[nodiscard]] virtual double sectorSizeMeters() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<SharedDagPrototype>& sharedDagPrototypes() const noexcept {
        static const std::vector<SharedDagPrototype> kEmpty;
        return kEmpty;
    }
    [[nodiscard]] virtual const std::vector<SharedMeshPrototype>& sharedMeshPrototypes() const noexcept {
        static const std::vector<SharedMeshPrototype> kEmpty;
        return kEmpty;
    }
    [[nodiscard]] virtual SectorPayload generateSector(SectorCoord coord) const = 0;
    [[nodiscard]] virtual bool supportsHorizonCascades() const noexcept { return false; }
    [[nodiscard]] virtual SectorPayload generateHorizonTile(HorizonTileCoord coord) const {
        (void)coord;
        return {};
    }
};

} // namespace pathways
