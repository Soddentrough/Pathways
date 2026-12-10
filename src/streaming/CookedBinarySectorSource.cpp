#include "streaming/CookedBinarySectorSource.hpp"
#include "core/Logger.hpp"

#include <zlib.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_set>

namespace pathways {

namespace {

constexpr uint32_t PWCK_MAGIC = 0x4B435750u; // "PWCK"
constexpr uint32_t PWWM_MAGIC = 0x4D575750u; // "PWWM"
constexpr uint32_t COOKED_FORMAT_VERSION = 1u;
constexpr uint32_t CHUNK_FLAG_ZLIB = 1u;
constexpr uint32_t MANIFEST_FLAG_HAS_WORLD_META = 1u;

static_assert(std::is_trivially_copyable_v<MaterialGPU>, "MaterialGPU must be POD for binary serialization");
static_assert(std::is_trivially_copyable_v<LightGPU>, "LightGPU must be POD for binary serialization");
static_assert(std::is_trivially_copyable_v<TriangleGPU>, "TriangleGPU must be POD for binary serialization");
static_assert(std::is_trivially_copyable_v<ClusterLodCutMetadata>, "ClusterLodCutMetadata must be POD for binary serialization");

#pragma pack(push, 1)
struct ChunkHeader {
    uint32_t magic = PWCK_MAGIC;
    uint32_t version = COOKED_FORMAT_VERSION;
    uint32_t flags = CHUNK_FLAG_ZLIB;
    uint32_t uncompressedBytes = 0u;
    uint32_t compressedBytes = 0u;
    uint32_t lodLevel = 0u;
    int32_t coordX = 0;
    int32_t coordZ = 0;
    uint64_t fnv1a64 = 0ull;
    uint64_t reserved = 0ull;
};

struct ManifestHeader {
    uint32_t magic = PWWM_MAGIC;
    uint32_t version = COOKED_FORMAT_VERSION;
    uint32_t flags = 0u;
    uint32_t indexedChunks = 0u;
    double sectorSizeMeters = 160.0;
    uint64_t worldSeed = 0ull;
    uint32_t supportsHorizonCascades = 0u;
    uint32_t maxHorizonLod = 0u;
    uint64_t payloadBytes = 0ull;
    uint64_t payloadFnv1a64 = 0ull;
};

struct ManifestChunkIndexEntry {
    int32_t coordX = 0;
    int32_t coordZ = 0;
    uint32_t lodLevel = 0u;
    uint32_t compressedBytes = 0u;
    uint32_t uncompressedBytes = 0u;
    uint32_t reserved = 0u;
};

struct ManifestWorldMetaPayload {
    uint32_t timeOfDayCode = 0u; // 0: day, 1: dusk, 2: night
    int32_t loadRadiusSectors = 2;
    int32_t lightsPerSector = -1;
    int32_t horizonRingRadiusTiles = 2;
};
#pragma pack(pop)

static_assert(sizeof(ChunkHeader) == 48, "ChunkHeader must be 48 bytes");
static_assert(sizeof(ManifestHeader) == 56, "ManifestHeader must be 56 bytes");
static_assert(sizeof(ManifestChunkIndexEntry) == 24, "ManifestChunkIndexEntry must be 24 bytes");
static_assert(sizeof(ManifestWorldMetaPayload) == 16, "ManifestWorldMetaPayload must be 16 bytes");

uint32_t encodeTimeOfDay(const std::string& worldTime) noexcept {
    if (worldTime == "dusk") return 1u;
    if (worldTime == "night") return 2u;
    return 0u;
}

std::string decodeTimeOfDay(uint32_t code) {
    if (code == 1u) return "dusk";
    if (code == 2u) return "night";
    return "day";
}

uint64_t computeFnv1a64(const void* data, size_t len) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < len; ++i) {
        hash ^= static_cast<uint64_t>(bytes[i]);
        hash *= 1099511628211ull;
    }
    return hash;
}

int32_t floorDivPow2(int32_t v, uint32_t shift) noexcept {
    if (shift == 0u) return v;
    const int64_t d = 1ll << shift;
    const int64_t r = (v >= 0) ? (v / d) : ((v - (d - 1ll)) / d);
    return static_cast<int32_t>(r);
}

SectorCoord floorDivPow2Coord(SectorCoord c, uint32_t shift) noexcept {
    return SectorCoord{ floorDivPow2(c.x, shift), floorDivPow2(c.z, shift) };
}

class BinaryWriter {
public:
    template <typename T>
    void writePod(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>, "BinaryWriter::writePod requires trivial type");
        const auto* ptr = reinterpret_cast<const uint8_t*>(&v);
        m_buf.insert(m_buf.end(), ptr, ptr + sizeof(T));
    }

    template <typename T>
    void writePodVector(const std::vector<T>& vec) {
        static_assert(std::is_trivially_copyable_v<T>, "BinaryWriter::writePodVector requires trivial type");
        const uint32_t count = static_cast<uint32_t>(vec.size());
        writePod(count);
        if (count > 0u) {
            const auto* ptr = reinterpret_cast<const uint8_t*>(vec.data());
            m_buf.insert(m_buf.end(), ptr, ptr + static_cast<size_t>(count) * sizeof(T));
        }
    }

    void writeMeshDesc(const MeshDesc& m) {
        writePodVector(m.positions);
        writePodVector(m.indices);
        writePodVector(m.triangles);
        const uint8_t policy = static_cast<uint8_t>(m.blasPolicy);
        const uint8_t fmt = static_cast<uint8_t>(m.clusterFormat);
        const uint8_t opaque = m.isOpaque ? 1u : 0u;
        const uint8_t defer = m.deferBlasBuild ? 1u : 0u;
        writePod(policy);
        writePod(fmt);
        writePod(opaque);
        writePod(defer);
    }

    void writeClusterDag(const ClusterDag& dag) {
        const uint32_t nodeCount = static_cast<uint32_t>(dag.nodes.size());
        writePod(nodeCount);
        writePodVector(dag.rootNodeIds);
        writePod(dag.levelCount);
        writePod(dag.boundsCenter);
        writePod(dag.boundsRadius);
        for (const ClusterDagNode& n : dag.nodes) {
            writePod(n.nodeId);
            writePod(n.level);
            writePod(n.groupId);
            const uint8_t isRootU8 = n.isRoot ? 1u : 0u;
            writePod(isRootU8);
            writePod(n.boundsCenter);
            writePod(n.boundsRadius);
            writePod(n.selfError);
            writePod(n.parentBoundsCenter);
            writePod(n.parentBoundsRadius);
            writePod(n.parentError);
            writePodVector(n.childNodeIds);
            writeMeshDesc(n.mesh);
        }
    }

    void writeSectorPayload(const SectorPayload& p) {
        writePod(p.coord);
        writePod(p.lodLevel);
        writePod(p.seed);
        writePod(p.worldCenter);
        writePod(p.sectorSizeMeters);

        // Textures
        writePod(static_cast<uint32_t>(p.textures.size()));
        for (const SectorTextureAsset& t : p.textures) {
            writePod(t.lowResWidth);
            writePod(t.lowResHeight);
            writePodVector(t.lowResPixels);
            writePod(t.highResWidth);
            writePod(t.highResHeight);
            writePodVector(t.highResPixels);
            const uint32_t fmtU32 = static_cast<uint32_t>(t.format);
            const uint8_t isHdrU8 = t.isHdr ? 1u : 0u;
            writePod(fmtU32);
            writePod(isHdrU8);
        }

        // Materials
        writePod(static_cast<uint32_t>(p.materials.size()));
        for (const SectorMaterialAsset& m : p.materials) {
            writePod(m.material);
            writePod(m.albedoTextureIndex);
        }

        // Meshes
        writePod(static_cast<uint32_t>(p.meshes.size()));
        for (const SectorMeshAsset& ma : p.meshes) {
            writePod(ma.lodLevel);
            writeMeshDesc(ma.mesh);
        }

        // Instances
        writePod(static_cast<uint32_t>(p.instances.size()));
        for (const SectorInstanceAsset& ia : p.instances) {
            writePod(ia.meshIndex);
            writePod(ia.materialIndex);
            writePod(ia.worldTransform);
            writePod(ia.visibilityMask);
            writePod(ia.flags);
            const uint8_t domainU8 = static_cast<uint8_t>(ia.domain);
            writePod(domainU8);
            writePod(ia.clusterLodMeta);
        }

        // Lights
        writePod(static_cast<uint32_t>(p.lights.size()));
        for (const SectorLightAsset& la : p.lights) {
            writePod(la.light);
            writePod(la.worldPosition);
        }

        // Cluster LOD Groups
        writePod(static_cast<uint32_t>(p.clusterLodGroups.size()));
        for (const SectorClusterLodGroup& cg : p.clusterLodGroups) {
            writeMeshDesc(cg.coarseMesh);
            writePod(cg.coarseErrorMeters);
            writePod(cg.localBoundsCenter);
            writePod(cg.localBoundsRadius);
            writePod(static_cast<uint32_t>(cg.fineClusterPages.size()));
            for (const MeshDesc& fp : cg.fineClusterPages) {
                writeMeshDesc(fp);
            }
            writePod(cg.materialIndex);
            writePod(cg.worldTransform);
            writePod(cg.visibilityMask);
        }

        // Shared DAG Instances
        writePod(static_cast<uint32_t>(p.dagInstances.size()));
        for (const SectorDagInstance& di : p.dagInstances) {
            writePod(di.prototypeId);
            writePod(di.materialIndex);
            writePod(di.worldTransform);
            writePod(di.visibilityMask);
            const uint8_t domainU8 = static_cast<uint8_t>(di.domain);
            writePod(domainU8);
        }

        // Inline DAGs
        writePod(static_cast<uint32_t>(p.inlineDags.size()));
        for (const SectorInlineDag& id : p.inlineDags) {
            writeClusterDag(id.dag);
            writePod(id.materialIndex);
            writePod(id.worldTransform);
            writePod(id.visibilityMask);
            const uint8_t domainU8 = static_cast<uint8_t>(id.domain);
            writePod(domainU8);
        }

        // Shared Mesh Instances
        writePod(static_cast<uint32_t>(p.sharedMeshInstances.size()));
        for (const SectorSharedMeshInstance& sm : p.sharedMeshInstances) {
            writePod(sm.prototypeId);
            writePod(sm.materialIndex);
            writePod(sm.worldTransform);
            writePod(sm.visibilityMask);
            writePod(sm.instanceSeed);
            const uint8_t gpuAnimU8 = sm.gpuAnimated ? 1u : 0u;
            writePod(gpuAnimU8);
            writePod(sm.animParams);
            writePod(sm.cullProtectDist);
        }

        // Merged Tree Subcluster Bounds
        writePodVector(p.mergedTreeClusters);
    }

    const std::vector<uint8_t>& data() const noexcept { return m_buf; }

private:
    std::vector<uint8_t> m_buf;
};

class BinaryReader {
public:
    BinaryReader(const uint8_t* ptr, size_t size) : m_ptr(ptr), m_size(size) {}

    template <typename T>
    bool readPod(T& out) {
        static_assert(std::is_trivially_copyable_v<T>, "BinaryReader::readPod requires trivial type");
        if (m_offset + sizeof(T) > m_size) return false;
        std::memcpy(&out, m_ptr + m_offset, sizeof(T));
        m_offset += sizeof(T);
        return true;
    }

    template <typename T>
    bool readPodVector(std::vector<T>& out) {
        static_assert(std::is_trivially_copyable_v<T>, "BinaryReader::readPodVector requires trivial type");
        uint32_t count = 0u;
        if (!readPod(count)) return false;
        const size_t bytes = static_cast<size_t>(count) * sizeof(T);
        if (bytes / sizeof(T) != count || m_offset + bytes > m_size) return false;
        out.resize(count);
        if (count > 0u) {
            std::memcpy(out.data(), m_ptr + m_offset, bytes);
            m_offset += bytes;
        }
        return true;
    }

    bool readMeshDesc(MeshDesc& m) {
        if (!readPodVector(m.positions) ||
            !readPodVector(m.indices) ||
            !readPodVector(m.triangles)) {
            return false;
        }
        uint8_t policy = 0u, fmt = 0u, opaque = 1u, defer = 0u;
        if (!readPod(policy) || !readPod(fmt) || !readPod(opaque) || !readPod(defer)) return false;
        m.blasPolicy = static_cast<BLASBuildPolicy>(policy);
        m.clusterFormat = static_cast<GeometryClusterFormat>(fmt);
        m.isOpaque = (opaque != 0u);
        m.deferBlasBuild = (defer != 0u);
        return true;
    }

    bool readClusterDag(ClusterDag& dag) {
        uint32_t nodeCount = 0u;
        if (!readPod(nodeCount) ||
            !readPodVector(dag.rootNodeIds) ||
            !readPod(dag.levelCount) ||
            !readPod(dag.boundsCenter) ||
            !readPod(dag.boundsRadius)) {
            return false;
        }
        if (nodeCount > 1'000'000u) return false;
        dag.nodes.resize(nodeCount);
        for (uint32_t i = 0u; i < nodeCount; ++i) {
            ClusterDagNode& n = dag.nodes[i];
            uint8_t isRootU8 = 0u;
            if (!readPod(n.nodeId) ||
                !readPod(n.level) ||
                !readPod(n.groupId) ||
                !readPod(isRootU8) ||
                !readPod(n.boundsCenter) ||
                !readPod(n.boundsRadius) ||
                !readPod(n.selfError) ||
                !readPod(n.parentBoundsCenter) ||
                !readPod(n.parentBoundsRadius) ||
                !readPod(n.parentError) ||
                !readPodVector(n.childNodeIds) ||
                !readMeshDesc(n.mesh)) {
                return false;
            }
            n.isRoot = (isRootU8 != 0u);
        }
        return true;
    }

    bool readSectorPayload(SectorPayload& p) {
        if (!readPod(p.coord) ||
            !readPod(p.lodLevel) ||
            !readPod(p.seed) ||
            !readPod(p.worldCenter) ||
            !readPod(p.sectorSizeMeters)) {
            return false;
        }

        uint32_t texCount = 0u;
        if (!readPod(texCount) || texCount > 65536u) return false;
        p.textures.resize(texCount);
        for (uint32_t i = 0u; i < texCount; ++i) {
            SectorTextureAsset& t = p.textures[i];
            uint32_t fmtU32 = 0u;
            uint8_t isHdrU8 = 0u;
            if (!readPod(t.lowResWidth) ||
                !readPod(t.lowResHeight) ||
                !readPodVector(t.lowResPixels) ||
                !readPod(t.highResWidth) ||
                !readPod(t.highResHeight) ||
                !readPodVector(t.highResPixels) ||
                !readPod(fmtU32) ||
                !readPod(isHdrU8)) {
                return false;
            }
            t.format = static_cast<VkFormat>(fmtU32);
            t.isHdr = (isHdrU8 != 0u);
        }

        uint32_t matCount = 0u;
        if (!readPod(matCount) || matCount > 65536u) return false;
        p.materials.resize(matCount);
        for (uint32_t i = 0u; i < matCount; ++i) {
            if (!readPod(p.materials[i].material) || !readPod(p.materials[i].albedoTextureIndex)) {
                return false;
            }
        }

        uint32_t meshCount = 0u;
        if (!readPod(meshCount) || meshCount > 65536u) return false;
        p.meshes.resize(meshCount);
        for (uint32_t i = 0u; i < meshCount; ++i) {
            if (!readPod(p.meshes[i].lodLevel) || !readMeshDesc(p.meshes[i].mesh)) {
                return false;
            }
        }

        uint32_t instCount = 0u;
        if (!readPod(instCount) || instCount > 1'000'000u) return false;
        p.instances.resize(instCount);
        for (uint32_t i = 0u; i < instCount; ++i) {
            SectorInstanceAsset& ia = p.instances[i];
            uint8_t domainU8 = 0u;
            if (!readPod(ia.meshIndex) ||
                !readPod(ia.materialIndex) ||
                !readPod(ia.worldTransform) ||
                !readPod(ia.visibilityMask) ||
                !readPod(ia.flags) ||
                !readPod(domainU8) ||
                !readPod(ia.clusterLodMeta)) {
                return false;
            }
            ia.domain = static_cast<BvhDomain>(domainU8);
        }

        uint32_t lightCount = 0u;
        if (!readPod(lightCount) || lightCount > 65536u) return false;
        p.lights.resize(lightCount);
        for (uint32_t i = 0u; i < lightCount; ++i) {
            if (!readPod(p.lights[i].light) || !readPod(p.lights[i].worldPosition)) {
                return false;
            }
        }

        uint32_t cgCount = 0u;
        if (!readPod(cgCount) || cgCount > 65536u) return false;
        p.clusterLodGroups.resize(cgCount);
        for (uint32_t i = 0u; i < cgCount; ++i) {
            SectorClusterLodGroup& cg = p.clusterLodGroups[i];
            uint32_t fineCount = 0u;
            if (!readMeshDesc(cg.coarseMesh) ||
                !readPod(cg.coarseErrorMeters) ||
                !readPod(cg.localBoundsCenter) ||
                !readPod(cg.localBoundsRadius) ||
                !readPod(fineCount) ||
                fineCount > 4096u) {
                return false;
            }
            cg.fineClusterPages.resize(fineCount);
            for (uint32_t j = 0u; j < fineCount; ++j) {
                if (!readMeshDesc(cg.fineClusterPages[j])) return false;
            }
            if (!readPod(cg.materialIndex) || !readPod(cg.worldTransform) || !readPod(cg.visibilityMask)) {
                return false;
            }
        }

        uint32_t diCount = 0u;
        if (!readPod(diCount) || diCount > 1'000'000u) return false;
        p.dagInstances.resize(diCount);
        for (uint32_t i = 0u; i < diCount; ++i) {
            SectorDagInstance& di = p.dagInstances[i];
            uint8_t domainU8 = 0u;
            if (!readPod(di.prototypeId) ||
                !readPod(di.materialIndex) ||
                !readPod(di.worldTransform) ||
                !readPod(di.visibilityMask) ||
                !readPod(domainU8)) {
                return false;
            }
            di.domain = static_cast<BvhDomain>(domainU8);
        }

        uint32_t idCount = 0u;
        if (!readPod(idCount) || idCount > 65536u) return false;
        p.inlineDags.resize(idCount);
        for (uint32_t i = 0u; i < idCount; ++i) {
            SectorInlineDag& id = p.inlineDags[i];
            uint8_t domainU8 = 0u;
            if (!readClusterDag(id.dag) ||
                !readPod(id.materialIndex) ||
                !readPod(id.worldTransform) ||
                !readPod(id.visibilityMask) ||
                !readPod(domainU8)) {
                return false;
            }
            id.domain = static_cast<BvhDomain>(domainU8);
        }

        uint32_t smCount = 0u;
        if (!readPod(smCount) || smCount > 1'000'000u) return false;
        p.sharedMeshInstances.resize(smCount);
        for (uint32_t i = 0u; i < smCount; ++i) {
            SectorSharedMeshInstance& sm = p.sharedMeshInstances[i];
            uint8_t gpuAnimU8 = 0u;
            if (!readPod(sm.prototypeId) ||
                !readPod(sm.materialIndex) ||
                !readPod(sm.worldTransform) ||
                !readPod(sm.visibilityMask) ||
                !readPod(sm.instanceSeed) ||
                !readPod(gpuAnimU8) ||
                !readPod(sm.animParams) ||
                !readPod(sm.cullProtectDist)) {
                return false;
            }
            sm.gpuAnimated = (gpuAnimU8 != 0u);
        }

        if (!readPodVector(p.mergedTreeClusters)) return false;
        return (m_offset == m_size);
    }

    size_t offset() const noexcept { return m_offset; }
    size_t size() const noexcept { return m_size; }

private:
    const uint8_t* m_ptr = nullptr;
    size_t m_size = 0u;
    size_t m_offset = 0u;
};

struct CookJob {
    int32_t x = 0;
    int32_t z = 0;
    uint32_t lod = 0u;
};

bool writeFileAtomic(const std::filesystem::path& targetPath, const void* data, size_t bytes) {
    const std::filesystem::path tmpPath = targetPath.string() + ".tmp";
    {
        std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        if (!ofs.good()) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmpPath, targetPath, ec);
    if (ec) {
        std::filesystem::remove(tmpPath, ec);
        return false;
    }
    return true;
}

} // namespace

std::string CookedBinarySectorSource::sectorChunkFilename(SectorCoord coord) {
    return "s_" + std::to_string(coord.x) + "_" + std::to_string(coord.z) + ".pwchunk";
}

std::string CookedBinarySectorSource::horizonChunkFilename(HorizonTileCoord coord) {
    return "h_" + std::to_string(coord.lod) + "_" + std::to_string(coord.x) + "_" + std::to_string(coord.z) + ".pwchunk";
}

CookedWorldCookStats cookWorldToDirectory(
    const IWorldSectorSource& source,
    const CookedWorldCookConfig& cfg)
{
    const auto tStart = std::chrono::steady_clock::now();
    CookedWorldCookStats stats{};
    if (cfg.outputDir.empty()) {
        throw std::runtime_error("cookWorldToDirectory: outputDir must not be empty");
    }

    const std::filesystem::path outDir(cfg.outputDir);
    std::filesystem::create_directories(outDir);

    std::vector<CookJob> jobs;
    std::unordered_set<uint64_t> seenKeys;
    auto pushUniqueJob = [&](int32_t x, int32_t z, uint32_t lod) {
        const uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(x)) & 0xFFFFFFFFull) |
                           ((static_cast<uint64_t>(static_cast<uint32_t>(z)) & 0xFFFFFull) << 32u) |
                           (static_cast<uint64_t>(lod & 0xFFFu) << 52u);
        if (seenKeys.insert(k).second) {
            jobs.push_back(CookJob{ x, z, lod });
        }
    };

    const bool horizonEnabled = (cfg.horizonCascadeCount > 0u && source.supportsHorizonCascades());
    if (horizonEnabled) {
        const int32_t lod0ParentR = std::max(1, (cfg.loadRadiusSectors + 1) / 2);
        const int32_t horizonParentR = std::max(1, std::max(lod0ParentR, cfg.horizonRingRadiusTiles / 2));
        const SectorCoord camLod1 = floorDivPow2Coord(cfg.centerSector, 1u);

        for (int32_t pz = -lod0ParentR; pz <= lod0ParentR; ++pz) {
            for (int32_t px = -lod0ParentR; px <= lod0ParentR; ++px) {
                const SectorCoord p{ camLod1.x + px, camLod1.z + pz };
                for (int32_t oz = 0; oz < 2; ++oz) {
                    for (int32_t ox = 0; ox < 2; ++ox) {
                        pushUniqueJob(p.x * 2 + ox, p.z * 2 + oz, 0u);
                    }
                }
            }
        }

        const int32_t R = cfg.horizonRingRadiusTiles;
        for (uint32_t lod = cfg.horizonCascadeCount; lod >= 1u; --lod) {
            const SectorCoord camTile = floorDivPow2Coord(cfg.centerSector, lod);
            if (lod < cfg.horizonCascadeCount) {
                const SectorCoord camParent = floorDivPow2Coord(cfg.centerSector, lod + 1u);
                for (int32_t pz = -horizonParentR; pz <= horizonParentR; ++pz) {
                    for (int32_t px = -horizonParentR; px <= horizonParentR; ++px) {
                        const SectorCoord p{ camParent.x + px, camParent.z + pz };
                        for (int32_t oz = 0; oz < 2; ++oz) {
                            for (int32_t ox = 0; ox < 2; ++ox) {
                                pushUniqueJob(p.x * 2 + ox, p.z * 2 + oz, lod);
                            }
                        }
                    }
                }
            } else {
                for (int32_t dz = -R; dz <= R; ++dz) {
                    for (int32_t dx = -R; dx <= R; ++dx) {
                        pushUniqueJob(camTile.x + dx, camTile.z + dz, lod);
                    }
                }
            }
        }
    } else {
        for (int32_t dz = -cfg.loadRadiusSectors; dz <= cfg.loadRadiusSectors; ++dz) {
            for (int32_t dx = -cfg.loadRadiusSectors; dx <= cfg.loadRadiusSectors; ++dx) {
                pushUniqueJob(cfg.centerSector.x + dx, cfg.centerSector.z + dz, 0u);
            }
        }
    }

    const uint32_t numJobs = static_cast<uint32_t>(jobs.size());
    std::vector<ManifestChunkIndexEntry> indexEntries(numJobs);
    std::atomic<uint32_t> nextIdx{ 0u };
    std::atomic<uint32_t> sectorsCount{ 0u };
    std::atomic<uint32_t> horizonCount{ 0u };
    std::atomic<uint64_t> totalRaw{ 0ull };
    std::atomic<uint64_t> totalComp{ 0ull };
    std::atomic<uint64_t> firstSeed{ 0ull };
    std::mutex errMutex;
    std::string firstError;

    const uint32_t threadCount = std::clamp(cfg.workerThreads, 1u, std::min<uint32_t>(8u, std::max(1u, numJobs)));
    auto workerFn = [&]() {
        while (true) {
            const uint32_t idx = nextIdx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= numJobs) break;

            const CookJob& job = jobs[idx];
            try {
                SectorPayload payload = (job.lod == 0u)
                    ? source.generateSector(SectorCoord{ job.x, job.z })
                    : source.generateHorizonTile(HorizonTileCoord{ job.x, job.z, job.lod });

                if (idx == 0u) {
                    firstSeed.store(payload.seed, std::memory_order_relaxed);
                }

                BinaryWriter bw;
                bw.writeSectorPayload(payload);
                const std::vector<uint8_t>& rawBytes = bw.data();
                if (rawBytes.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                    throw std::runtime_error("Cooked sector payload exceeds 4 GB limit");
                }

                uLongf compBound = compressBound(static_cast<uLong>(rawBytes.size()));
                std::vector<uint8_t> outFileBytes(sizeof(ChunkHeader) + static_cast<size_t>(compBound));
                uLongf compLen = compBound;
                const int zRes = compress2(
                    outFileBytes.data() + sizeof(ChunkHeader),
                    &compLen,
                    rawBytes.data(),
                    static_cast<uLong>(rawBytes.size()),
                    Z_BEST_SPEED);
                if (zRes != Z_OK) {
                    throw std::runtime_error("zlib compress2 failed on chunk");
                }
                outFileBytes.resize(sizeof(ChunkHeader) + static_cast<size_t>(compLen));

                ChunkHeader hdr{};
                hdr.magic = PWCK_MAGIC;
                hdr.version = COOKED_FORMAT_VERSION;
                hdr.flags = CHUNK_FLAG_ZLIB;
                hdr.uncompressedBytes = static_cast<uint32_t>(rawBytes.size());
                hdr.compressedBytes = static_cast<uint32_t>(compLen);
                hdr.lodLevel = job.lod;
                hdr.coordX = job.x;
                hdr.coordZ = job.z;
                hdr.fnv1a64 = computeFnv1a64(rawBytes.data(), rawBytes.size());
                std::memcpy(outFileBytes.data(), &hdr, sizeof(ChunkHeader));

                const std::string fname = (job.lod == 0u)
                    ? CookedBinarySectorSource::sectorChunkFilename(SectorCoord{ job.x, job.z })
                    : CookedBinarySectorSource::horizonChunkFilename(HorizonTileCoord{ job.x, job.z, job.lod });
                if (!writeFileAtomic(outDir / fname, outFileBytes.data(), outFileBytes.size())) {
                    throw std::runtime_error("Failed writing chunk file: " + fname);
                }

                indexEntries[idx] = ManifestChunkIndexEntry{
                    job.x, job.z, job.lod,
                    hdr.compressedBytes, hdr.uncompressedBytes, 0u
                };
                if (job.lod == 0u) {
                    sectorsCount.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    horizonCount.fetch_add(1u, std::memory_order_relaxed);
                }
                totalRaw.fetch_add(rawBytes.size(), std::memory_order_relaxed);
                totalComp.fetch_add(outFileBytes.size(), std::memory_order_relaxed);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lock(errMutex);
                if (firstError.empty()) firstError = e.what();
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(threadCount);
    for (uint32_t t = 0u; t < threadCount; ++t) {
        workers.emplace_back(workerFn);
    }
    for (std::thread& w : workers) {
        if (w.joinable()) w.join();
    }
    if (!firstError.empty()) {
        throw std::runtime_error("cookWorldToDirectory failed: " + firstError);
    }

    // Write manifest containing shared prototypes + chunk index
    BinaryWriter mbw;
    const auto& dagProtos = source.sharedDagPrototypes();
    mbw.writePod(static_cast<uint32_t>(dagProtos.size()));
    for (const SharedDagPrototype& dp : dagProtos) {
        mbw.writePod(dp.prototypeId);
        mbw.writeClusterDag(dp.dag);
    }

    const auto& meshProtos = source.sharedMeshPrototypes();
    mbw.writePod(static_cast<uint32_t>(meshProtos.size()));
    for (const SharedMeshPrototype& mp : meshProtos) {
        mbw.writePod(mp.prototypeId);
        mbw.writePod(mp.lodTier);
        mbw.writePod(mp.treeCount);
        mbw.writePod(mp.footprintRadius);
        mbw.writeMeshDesc(mp.mesh);
    }

    mbw.writePodVector(indexEntries);

    ManifestWorldMetaPayload metaPayload{};
    metaPayload.timeOfDayCode = encodeTimeOfDay(cfg.worldTime);
    metaPayload.loadRadiusSectors = std::clamp(cfg.loadRadiusSectors, 1, 8);
    metaPayload.lightsPerSector = cfg.lightsPerSector;
    metaPayload.horizonRingRadiusTiles = cfg.horizonRingRadiusTiles;
    mbw.writePod(metaPayload);

    const std::vector<uint8_t>& manBody = mbw.data();
    ManifestHeader mhdr{};
    mhdr.magic = PWWM_MAGIC;
    mhdr.version = COOKED_FORMAT_VERSION;
    mhdr.flags = MANIFEST_FLAG_HAS_WORLD_META;
    mhdr.indexedChunks = numJobs;
    mhdr.sectorSizeMeters = source.sectorSizeMeters();
    mhdr.worldSeed = firstSeed.load(std::memory_order_relaxed);
    mhdr.supportsHorizonCascades = horizonEnabled ? 1u : 0u;
    mhdr.maxHorizonLod = horizonEnabled ? cfg.horizonCascadeCount : 0u;
    mhdr.payloadBytes = static_cast<uint64_t>(manBody.size());
    mhdr.payloadFnv1a64 = computeFnv1a64(manBody.data(), manBody.size());

    std::vector<uint8_t> manFile(sizeof(ManifestHeader) + manBody.size());
    std::memcpy(manFile.data(), &mhdr, sizeof(ManifestHeader));
    if (!manBody.empty()) {
        std::memcpy(manFile.data() + sizeof(ManifestHeader), manBody.data(), manBody.size());
    }
    if (!writeFileAtomic(outDir / "world.pwmanifest", manFile.data(), manFile.size())) {
        throw std::runtime_error("Failed writing world.pwmanifest");
    }

    const auto tEnd = std::chrono::steady_clock::now();
    stats.sectorsCooked = sectorsCount.load(std::memory_order_relaxed);
    stats.horizonTilesCooked = horizonCount.load(std::memory_order_relaxed);
    stats.uncompressedBytes = totalRaw.load(std::memory_order_relaxed);
    stats.compressedBytes = totalComp.load(std::memory_order_relaxed) + manFile.size();
    stats.elapsedMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
    return stats;
}

CookedBinarySectorSource::CookedBinarySectorSource(
    const std::string& cookedDir,
    std::shared_ptr<const IWorldSectorSource> fallbackSource)
    : m_cookedDir(cookedDir),
      m_fallbackSource(std::move(fallbackSource))
{
    m_valid = loadManifest();
}

bool CookedBinarySectorSource::loadManifest() {
    if (m_cookedDir.empty()) return false;
    const std::filesystem::path manPath = std::filesystem::path(m_cookedDir) / "world.pwmanifest";
    std::ifstream ifs(manPath, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        Logger::warn("CookedBinarySectorSource: manifest not found at '{}'", manPath.string());
        return false;
    }

    const std::streamsize fileSize = ifs.tellg();
    if (fileSize < static_cast<std::streamsize>(sizeof(ManifestHeader))) {
        Logger::warn("CookedBinarySectorSource: truncated manifest '{}'", manPath.string());
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> rawFile(static_cast<size_t>(fileSize));
    if (!ifs.read(reinterpret_cast<char*>(rawFile.data()), fileSize)) {
        return false;
    }

    ManifestHeader mhdr{};
    std::memcpy(&mhdr, rawFile.data(), sizeof(ManifestHeader));
    if (mhdr.magic != PWWM_MAGIC || mhdr.version != COOKED_FORMAT_VERSION) {
        Logger::warn("CookedBinarySectorSource: invalid manifest magic/version");
        return false;
    }
    if (sizeof(ManifestHeader) + mhdr.payloadBytes != rawFile.size()) {
        Logger::warn("CookedBinarySectorSource: manifest payload size mismatch");
        return false;
    }

    const uint8_t* bodyPtr = rawFile.data() + sizeof(ManifestHeader);
    if (computeFnv1a64(bodyPtr, static_cast<size_t>(mhdr.payloadBytes)) != mhdr.payloadFnv1a64) {
        m_checksumFailures.fetch_add(1ull, std::memory_order_relaxed);
        Logger::warn("CookedBinarySectorSource: manifest FNV-1a checksum mismatch!");
        return false;
    }

    BinaryReader br(bodyPtr, static_cast<size_t>(mhdr.payloadBytes));

    uint32_t dagProtoCount = 0u;
    if (!br.readPod(dagProtoCount) || dagProtoCount > 1024u) return false;
    m_sharedDagPrototypes.resize(dagProtoCount);
    for (uint32_t i = 0u; i < dagProtoCount; ++i) {
        if (!br.readPod(m_sharedDagPrototypes[i].prototypeId) ||
            !br.readClusterDag(m_sharedDagPrototypes[i].dag)) {
            return false;
        }
    }

    uint32_t meshProtoCount = 0u;
    if (!br.readPod(meshProtoCount) || meshProtoCount > 1024u) return false;
    m_sharedMeshPrototypes.resize(meshProtoCount);
    for (uint32_t i = 0u; i < meshProtoCount; ++i) {
        SharedMeshPrototype& mp = m_sharedMeshPrototypes[i];
        if (!br.readPod(mp.prototypeId) ||
            !br.readPod(mp.lodTier) ||
            !br.readPod(mp.treeCount) ||
            !br.readPod(mp.footprintRadius) ||
            !br.readMeshDesc(mp.mesh)) {
            return false;
        }
    }

    std::vector<ManifestChunkIndexEntry> indexEntries;
    if (!br.readPodVector(indexEntries)) return false;

    m_sectorSizeMeters = std::max(1.0, mhdr.sectorSizeMeters);
    m_worldSeed = mhdr.worldSeed;
    m_supportsHorizonCascades = (mhdr.supportsHorizonCascades != 0u);
    m_maxHorizonLod = mhdr.maxHorizonLod;
    m_indexedChunks = mhdr.indexedChunks;

    m_worldMeta = CookedWorldMetadata{};
    m_worldMeta.sectorSizeMeters = m_sectorSizeMeters;
    m_worldMeta.supportsHorizonCascades = m_supportsHorizonCascades;
    m_worldMeta.horizonCascadeCount = m_maxHorizonLod;
    if ((mhdr.flags & MANIFEST_FLAG_HAS_WORLD_META) != 0u) {
        ManifestWorldMetaPayload metaPayload{};
        if (!br.readPod(metaPayload)) {
            return false;
        }
        m_worldMeta.hasMetadata = true;
        m_worldMeta.worldTime = decodeTimeOfDay(metaPayload.timeOfDayCode);
        m_worldMeta.loadRadiusSectors = std::clamp(metaPayload.loadRadiusSectors, 1, 8);
        m_worldMeta.lightsPerSector = metaPayload.lightsPerSector;
        m_worldMeta.horizonRingRadiusTiles = metaPayload.horizonRingRadiusTiles;
    }
    return true;
}

bool CookedBinarySectorSource::readAndDecodeChunk(
    const std::string& filePath,
    int32_t expectedX,
    int32_t expectedZ,
    uint32_t expectedLod,
    SectorPayload& outPayload) const
{
    const auto t0 = std::chrono::steady_clock::now();

    std::ifstream ifs(filePath, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return false;
    }

    const std::streamsize fileSize = ifs.tellg();
    if (fileSize < static_cast<std::streamsize>(sizeof(ChunkHeader))) {
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> fileBytes(static_cast<size_t>(fileSize));
    if (!ifs.read(reinterpret_cast<char*>(fileBytes.data()), fileSize)) {
        return false;
    }

    ChunkHeader hdr{};
    std::memcpy(&hdr, fileBytes.data(), sizeof(ChunkHeader));
    if (hdr.magic != PWCK_MAGIC ||
        hdr.version != COOKED_FORMAT_VERSION ||
        hdr.coordX != expectedX ||
        hdr.coordZ != expectedZ ||
        hdr.lodLevel != expectedLod) {
        return false;
    }

    if (sizeof(ChunkHeader) + hdr.compressedBytes != fileBytes.size()) {
        m_checksumFailures.fetch_add(1ull, std::memory_order_relaxed);
        Logger::warn("CookedBinarySectorSource: truncated chunk '{}'", filePath);
        return false;
    }

    std::vector<uint8_t> rawBuf;
    const uint8_t* payloadPtr = fileBytes.data() + sizeof(ChunkHeader);
    if ((hdr.flags & CHUNK_FLAG_ZLIB) != 0u) {
        rawBuf.resize(hdr.uncompressedBytes);
        uLongf dstLen = hdr.uncompressedBytes;
        const int zRes = uncompress(rawBuf.data(), &dstLen, payloadPtr, hdr.compressedBytes);
        if (zRes != Z_OK || dstLen != hdr.uncompressedBytes) {
            m_checksumFailures.fetch_add(1ull, std::memory_order_relaxed);
            Logger::warn("CookedBinarySectorSource: zlib uncompress failed on '{}'", filePath);
            return false;
        }
        payloadPtr = rawBuf.data();
    } else if (hdr.uncompressedBytes != hdr.compressedBytes) {
        return false;
    }

    if (computeFnv1a64(payloadPtr, hdr.uncompressedBytes) != hdr.fnv1a64) {
        m_checksumFailures.fetch_add(1ull, std::memory_order_relaxed);
        Logger::warn("CookedBinarySectorSource: FNV-1a checksum mismatch on '{}'", filePath);
        return false;
    }

    BinaryReader br(payloadPtr, hdr.uncompressedBytes);
    SectorPayload decoded{};
    if (!br.readSectorPayload(decoded)) {
        return false;
    }

    outPayload = std::move(decoded);
    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t elapsedNs = static_cast<uint64_t>(
        std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
    m_chunksLoadedFromDisk.fetch_add(1ull, std::memory_order_relaxed);
    m_diskCompressedBytesRead.fetch_add(fileBytes.size(), std::memory_order_relaxed);
    m_diskUncompressedBytesRead.fetch_add(hdr.uncompressedBytes, std::memory_order_relaxed);
    m_totalReadNs.fetch_add(elapsedNs, std::memory_order_relaxed);
    return true;
}

SectorPayload CookedBinarySectorSource::generateSector(SectorCoord coord) const {
    if (m_valid) {
        const std::filesystem::path chunkPath =
            std::filesystem::path(m_cookedDir) / sectorChunkFilename(coord);
        SectorPayload payload{};
        if (readAndDecodeChunk(chunkPath.string(), coord.x, coord.z, 0u, payload)) {
            return payload;
        }
    }

    m_chunksFallbackGenerated.fetch_add(1ull, std::memory_order_relaxed);
    if (m_fallbackSource) {
        return m_fallbackSource->generateSector(coord);
    }

    SectorPayload empty{};
    empty.coord = coord;
    empty.sectorSizeMeters = m_sectorSizeMeters;
    empty.worldCenter = glm::dvec3(
        (static_cast<double>(coord.x) + 0.5) * m_sectorSizeMeters, 0.0,
        (static_cast<double>(coord.z) + 0.5) * m_sectorSizeMeters);
    return empty;
}

SectorPayload CookedBinarySectorSource::generateHorizonTile(HorizonTileCoord coord) const {
    if (m_valid) {
        const std::filesystem::path chunkPath =
            std::filesystem::path(m_cookedDir) / horizonChunkFilename(coord);
        SectorPayload payload{};
        if (readAndDecodeChunk(chunkPath.string(), coord.x, coord.z, coord.lod, payload)) {
            return payload;
        }
    }

    m_chunksFallbackGenerated.fetch_add(1ull, std::memory_order_relaxed);
    if (m_fallbackSource && m_fallbackSource->supportsHorizonCascades()) {
        return m_fallbackSource->generateHorizonTile(coord);
    }

    SectorPayload empty{};
    empty.coord = SectorCoord{ coord.x, coord.z };
    empty.lodLevel = coord.lod;
    const double tileSize = m_sectorSizeMeters * static_cast<double>(1u << coord.lod);
    empty.sectorSizeMeters = tileSize;
    empty.worldCenter = glm::dvec3(
        (static_cast<double>(coord.x) + 0.5) * tileSize, 0.0,
        (static_cast<double>(coord.z) + 0.5) * tileSize);
    return empty;
}

CookedStreamingStats CookedBinarySectorSource::getStats() const noexcept {
    CookedStreamingStats s{};
    s.chunksLoadedFromDisk = m_chunksLoadedFromDisk.load(std::memory_order_relaxed);
    s.chunksFallbackGenerated = m_chunksFallbackGenerated.load(std::memory_order_relaxed);
    s.checksumFailures = m_checksumFailures.load(std::memory_order_relaxed);
    s.diskCompressedBytesRead = m_diskCompressedBytesRead.load(std::memory_order_relaxed);
    s.diskUncompressedBytesRead = m_diskUncompressedBytesRead.load(std::memory_order_relaxed);
    s.totalReadTimeMs = static_cast<double>(m_totalReadNs.load(std::memory_order_relaxed)) * 1e-6;
    return s;
}

} // namespace pathways
