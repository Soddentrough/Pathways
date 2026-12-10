#include "streaming/UsdPayloadSectorSource.hpp"
#include "core/Logger.hpp"

#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string_view>
#include <unordered_map>

#if defined(PATHWAYS_ENABLE_USD) && PATHWAYS_ENABLE_USD

#ifndef _BACKWARD_BACKWARD_WARNING_H
#define _BACKWARD_BACKWARD_WARNING_H 1
#endif

#include <tbb/version.h>
#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/plug/registry.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdShade/input.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace pathways {

namespace {

void ensureUsdPluginsRegistered() {
    static std::once_flag once;
    std::call_once(once, []() {
        namespace fs = std::filesystem;
        std::vector<fs::path> candidates;
#ifdef _WIN32
        wchar_t exeBuf[MAX_PATH]{};
        if (GetModuleFileNameW(nullptr, exeBuf, MAX_PATH) > 0) {
            fs::path exeDir = fs::path(exeBuf).parent_path();
            candidates.push_back(exeDir / "usd" / "plugInfo.json");
            candidates.push_back(exeDir / ".." / "lib" / "usd" / "plugInfo.json");
        }
#endif
        if (const char* usdRoot = std::getenv("USD_ROOT"); usdRoot && *usdRoot) {
            candidates.push_back(fs::path(usdRoot) / "lib" / "usd" / "plugInfo.json");
        }
#ifdef _WIN32
        candidates.push_back("C:/Users/naoki/Development/USD/lib/usd/plugInfo.json");
#endif
        for (const auto& c : candidates) {
            if (fs::exists(c)) {
                pxr::PlugRegistry::GetInstance().RegisterPlugins(c.generic_string());
                return;
            }
        }
    });
}

bool parseSectorPrimName(std::string_view name, SectorCoord& outCoord) noexcept {
    constexpr std::string_view kPrefix = "Sector_";
    if (!name.starts_with(kPrefix)) {
        return false;
    }
    name.remove_prefix(kPrefix.size());
    const size_t sep = name.find('_');
    if (sep == std::string_view::npos || sep == 0u || sep + 1u >= name.size()) {
        return false;
    }
    try {
        size_t idx0 = 0u;
        size_t idx1 = 0u;
        const std::string sx(name.substr(0u, sep));
        const std::string sz(name.substr(sep + 1u));
        const int32_t x = std::stoi(sx, &idx0);
        const int32_t z = std::stoi(sz, &idx1);
        if (idx0 != sx.size() || idx1 != sz.size()) {
            return false;
        }
        outCoord = { x, z };
        return true;
    } catch (...) {
        return false;
    }
}

glm::dmat4 gfToGlmDmat4(const pxr::GfMatrix4d& m, double metersPerUnit) noexcept {
    const double* src = m.GetArray();
    double dst[16];
    for (int i = 0; i < 16; ++i) {
        dst[i] = src[i];
    }
    dst[12] *= metersPerUnit;
    dst[13] *= metersPerUnit;
    dst[14] *= metersPerUnit;
    return glm::make_mat4(dst);
}

MaterialGPU extractMaterial(const pxr::UsdPrim& prim) {
    MaterialGPU mat{};
    mat.albedo = glm::vec4(0.75f, 0.75f, 0.75f, 1.0f);
    mat.roughness = 0.7f;
    mat.metallic = 0.0f;

    pxr::UsdShadeMaterialBindingAPI bindApi(prim);
    pxr::UsdShadeMaterial boundMat = bindApi.ComputeBoundMaterial();
    if (boundMat) {
        pxr::UsdShadeShader surfShader = boundMat.ComputeSurfaceSource();
        if (surfShader) {
            pxr::GfVec3f diffuse(0.75f);
            if (auto in = surfShader.GetInput(pxr::TfToken("diffuseColor")); in && in.Get(&diffuse)) {
                mat.albedo = glm::vec4(diffuse[0], diffuse[1], diffuse[2], 1.0f);
            }
            float r = 0.7f;
            if (auto in = surfShader.GetInput(pxr::TfToken("roughness")); in && in.Get(&r)) {
                mat.roughness = std::clamp(r, 0.04f, 1.0f);
            }
            float m = 0.0f;
            if (auto in = surfShader.GetInput(pxr::TfToken("metallic")); in && in.Get(&m)) {
                mat.metallic = std::clamp(m, 0.0f, 1.0f);
            }
            return mat;
        }
    }

    pxr::UsdGeomGprim gprim(prim);
    if (gprim) {
        pxr::VtArray<pxr::GfVec3f> dc;
        if (gprim.GetDisplayColorAttr().Get(&dc) && !dc.empty()) {
            mat.albedo = glm::vec4(dc[0][0], dc[0][1], dc[0][2], 1.0f);
        }
    }
    return mat;
}

} // namespace

struct UsdPayloadSectorSource::Impl {
    pxr::UsdStageRefPtr stage;
    double metersPerUnit = 1.0;
    std::unordered_map<SectorCoord, pxr::SdfPath, SectorCoordHash> sectorPaths;
    mutable std::mutex stageMutex;
};

UsdPayloadSectorSource::UsdPayloadSectorSource(const UsdPayloadWorldConfig& config)
    : m_config(config),
      m_impl(std::make_unique<Impl>())
{
    m_config.sectorSizeMeters = std::max(1.0, m_config.sectorSizeMeters);
    ensureUsdPluginsRegistered();

    if (m_config.rootStagePath.empty()) {
        return;
    }

    m_impl->stage = pxr::UsdStage::Open(m_config.rootStagePath, pxr::UsdStage::LoadNone);
    if (!m_impl->stage) {
        Logger::warn("UsdPayloadSectorSource: failed to open stage '{}'", m_config.rootStagePath);
        return;
    }

    m_impl->metersPerUnit = pxr::UsdGeomGetStageMetersPerUnit(m_impl->stage);
    if (m_impl->metersPerUnit <= 0.0) {
        m_impl->metersPerUnit = 1.0;
    }

    for (const pxr::UsdPrim& prim : m_impl->stage->Traverse(pxr::UsdPrimAllPrimsPredicate)) {
        SectorCoord coord{};
        if (parseSectorPrimName(prim.GetName().GetString(), coord)) {
            m_impl->sectorPaths.emplace(coord, prim.GetPath());
        }
    }

    Logger::info("UsdPayloadSectorSource: indexed {} unloaded USD payload sectors from '{}'",
                 m_impl->sectorPaths.size(), m_config.rootStagePath);
}

UsdPayloadSectorSource::~UsdPayloadSectorSource() = default;

bool UsdPayloadSectorSource::isOpen() const noexcept {
    return m_impl && static_cast<bool>(m_impl->stage);
}

size_t UsdPayloadSectorSource::indexedSectorCount() const noexcept {
    return m_impl ? m_impl->sectorPaths.size() : 0u;
}

bool UsdPayloadSectorSource::isUsdPayloadWorldStage(const std::string& stagePath) {
    if (stagePath.empty()) {
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::exists(stagePath, ec) || !std::filesystem::is_regular_file(stagePath, ec)) {
        return false;
    }
    ensureUsdPluginsRegistered();
    pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(stagePath, pxr::UsdStage::LoadNone);
    if (!stage) {
        return false;
    }
    SectorCoord coord{};
    for (const pxr::UsdPrim& prim : stage->Traverse(pxr::UsdPrimAllPrimsPredicate)) {
        if (parseSectorPrimName(prim.GetName().GetString(), coord)) {
            return true;
        }
    }
    return false;
}

SectorPayload UsdPayloadSectorSource::generateSector(SectorCoord coord) const {
    SectorPayload out{};
    out.coord = coord;
    out.sectorSizeMeters = m_config.sectorSizeMeters;
    const double S = m_config.sectorSizeMeters;
    out.worldCenter = glm::dvec3((static_cast<double>(coord.x) + 0.5) * S, 0.0,
                                 (static_cast<double>(coord.z) + 0.5) * S);

    if (!m_impl || !m_impl->stage) {
        return out;
    }

    auto pathIt = m_impl->sectorPaths.find(coord);
    if (pathIt == m_impl->sectorPaths.end()) {
        return out;
    }
    const pxr::SdfPath sectorPath = pathIt->second;

    std::lock_guard<std::mutex> lock(m_impl->stageMutex);
    m_impl->stage->Load(sectorPath);

    pxr::UsdPrim sectorPrim = m_impl->stage->GetPrimAtPath(sectorPath);
    if (sectorPrim && sectorPrim.IsValid()) {
        pxr::UsdGeomXformCache xformCache;
        const double mpu = m_impl->metersPerUnit;

        for (const pxr::UsdPrim& prim : pxr::UsdPrimRange(sectorPrim)) {
            if (!prim.IsA<pxr::UsdGeomMesh>()) {
                continue;
            }
            pxr::UsdGeomMesh usdMesh(prim);
            pxr::VtArray<pxr::GfVec3f> points;
            pxr::VtArray<int> faceCounts;
            pxr::VtArray<int> faceIndices;
            if (!usdMesh.GetPointsAttr().Get(&points) ||
                !usdMesh.GetFaceVertexCountsAttr().Get(&faceCounts) ||
                !usdMesh.GetFaceVertexIndicesAttr().Get(&faceIndices) ||
                points.empty() || faceCounts.empty()) {
                continue;
            }

            pxr::VtArray<pxr::GfVec3f> normals;
            usdMesh.GetNormalsAttr().Get(&normals);
            const pxr::TfToken normalsInterp = usdMesh.GetNormalsInterpolation();

            pxr::VtArray<pxr::GfVec2f> stVals;
            pxr::UsdGeomPrimvarsAPI pvApi(prim);
            if (auto stPv = pvApi.GetPrimvar(pxr::TfToken("st")); stPv && stPv.HasValue()) {
                stPv.ComputeFlattened(&stVals);
            }

            MeshDesc meshDesc{};
            meshDesc.blasPolicy = BLASBuildPolicy::StaticCompacted;
            meshDesc.isOpaque = true;
            meshDesc.positions.reserve(points.size());
            for (const auto& pt : points) {
                meshDesc.positions.push_back(glm::vec4(
                    static_cast<float>(pt[0] * mpu),
                    static_cast<float>(pt[1] * mpu),
                    static_cast<float>(pt[2] * mpu),
                    1.0f));
            }

            size_t fvCursor = 0u;
            for (size_t f = 0; f < faceCounts.size(); ++f) {
                const int count = faceCounts[f];
                if (count < 3 || fvCursor + static_cast<size_t>(count) > faceIndices.size()) {
                    fvCursor += static_cast<size_t>(std::max(0, count));
                    continue;
                }
                for (int k = 1; k + 1 < count; ++k) {
                    const uint32_t i0 = static_cast<uint32_t>(faceIndices[fvCursor]);
                    const uint32_t i1 = static_cast<uint32_t>(faceIndices[fvCursor + k]);
                    const uint32_t i2 = static_cast<uint32_t>(faceIndices[fvCursor + k + 1]);
                    if (i0 >= points.size() || i1 >= points.size() || i2 >= points.size()) {
                        continue;
                    }
                    meshDesc.indices.push_back(i0);
                    meshDesc.indices.push_back(i1);
                    meshDesc.indices.push_back(i2);

                    const glm::vec3 p0(meshDesc.positions[i0]);
                    const glm::vec3 p1(meshDesc.positions[i1]);
                    const glm::vec3 p2(meshDesc.positions[i2]);
                    const glm::vec3 cr = glm::cross(p1 - p0, p2 - p0);
                    const float len = glm::length(cr);
                    const glm::vec3 faceN = (len > 1e-6f) ? (cr / len) : glm::vec3(0.0f, 1.0f, 0.0f);

                    auto fetchNormal = [&](size_t fvIdx, uint32_t vIdx) {
                        if (normalsInterp == pxr::UsdGeomTokens->faceVarying && fvIdx < normals.size()) {
                            return glm::vec3(normals[fvIdx][0], normals[fvIdx][1], normals[fvIdx][2]);
                        }
                        if (normalsInterp == pxr::UsdGeomTokens->vertex && vIdx < normals.size()) {
                            return glm::vec3(normals[vIdx][0], normals[vIdx][1], normals[vIdx][2]);
                        }
                        return faceN;
                    };
                    auto fetchUv = [&](size_t fvIdx, uint32_t vIdx) {
                        if (fvIdx < stVals.size()) return glm::vec2(stVals[fvIdx][0], stVals[fvIdx][1]);
                        if (vIdx < stVals.size()) return glm::vec2(stVals[vIdx][0], stVals[vIdx][1]);
                        return glm::vec2(0.0f);
                    };

                    const glm::vec2 uv0 = fetchUv(fvCursor, i0);
                    const glm::vec2 uv1 = fetchUv(fvCursor + k, i1);
                    const glm::vec2 uv2 = fetchUv(fvCursor + k + 1, i2);

                    TriangleGPU tri{};
                    tri.v0.position = glm::vec4(p0, uv0.x);
                    tri.v1.position = glm::vec4(p1, uv1.x);
                    tri.v2.position = glm::vec4(p2, uv2.x);
                    tri.v0.normal = glm::vec4(fetchNormal(fvCursor, i0), uv0.y);
                    tri.v1.normal = glm::vec4(fetchNormal(fvCursor + k, i1), uv1.y);
                    tri.v2.normal = glm::vec4(fetchNormal(fvCursor + k + 1, i2), uv2.y);
                    tri.v0.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
                    tri.v1.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
                    tri.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
                    tri.materialId = 0u;
                    meshDesc.triangles.push_back(tri);
                }
                fvCursor += static_cast<size_t>(count);
            }

            if (meshDesc.triangles.empty()) {
                continue;
            }

            const uint32_t matIdx = static_cast<uint32_t>(out.materials.size());
            SectorMaterialAsset matAsset{};
            matAsset.material = extractMaterial(prim);
            out.materials.push_back(matAsset);

            const glm::dmat4 worldXf = gfToGlmDmat4(xformCache.GetLocalToWorldTransform(prim), mpu);
            const uint32_t triCount = static_cast<uint32_t>(meshDesc.triangles.size());

            if (m_config.enableMeshletClusterLods && triCount >= m_config.clusterConfig.minTrianglesForClustering) {
                BuiltClusterLodGroup built = MeshletClusterBuilder::buildClusterLodGroup(meshDesc, m_config.clusterConfig);
                if (!built.fineClusterPages.empty()) {
                    SectorClusterLodGroup grp{};
                    grp.coarseMesh = std::move(built.coarseMesh);
                    grp.coarseErrorMeters = built.coarseErrorMeters;
                    grp.localBoundsCenter = built.boundsCenter;
                    grp.localBoundsRadius = built.boundsRadius;
                    grp.fineClusterPages = std::move(built.fineClusterPages);
                    grp.materialIndex = matIdx;
                    grp.worldTransform = worldXf;
                    grp.visibilityMask = 0xFFu;
                    out.clusterLodGroups.push_back(std::move(grp));
                    continue;
                }
            }

            const uint32_t meshIdx = static_cast<uint32_t>(out.meshes.size());
            out.meshes.push_back({ std::move(meshDesc), 0u });
            out.instances.push_back({ meshIdx, matIdx, worldXf, 0xFFu });
        }
    }

    m_impl->stage->Unload(sectorPath);
    return out;
}

} // namespace pathways

#else // !PATHWAYS_ENABLE_USD

namespace pathways {

struct UsdPayloadSectorSource::Impl {};

UsdPayloadSectorSource::UsdPayloadSectorSource(const UsdPayloadWorldConfig& config)
    : m_config(config),
      m_impl(std::make_unique<Impl>())
{
    Logger::warn("UsdPayloadSectorSource: built without PATHWAYS_ENABLE_USD support.");
}

UsdPayloadSectorSource::~UsdPayloadSectorSource() = default;

bool UsdPayloadSectorSource::isOpen() const noexcept { return false; }
size_t UsdPayloadSectorSource::indexedSectorCount() const noexcept { return 0u; }
bool UsdPayloadSectorSource::isUsdPayloadWorldStage(const std::string& stagePath) {
    (void)stagePath;
    return false;
}

bool UsdPayloadSectorSource::isUsdPayloadWorldStage(const std::string& stagePath) {
    if (stagePath.empty()) {
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::exists(stagePath, ec) || !std::filesystem::is_regular_file(stagePath, ec)) {
        return false;
    }
    ensureUsdPluginsRegistered();
    pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(stagePath, pxr::UsdStage::LoadNone);
    if (!stage) {
        return false;
    }
    SectorCoord coord{};
    for (const pxr::UsdPrim& prim : stage->Traverse(pxr::UsdPrimAllPrimsPredicate)) {
        if (parseSectorPrimName(prim.GetName().GetString(), coord)) {
            return true;
        }
    }
    return false;
}

SectorPayload UsdPayloadSectorSource::generateSector(SectorCoord coord) const {
    SectorPayload out{};
    out.coord = coord;
    out.sectorSizeMeters = m_config.sectorSizeMeters;
    return out;
}

} // namespace pathways

#endif
