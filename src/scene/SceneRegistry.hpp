#pragma once

#include <string>
#include <vector>

#include <cstdint>

namespace pathways {

enum class SceneSourceKind : uint8_t {
    StaticAsset = 0,
    ProceduralWorld = 1,
    BvhStressChurn = 2,
    BvhStressSah = 3,
    CookedWorld = 4,
    UsdPayloadWorld = 5
};

struct SceneEntry {
    std::string label;
    std::string filepath;
    std::string group = "Scenes";
    uint64_t triangleCount = 0;
    uint64_t instancedTriangleCount = 0;
    uint32_t instanceCount = 0;
    uint32_t materialCount = 0;
    uint64_t fileSizeBytes = 0;
    SceneSourceKind kind = SceneSourceKind::StaticAsset;

    [[nodiscard]] bool isStreamingWorld() const noexcept {
        return kind != SceneSourceKind::StaticAsset;
    }

    std::string formatTriangles() const;
    std::string formatFileSize() const;
    std::string formatComboPreview() const;
};

class SceneRegistry {
public:
    static std::vector<SceneEntry> scan(const std::string& scenesDir = "scenes");
    static std::string formatSceneName(const std::string& rawName);
};

} // namespace pathways
