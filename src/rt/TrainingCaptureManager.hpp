#pragma once

#include <cstdint>
#include <string>
#include <memory>
#include <vector>
#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

namespace pathways {

class Engine;
class Camera;
class HrPrimaryGuidePass;

/**
 * @brief Subsystem managing offline ML dataset capture and camera trajectory choreography
 *        for neural denoiser and continuous upscaler (Upways / PTTD) training.
 */
class TrainingCaptureManager {
public:
    explicit TrainingCaptureManager(Engine* engine);
    ~TrainingCaptureManager();

    TrainingCaptureManager(const TrainingCaptureManager&) = delete;
    TrainingCaptureManager& operator=(const TrainingCaptureManager&) = delete;

    void run();

    void captureTrainingFrame(uint32_t frameIdx, bool isReference, uint32_t spp);
    void updateGamingChoreography(Camera* camera, uint32_t frameIdx, uint32_t totalFrames, const std::string& sceneName);
    void updateCaptureCamera(Camera* camera, uint32_t frameIdx, uint32_t totalFrames, const std::string& sceneName);

    void resetChoreography();

private:
    Engine* m_engine = nullptr;

    bool m_choreoInitialized = false;
    glm::vec3 m_choreoInitialPos{0.0f};
    float m_choreoInitialYaw = 0.0f;
    float m_choreoInitialPitch = 0.0f;
    float m_choreoInitialFov = 45.0f;

    bool m_hasPrevCapturePose = false;
    glm::mat4 m_prevCaptureView{1.0f};
    glm::vec2 m_prevCaptureJitterPx{0.0f};
    std::vector<uint8_t> m_prevFramePhysicalDemandR8;
    std::unique_ptr<HrPrimaryGuidePass> m_hrPrimaryGuidePass;
};

} // namespace pathways
