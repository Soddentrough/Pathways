#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace pathways {

struct CameraUniform {
    glm::mat4 viewInverse;
    glm::mat4 projInverse;
    glm::mat4 prevViewProj;
    glm::vec4 position;
    glm::vec4 viewParams; // x: fov, y: aspect, z: near, w: far
    uint32_t frameIndex;
    uint32_t spp;
    uint32_t maxBounces;
    uint32_t flags; // bit 0: direct, 1: indirect, 2: specular, 3: refraction, 4: shadows, 5: hasNonOpaque, 6: inlinePrimaryShadows, 7: lightTree, 8: caustics, 9: restir_pt, 10: alphaMask (ALPHA_MODE_MASK), 11: delta_unroll, 12: dynamicVideoBypass, 15: aerialPerspective, 16: stochasticLod, 20: shadowDenoiser, 21: taa, 22: spatialLightGrid, 23: accumulation reset (ReSTIR history kill; camera motion alone no longer sets it), 24: restir_pt_indirect, 25: reference_mode, 26: transparent_shadows, 27: alphaShadow (any alphaMode != OPAQUE)
    glm::mat4 unjitteredViewProj;
    glm::vec4 jitterOffset; // xy = pixel jitter [-0.5, 0.5], zw = NDC jitter
    glm::vec4 prevJitterOffset{ 0.0f }; // xy = prev pixel jitter, zw = (curr - prev) pixel jitter delta
    glm::vec4 dualTlasParams{ 0.0f };   // x = detailRayMax, y = overlapMargin, z = detailSecCutoff, w = detailPrimShdCutoff
};

// Standard Halton sequence generator for low-discrepancy subpixel jittering
inline float halton(uint32_t index, uint32_t base) {
    float f = 1.0f;
    float r = 0.0f;
    while (index > 0) {
        f = f / static_cast<float>(base);
        r = r + f * static_cast<float>(index % base);
        index = index / base;
    }
    return r;
}

// Halton(2, 3) offset centered at 0 with configurable sequence length
inline glm::vec2 getHaltonJitter(uint32_t phaseIndex, uint32_t sequenceLength = 32) {
    uint32_t seqLen = std::max(1u, sequenceLength);
    uint32_t idx = (phaseIndex % seqLen) + 1; // 1-indexed to avoid (0, 0)
    return glm::vec2(halton(idx, 2) - 0.5f, halton(idx, 3) - 0.5f);
}

// Compute FidelityFX FSR recommended Halton(2, 3) jitter phase count:
// phaseCount = floor(8 * (displayWidth / renderWidth)^2)
inline uint32_t getFsrJitterPhaseCount(uint32_t renderWidth, uint32_t displayWidth) {
    if (renderWidth == 0 || displayWidth == 0 || displayWidth <= renderWidth) {
        return 8u;
    }
    const float scaleRatio = static_cast<float>(displayWidth) / static_cast<float>(renderWidth);
    return std::max(8u, static_cast<uint32_t>(std::floor(8.0f * scaleRatio * scaleRatio)));
}

class Camera {
public:
    Camera(glm::vec3 position = glm::vec3(0.0f, 1.0f, 3.5f),
           glm::vec3 target = glm::vec3(0.0f, 1.0f, 0.0f),
           float fov = 45.0f, float aspect = 16.0f / 9.0f);

    void setAspect(float aspect);
    void setFov(float fov);
    float getFov() const { return m_fov; }
    float getAspect() const { return m_aspect; }
    float getNear() const { return m_near; }
    float getFar() const { return m_far; }
    void setPose(const glm::vec3& position, float yaw, float pitch);
    void lookAt(glm::vec3 position, glm::vec3 target, glm::vec3 up = glm::vec3(0.0f, 1.0f, 0.0f));
    void setAnimatedPose(const glm::vec3& position, const glm::vec3& target, const glm::vec3& up = glm::vec3(0.0f, 1.0f, 0.0f), float fov = 0.0f);
    void update(float deltaTime);

    // Movement controls
    void processKeyboard(char direction, float deltaTime);
    void processFpsInput(float forward, float strafe, float vertical, float deltaTime, bool sprint, bool crawl = false, bool arcStrafe = false, bool applyDynamicScaling = true, float analogSpeedScale = 1.0f);
    void processMouseMovement(float xoffset, float yoffset, bool orbit = false);
    void processGamepadLook(float yawDegrees, float pitchDegrees, bool orbit = false);

    // Arc-strafe / Orbit controls
    void startOrbit(glm::vec3 pivot);
    void endOrbit();
    bool isOrbiting() const { return m_orbiting; }
    glm::vec3 getOrbitPivot() const { return m_orbitPivot; }
    float getOrbitRadius() const { return m_orbitRadius; }
    void setOrbitRadius(float r) { m_orbitRadius = std::max(r, 0.05f); }

    void setSpeed(float speed);
    float getSpeed() const { return m_speed; }
    void setSceneScale(float sceneRadius, float focalDistance = 0.0f, glm::vec3 centralTarget = glm::vec3(0.0f, 1.0f, 0.0f));
    float getSceneScale() const { return m_sceneScale; }
    float getFocalDistance() const { return m_focalDistance; }
    glm::vec3 getCentralTarget() const { return m_centralTarget; }
    float getCurrentTargetDistance() const;
    float getEffectiveSpeed(bool sprint = false, bool crawl = false, bool applyDynamicScaling = true) const;
    float getBaseSpeed() const { return m_baseSpeed; }
    float getMinSpeed() const { return m_minSpeed; }
    float getMaxSpeed() const { return m_maxSpeed; }
    void adjustSpeedByWheel(float wheelDelta);
    void setSensitivity(float sens);
    float getSensitivity() const { return m_sensitivity; }
    void setLookDistance(float dist);
    void clearLookDistance() { m_hasLookDistance = false; }
    bool hasLookDistance() const { return m_hasLookDistance; }
    float getLookDistance() const { return m_lookDistance; }
    bool isDynamicScaling() const { return m_dynamicScaling; }
    void setDynamicScaling(bool enable) { m_dynamicScaling = enable; }
    bool isAdaptiveSpeed() const { return m_dynamicScaling; }
    void setAdaptiveSpeed(bool enable) { m_dynamicScaling = enable; }
    void focusOnTarget(glm::vec3 target, float targetRadius = 0.0f);
    void resetToDefault();
    void setDefaultFraming(glm::vec3 position, glm::vec3 target, float fov) {
        m_defaultPosition = position;
        m_defaultTarget = target;
        m_defaultFov = fov;
        m_fov = fov;
        m_moved = true;
    }

    void adaptFovForAspect(float aspect);
    bool isAdaptiveFov() const { return m_adaptiveFov; }
    void setAdaptiveFov(bool adaptive) { m_adaptiveFov = adaptive; }

    glm::mat4 getViewMatrix() const;
    glm::mat4 getProjectionMatrix() const;
    glm::vec3 getPosition() const { return m_position; }
    glm::vec3 getFront() const { return m_front; }
    glm::vec3 getUp() const { return m_up; }
    glm::vec3 getRight() const { return m_right; }
    float getYaw() const { return m_yaw; }
    float getPitch() const { return m_pitch; }

    CameraUniform getUniformData(uint32_t frameIndex, uint32_t spp, uint32_t maxBounces, uint32_t flags,
                                 bool enableTaa = false, uint32_t width = 0, uint32_t height = 0, uint32_t phaseOffset = 0,
                                 bool updatePrev = false, uint32_t jitterSequenceLength = 32) const;

    void advanceFrame();
    void updatePrevMatrices() { advanceFrame(); }
    void shiftOrigin(const glm::vec3& originDelta);

    bool hasMoved() const { return m_moved; }
    void resetMoved() { m_moved = false; }
    void resetPrevViewProj() {
        m_hasPrevViewProj = false;
        m_prevViewProj = glm::mat4(1.0f);
        m_prevView = glm::mat4(1.0f);
        m_hasPrevJitter = false;
        m_prevPixelJitter = glm::vec2(0.0f);
    }
    glm::mat4 getPrevViewMatrix() const { return m_hasPrevViewProj ? m_prevView : getViewMatrix(); }
    glm::mat4 getPrevViewProjMatrix() const { return m_hasPrevViewProj ? m_prevViewProj : (getProjectionMatrix() * getViewMatrix()); }
    glm::vec3 getVelocity() const { return m_velocity; }

private:
    void updateVectors();

    glm::vec3 m_position;
    glm::vec3 m_front;
    glm::vec3 m_up;
    glm::vec3 m_right;
    glm::vec3 m_worldUp;

    glm::vec3 m_defaultPosition{ 0.0f, 1.0f, 3.5f };
    glm::vec3 m_defaultTarget{ 0.0f, 1.0f, 0.0f };
    float m_defaultFov = 45.0f;

    float m_yaw = -90.0f;
    float m_pitch = 0.0f;
    float m_sceneScale = 2.0f;
    float m_focalDistance = 2.0f;
    glm::vec3 m_centralTarget{ 0.0f, 1.0f, 0.0f };
    glm::vec3 m_orbitPivot{ 0.0f, 1.0f, 0.0f };
    float m_orbitRadius = 2.0f;
    bool m_orbiting = false;
    bool m_dynamicScaling = true; // Distance-adaptive movement speed (smooth approach to focus) [Default: true]
    float m_lookDistance = 0.0f;
    bool m_hasLookDistance = false;
    float m_baseSpeed = 3.0f;
    float m_minSpeed = 0.05f;
    float m_maxSpeed = 50.0f;
    float m_speed = 3.0f;
    float m_sensitivity = 0.1f;
    float m_fov = 45.0f;
    float m_aspect = 16.0f / 9.0f;
    float m_near = 0.1f;
    float m_far = 100.0f;
    bool m_adaptiveFov = true;

    bool m_moved = true;
    glm::vec3 m_velocity{ 0.0f };
    mutable glm::mat4 m_prevViewProj{ 1.0f };
    mutable glm::mat4 m_prevView{ 1.0f };
    mutable bool m_hasPrevViewProj = false;
    mutable glm::vec2 m_prevPixelJitter{ 0.0f };
    mutable bool m_hasPrevJitter = false;
};

} // namespace pathways
