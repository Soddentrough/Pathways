#include "scene/Camera.hpp"
#include <algorithm>
#include <cmath>

namespace pathways {

Camera::Camera(glm::vec3 position, glm::vec3 target, float fov, float aspect)
    : m_position(position), m_worldUp(0.0f, 1.0f, 0.0f),
      m_defaultPosition(position), m_defaultTarget(target), m_defaultFov(fov),
      m_fov(fov), m_aspect(aspect) {

    m_focalDistance = glm::length(target - position);
    if (m_focalDistance < 0.1f) m_focalDistance = 2.0f;
    m_centralTarget = target;

    glm::vec3 direction = glm::normalize(target - position);
    m_pitch = glm::degrees(std::asin(std::clamp(direction.y, -0.999f, 0.999f)));
    m_yaw = glm::degrees(std::atan2(direction.z, direction.x));

    updateVectors();
}

void Camera::setAspect(float aspect) {
    if (std::abs(m_aspect - aspect) > 0.001f) {
        if (m_adaptiveFov && (aspect < 1.05f || m_aspect < 1.05f)) {
            adaptFovForAspect(aspect);
        } else {
            m_aspect = aspect;
            m_moved = true;
        }
    }
}

void Camera::adaptFovForAspect(float aspect) {
    float prevAspect = m_aspect;
    m_aspect = aspect;
    if (m_adaptiveFov) {
        if (aspect < 1.05f) {
            // Portrait mode: preserve horizontal framing to prevent clipping Cornell box walls.
            // Cornell box spans x in [-1, +1]. At z=3.4 distance, half-width span is z * tan(half_fov_x).
            // A horizontal half-angle of 28 degrees gives a visible span of 3.4 * tan(28 deg) = 1.80,
            // which comfortably frames the Cornell box with ~25% margin on both sides.
            float targetHalfHorizAngleRad = glm::radians(28.0f);
            float halfFovYRad = std::atan(std::tan(targetHalfHorizAngleRad) / aspect);
            float adaptedFovY = glm::degrees(halfFovYRad) * 2.0f;
            m_fov = std::clamp(adaptedFovY, 45.0f, 90.0f);
        } else {
            // In landscape mode (16:9, 16:10, 21:9, 32:9), preserve authored vertical FOV.
            // Under standard Hor+ perspective projection, horizontal FOV expands proportionally
            // with aspect ratio (tan(halfFovX) = aspect * tan(halfFovY)), avoiding clipping or unwanted zoom.
            // Only restore default baseline FOV if returning from portrait mode.
            if (prevAspect < 1.05f && m_defaultFov > 0.0f) {
                m_fov = m_defaultFov;
            }
        }
    }
    m_moved = true;
}

void Camera::setFov(float fov) {
    if (std::abs(m_fov - fov) > 0.01f) {
        m_fov = fov;
        m_defaultFov = fov;
        m_moved = true;
    }
}

void Camera::setSceneScale(float sceneRadius, float focalDistance, glm::vec3 centralTarget) {
    m_sceneScale = std::max(sceneRadius, 0.05f);
    m_focalDistance = (focalDistance > 0.01f) ? focalDistance : m_sceneScale;
    m_centralTarget = centralTarget;
    m_hasLookDistance = false;
    m_lookDistance = 0.0f;

    // Constant Half-Distance Time Law:
    // Move half the distance to the central object in T_half = 2.0 seconds:
    // v_base = D / (2 * T_half) = 0.25 * D
    // Near a cup (D=0.85m), v_base = ~0.21 m/s (moves 3.4mm/frame, precise centering)
    // Near a car (D=11-17m), v_base = ~2.7-4.4 m/s (natural vehicle walkthrough)
    // In vast scenes / distant dragon (D=80m), v_base = ~20 m/s (smooth, prompt relocation)
    float baseRate = 0.25f; // s^-1 (closes half the distance in 2.0 seconds)
    m_baseSpeed = std::clamp(m_focalDistance * baseRate, 0.05f, 100.0f);
    m_speed = m_baseSpeed;
    m_minSpeed = std::max(m_baseSpeed * 0.02f, 0.005f);
    m_maxSpeed = std::min(m_baseSpeed * 30.0f, 500.0f);

    // Adapt near and far clipping planes proportionally
    m_near = std::clamp(m_sceneScale * 0.001f, 0.001f, 0.1f);
    m_far = std::max(m_sceneScale * 50.0f, 200.0f);
    m_moved = true;
}

void Camera::setLookDistance(float dist) {
    m_lookDistance = std::max(dist, 0.05f);
    m_hasLookDistance = true;
}

float Camera::getCurrentTargetDistance() const {
    if (m_hasLookDistance && m_lookDistance > 0.001f) {
        constexpr float minD = 0.05f;
        return std::max(m_lookDistance, minD);
    }
    float dist = glm::length(m_centralTarget - m_position);
    float minD = std::max(0.05f, 0.02f * m_sceneScale);
    return std::max(dist, minD);
}

float Camera::getEffectiveSpeed(bool sprint, bool crawl, bool applyDynamicScaling) const {
    float distFactor = 1.0f;
    if (applyDynamicScaling && m_dynamicScaling) {
        float currentDist = getCurrentTargetDistance();
        float distRatio = (m_focalDistance > 0.01f) ? (currentDist / m_focalDistance) : 1.0f;
        distFactor = std::clamp(distRatio, 0.15f, 5.0f);
    }

    float gearMultiplier = 1.0f;
    if (crawl) {
        gearMultiplier = 0.25f; // Precision crawl gear for micro-centering
    } else if (sprint) {
        gearMultiplier = 3.0f;  // Sprint relocation gear
    }

    return std::clamp(m_speed * distFactor * gearMultiplier, m_minSpeed * 0.1f, m_maxSpeed * 3.0f);
}

void Camera::focusOnTarget(glm::vec3 target, float targetRadius) {
    glm::vec3 dir = m_position - target;
    float currentDist = glm::length(dir);
    if (currentDist < 0.001f) {
        dir = glm::vec3(0.0f, 0.5f, 1.0f);
        currentDist = 1.0f;
    }
    dir = glm::normalize(dir);

    float desiredDist = (targetRadius > 0.01f) ? (targetRadius * 2.5f) : m_focalDistance;
    lookAt(target + dir * desiredDist, target);
    m_hasLookDistance = false;
    m_lookDistance = 0.0f;
    m_speed = m_baseSpeed;
    m_moved = true;
}

void Camera::adjustSpeedByWheel(float wheelDelta) {
    if (wheelDelta > 0.0f) {
        m_speed = std::min(m_speed * 1.25f, m_maxSpeed);
    } else if (wheelDelta < 0.0f) {
        m_speed = std::max(m_speed / 1.25f, m_minSpeed);
    }
}

void Camera::setSpeed(float speed) {
    m_speed = std::clamp(speed, m_minSpeed, m_maxSpeed);
}

void Camera::setSensitivity(float sens) {
    m_sensitivity = std::clamp(sens, 0.01f, 2.0f);
}

void Camera::resetToDefault() {
    lookAt(m_defaultPosition, m_defaultTarget);
    setFov(m_defaultFov);
    m_hasLookDistance = false;
    m_lookDistance = 0.0f;
    m_speed = m_baseSpeed;
}

void Camera::update(float deltaTime) {
    if (deltaTime <= 0.0f) {
        return;
    }

    // Camera velocity damping and perceptible movement thresholding (R1).
    // If camera was actively moved this frame (m_moved == true), velocity is actively driven
    // and must not be decayed. Damping applies only when un-driven to eliminate residual coasting (< 50 ms).
    if (!m_moved) {
        constexpr float VELOCITY_THRESHOLD = 0.001f;
        if (glm::length(m_velocity) > VELOCITY_THRESHOLD) {
            float decay = 30.0f;
            float alpha = 1.0f - std::exp(-decay * deltaTime);
            m_velocity = glm::mix(m_velocity, glm::vec3(0.0f), alpha);
            if (glm::length(m_velocity) <= VELOCITY_THRESHOLD) {
                m_velocity = glm::vec3(0.0f);
            }
        } else {
            m_velocity = glm::vec3(0.0f);
        }
    }
}

void Camera::setPose(const glm::vec3& position, float yaw, float pitch) {
    m_position = position;
    m_yaw = yaw;
    m_pitch = std::clamp(pitch, -89.0f, 89.0f);
    updateVectors();
    m_moved = true;
}

void Camera::lookAt(glm::vec3 position, glm::vec3 target, glm::vec3 up) {
    m_position = position;
    m_worldUp = up;
    m_velocity = glm::vec3(0.0f);
    glm::vec3 direction = glm::normalize(target - position);
    m_pitch = glm::degrees(std::asin(std::clamp(direction.y, -0.999f, 0.999f)));
    m_yaw = glm::degrees(std::atan2(direction.z, direction.x));
    float dist = glm::length(target - position);
    if (dist > 0.05f) {
        m_focalDistance = dist;
    }
    m_centralTarget = target;
    updateVectors();
    m_moved = true;
    m_hasPrevViewProj = false;
    m_hasPrevJitter = false;
    m_prevPixelJitter = glm::vec2(0.0f);
}

void Camera::setAnimatedPose(const glm::vec3& position, const glm::vec3& target, const glm::vec3& up, float fov) {
    m_position = position;
    m_worldUp = up;
    m_velocity = glm::vec3(0.0f);
    glm::vec3 direction = glm::normalize(target - position);
    m_pitch = glm::degrees(std::asin(std::clamp(direction.y, -0.999f, 0.999f)));
    m_yaw = glm::degrees(std::atan2(direction.z, direction.x));
    float dist = glm::length(target - position);
    if (dist > 0.05f) {
        m_focalDistance = dist;
    }
    m_centralTarget = target;
    if (fov > 1.0f && fov < 170.0f) {
        m_fov = fov;
    }
    updateVectors();
    m_moved = true;
    // NOTE: Intentionally do NOT clear m_hasPrevViewProj!
    // Preserves m_prevViewProj from previous frame for exact non-zero motion vectors.
}

void Camera::updateVectors() {
    glm::vec3 front;
    front.x = std::cos(glm::radians(m_yaw)) * std::cos(glm::radians(m_pitch));
    front.y = std::sin(glm::radians(m_pitch));
    front.z = std::sin(glm::radians(m_yaw)) * std::cos(glm::radians(m_pitch));
    m_front = glm::normalize(front);

    m_right = glm::normalize(glm::cross(m_front, m_worldUp));
    m_up = glm::normalize(glm::cross(m_right, m_front));
}

void Camera::startOrbit(glm::vec3 pivot) {
    m_orbitPivot = pivot;
    float dist = glm::length(m_position - pivot);
    m_orbitRadius = std::max(dist, 0.05f);
    m_orbiting = true;
}

void Camera::endOrbit() {
    m_orbiting = false;
}

void Camera::processFpsInput(float forward, float strafe, float vertical, float deltaTime, bool sprint, bool crawl, bool arcStrafe, bool applyDynamicScaling, float analogSpeedScale) {
    if (deltaTime <= 0.0f) {
        return;
    }

    if (std::abs(forward) < 0.001f && std::abs(strafe) < 0.001f && std::abs(vertical) < 0.001f) {
        m_velocity = glm::vec3(0.0f);
        return;
    }

    if (arcStrafe && m_orbiting) {
        glm::vec3 prevPos = m_position;
        // Arc-strafe / turntable orbit around m_orbitPivot
        glm::vec3 r = m_position - m_orbitPivot;
        float currentDist = glm::length(r);
        if (currentDist < 0.01f) {
            r = -m_front * std::max(m_orbitRadius, 0.5f);
            currentDist = glm::length(r);
        }

        float speed = getEffectiveSpeed(sprint, crawl, applyDynamicScaling) * analogSpeedScale;
        float angularSpeed = speed / currentDist; // Constant angular rate from half-distance law

        // 1. Horizontal arc strafe (A / D) around world up
        if (std::abs(strafe) > 0.001f) {
            float angle = strafe * angularSpeed * deltaTime;
            glm::mat4 rotY = glm::rotate(glm::mat4(1.0f), angle, m_worldUp);
            r = glm::vec3(rotY * glm::vec4(r, 0.0f));
        }

        // 2. Vertical elevation arc (Space/E up, C/Q down) around m_right
        if (std::abs(vertical) > 0.001f) {
            float vAngle = -vertical * angularSpeed * deltaTime;
            glm::mat4 rotRight = glm::rotate(glm::mat4(1.0f), vAngle, m_right);
            glm::vec3 candidateR = glm::vec3(rotRight * glm::vec4(r, 0.0f));

            // Clamp pitch to [-85 deg, +85 deg] to prevent gimbal inversion
            glm::vec3 candDir = glm::normalize(candidateR);
            float pitchRad = std::asin(std::clamp(candDir.y, -0.996f, 0.996f));
            if (std::abs(glm::degrees(pitchRad)) <= 85.0f) {
                r = candidateR;
            }
        }

        // 3. Radial dolly (W forward / S backward)
        if (std::abs(forward) > 0.001f) {
            float minDist = std::max(0.05f, 0.02f * m_sceneScale);
            currentDist = std::max(currentDist - forward * speed * deltaTime, minDist);
            r = glm::normalize(r) * currentDist;
            m_orbitRadius = currentDist;
        }

        m_position = m_orbitPivot + r;

        // Keep camera facing directly at pivot
        glm::vec3 dir = glm::normalize(m_orbitPivot - m_position);
        m_pitch = glm::degrees(std::asin(std::clamp(dir.y, -0.999f, 0.999f)));
        m_yaw = glm::degrees(std::atan2(dir.z, dir.x));
        updateVectors();
        m_velocity = (m_position - prevPos) / deltaTime;
        m_moved = true;
        return;
    }

    // Standard FPS movement (supports analog magnitude scaling and unit diagonal clamp)
    glm::vec3 moveDir = m_front * forward + m_right * strafe + m_worldUp * vertical;
    float moveLen = glm::length(moveDir);
    if (moveLen > 0.001f) {
        float inputMag = std::min(moveLen, 1.0f);
        glm::vec3 dir = moveDir / moveLen;
        float currentSpeed = getEffectiveSpeed(sprint, crawl, applyDynamicScaling) * inputMag * analogSpeedScale;
        m_velocity = dir * currentSpeed;
        m_position += dir * (currentSpeed * deltaTime);
        m_moved = true;
    } else {
        m_velocity = glm::vec3(0.0f);
    }
}

void Camera::processKeyboard(char direction, float deltaTime) {
    if (deltaTime <= 0.0f) return;
    float velocity = getEffectiveSpeed(false, false) * deltaTime;
    glm::vec3 prevPos = m_position;

    if (direction == 'W' || direction == 'w') m_position += m_front * velocity;
    if (direction == 'S' || direction == 's') m_position -= m_front * velocity;
    if (direction == 'A' || direction == 'a') m_position -= m_right * velocity;
    if (direction == 'D' || direction == 'd') m_position += m_right * velocity;
    if (direction == 'E' || direction == 'e') m_position += m_worldUp * velocity;
    if (direction == 'Q' || direction == 'q') m_position -= m_worldUp * velocity;

    float distMoved = glm::length(m_position - prevPos);
    if (distMoved > 0.001f) {
        m_velocity = (m_position - prevPos) / deltaTime;
        m_moved = true;
    } else {
        m_velocity = glm::vec3(0.0f);
    }
}

void Camera::processMouseMovement(float xoffset, float yoffset, bool orbit) {
    if (std::abs(xoffset) < 0.0001f && std::abs(yoffset) < 0.0001f) {
        return;
    }

    xoffset *= m_sensitivity;
    yoffset *= m_sensitivity;

    if (orbit && m_orbiting) {
        glm::vec3 r = m_position - m_orbitPivot;
        float currentDist = glm::length(r);
        if (currentDist < 0.01f) {
            r = -m_front * std::max(m_orbitRadius, 0.5f);
        }

        // Orbit horizontally
        float angleH = -glm::radians(xoffset);
        glm::mat4 rotY = glm::rotate(glm::mat4(1.0f), angleH, m_worldUp);
        r = glm::vec3(rotY * glm::vec4(r, 0.0f));

        // Orbit vertically
        float angleV = glm::radians(yoffset);
        glm::mat4 rotRight = glm::rotate(glm::mat4(1.0f), angleV, m_right);
        glm::vec3 candidateR = glm::vec3(rotRight * glm::vec4(r, 0.0f));

        glm::vec3 candDir = glm::normalize(candidateR);
        float pitchRad = std::asin(std::clamp(candDir.y, -0.996f, 0.996f));
        if (std::abs(glm::degrees(pitchRad)) <= 85.0f) {
            r = candidateR;
        }

        m_position = m_orbitPivot + r;
        glm::vec3 dir = glm::normalize(m_orbitPivot - m_position);
        m_pitch = glm::degrees(std::asin(std::clamp(dir.y, -0.999f, 0.999f)));
        m_yaw = glm::degrees(std::atan2(dir.z, dir.x));
        updateVectors();
        m_moved = true;
        return;
    }

    m_yaw += xoffset;
    m_pitch -= yoffset; // Inverted for standard FPS mouse look

    m_pitch = std::clamp(m_pitch, -89.0f, 89.0f);
    updateVectors();
    m_moved = true;
}

void Camera::processGamepadLook(float yawDegrees, float pitchDegrees, bool orbit) {
    if (std::abs(yawDegrees) < 0.0001f && std::abs(pitchDegrees) < 0.0001f) {
        return;
    }

    if (orbit && m_orbiting) {
        glm::vec3 r = m_position - m_orbitPivot;
        float currentDist = glm::length(r);
        if (currentDist < 0.01f) {
            r = -m_front * std::max(m_orbitRadius, 0.5f);
        }

        // Orbit horizontally
        float angleH = -glm::radians(yawDegrees);
        glm::mat4 rotY = glm::rotate(glm::mat4(1.0f), angleH, m_worldUp);
        r = glm::vec3(rotY * glm::vec4(r, 0.0f));

        // Orbit vertically
        float angleV = glm::radians(pitchDegrees);
        glm::mat4 rotRight = glm::rotate(glm::mat4(1.0f), angleV, m_right);
        glm::vec3 candidateR = glm::vec3(rotRight * glm::vec4(r, 0.0f));

        glm::vec3 candDir = glm::normalize(candidateR);
        float pitchRad = std::asin(std::clamp(candDir.y, -0.996f, 0.996f));
        if (std::abs(glm::degrees(pitchRad)) <= 85.0f) {
            r = candidateR;
        }

        m_position = m_orbitPivot + r;
        glm::vec3 dir = glm::normalize(m_orbitPivot - m_position);
        m_pitch = glm::degrees(std::asin(std::clamp(dir.y, -0.999f, 0.999f)));
        m_yaw = glm::degrees(std::atan2(dir.z, dir.x));
        updateVectors();
        m_moved = true;
        return;
    }

    m_yaw += yawDegrees;
    m_pitch -= pitchDegrees;

    m_pitch = std::clamp(m_pitch, -89.0f, 89.0f);
    updateVectors();
    m_moved = true;
}

glm::mat4 Camera::getViewMatrix() const {
    return glm::lookAt(m_position, m_position + m_front, m_up);
}

glm::mat4 Camera::getProjectionMatrix() const {
    glm::mat4 proj = glm::perspective(glm::radians(m_fov), m_aspect, m_near, m_far);
    proj[1][1] *= -1.0f; // Vulkan Y-flip
    return proj;
}

CameraUniform Camera::getUniformData(uint32_t frameIndex, uint32_t spp, uint32_t maxBounces, uint32_t flags,
                                     bool enableTaa, uint32_t width, uint32_t height, uint32_t phaseOffset,
                                     bool updatePrev, uint32_t jitterSequenceLength) const {
    CameraUniform ubo{};
    glm::mat4 view = getViewMatrix();
    glm::mat4 proj = getProjectionMatrix();
    glm::mat4 unjitteredProj = proj;
    glm::mat4 unjitteredViewProj = unjitteredProj * view;

    glm::vec2 pixelJitter(0.0f);
    glm::vec2 ndcJitter(0.0f);
    if (enableTaa && width > 0 && height > 0) {
        flags |= (1u << 21); // bit 21: TAA active flag
        pixelJitter = getHaltonJitter(frameIndex + phaseOffset, jitterSequenceLength);
        ndcJitter.x = (2.0f * pixelJitter.x) / static_cast<float>(width);
        ndcJitter.y = (2.0f * pixelJitter.y) / static_cast<float>(height);

        // Subpixel projection jitter offset in Vulkan clip space
        proj[2][0] += ndcJitter.x;
        proj[2][1] += ndcJitter.y;
    }

    ubo.viewInverse = glm::inverse(view);
    ubo.projInverse = glm::inverse(proj);
    const bool hadPrevHistory = m_hasPrevViewProj;
    ubo.unjitteredViewProj = unjitteredViewProj;
    ubo.prevViewProj = m_hasPrevViewProj ? m_prevViewProj : unjitteredViewProj;
    if (updatePrev) {
        m_prevViewProj = unjitteredViewProj; // Store unjittered for velocity estimation
        m_prevView = view;
        m_hasPrevViewProj = true;
    }

    ubo.position = glm::vec4(m_position, 1.0f);
    ubo.viewParams = glm::vec4(m_fov, m_aspect, m_near, m_far);
    ubo.frameIndex = frameIndex;
    ubo.spp = spp;
    ubo.maxBounces = maxBounces;
    ubo.flags = flags;
    ubo.jitterOffset = glm::vec4(pixelJitter.x, pixelJitter.y, ndcJitter.x, ndcJitter.y);
    const glm::vec2 prevJit = (enableTaa && m_hasPrevJitter && hadPrevHistory) ? m_prevPixelJitter : pixelJitter;
    ubo.prevJitterOffset = glm::vec4(prevJit.x, prevJit.y, pixelJitter.x - prevJit.x, pixelJitter.y - prevJit.y);
    if (updatePrev) {
        m_prevPixelJitter = pixelJitter;
        m_hasPrevJitter = enableTaa;
    }

    return ubo;
}

void Camera::advanceFrame() {
    glm::mat4 view = getViewMatrix();
    glm::mat4 unjitteredProj = getProjectionMatrix();
    m_prevViewProj = unjitteredProj * view;
    m_prevView = view;
    m_hasPrevViewProj = true;
}

void Camera::shiftOrigin(const glm::vec3& originDelta) {
    m_position -= originDelta;
    m_centralTarget -= originDelta;
    m_orbitPivot -= originDelta;
    m_defaultPosition -= originDelta;
    m_defaultTarget -= originDelta;
    if (m_hasPrevViewProj) {
        const glm::mat4 shift = glm::translate(glm::mat4(1.0f), originDelta);
        m_prevView = m_prevView * shift;
        m_prevViewProj = m_prevViewProj * shift;
    }
}

} // namespace pathways
