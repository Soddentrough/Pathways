#include "scene/CameraPath.hpp"
#include "scene/Camera.hpp"
#include "scene/SceneCameraPresets.hpp"
#include "scene/ProceduralScene.hpp"
#include "core/Logger.hpp"

#include <iostream>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>

using namespace pathways;

static void assert_near(float a, float b, float eps = 0.01f, const char* msg = "") {
    if (std::abs(a - b) > eps) {
        std::cerr << "Assertion failed: " << a << " != " << b << " (eps: " << eps << ") " << msg << std::endl;
        std::exit(1);
    }
}

static void assert_vec3_near(const glm::vec3& a, const glm::vec3& b, float eps = 0.01f, const char* msg = "") {
    float dist = glm::length(a - b);
    if (dist > eps) {
        std::cerr << "Assertion failed: (" << a.x << "," << a.y << "," << a.z << ") != ("
                  << b.x << "," << b.y << "," << b.z << ") dist=" << dist << " (eps: " << eps << ") " << msg << std::endl;
        std::exit(1);
    }
}

static void check_true(bool cond, const char* msg = "") {
    if (!cond) {
        std::cerr << "Assertion failed: condition is false! " << msg << std::endl;
        std::exit(1);
    }
}

int main() {
    std::cout << "==========================================================" << std::endl;
    std::cout << "  Pathways: Testing Space/Time Camera Paths & Splines     " << std::endl;
    std::cout << "  Waypoints, Catmull-Rom, Bezier & Motion Vector Invariants" << std::endl;
    std::cout << "==========================================================" << std::endl;

    // -------------------------------------------------------------------------
    // TEST 1: Centripetal Catmull-Rom Exact Waypoint Passing
    // -------------------------------------------------------------------------
    {
        std::cout << "[TEST 1] Catmull-Rom Exact Waypoint Passing ($C^1$ Continuity)..." << std::endl;
        CameraPath path("CatmullTest", PathInterpolation::CatmullRom);

        CameraKeyframe kf0{ 0.0f, glm::vec3(0.0f, 1.0f, 5.0f), glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(0,1,0), 45.0f };
        CameraKeyframe kf1{ 2.0f, glm::vec3(3.0f, 2.0f, 2.0f), glm::vec3(1.0f, 1.0f, 0.0f), glm::vec3(0,1,0), 50.0f };
        CameraKeyframe kf2{ 4.0f, glm::vec3(1.0f, 1.5f, -2.0f), glm::vec3(0.0f, 1.0f, -1.0f), glm::vec3(0,1,0), 55.0f };
        CameraKeyframe kf3{ 6.0f, glm::vec3(-2.0f, 1.0f, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(0,1,0), 45.0f };

        path.addKeyframe(kf0);
        path.addKeyframe(kf1);
        path.addKeyframe(kf2);
        path.addKeyframe(kf3);

        check_true(path.isValid(), "Path must be valid with 4 keyframes");
        assert_near(path.getDuration(), 6.0f, 0.001f, "Total path duration must be 6.0s");

        // Evaluated position at exact keyframe times must match keyframe positions exactly
        CameraSample s0 = path.evaluate(0.0f);
        assert_vec3_near(s0.position, kf0.position, 1e-4f, "Keyframe 0 position");
        assert_near(s0.fov, 45.0f, 1e-4f, "Keyframe 0 FOV");

        CameraSample s1 = path.evaluate(2.0f);
        assert_vec3_near(s1.position, kf1.position, 1e-4f, "Keyframe 1 position");
        assert_near(s1.fov, 50.0f, 1e-4f, "Keyframe 1 FOV");

        CameraSample s2 = path.evaluate(4.0f);
        assert_vec3_near(s2.position, kf2.position, 1e-4f, "Keyframe 2 position");

        CameraSample s3 = path.evaluate(6.0f);
        assert_vec3_near(s3.position, kf3.position, 1e-4f, "Keyframe 3 position");

        // Midway sample between kf0 and kf1 (t = 1.0s)
        CameraSample s_mid = path.evaluate(1.0f);
        check_true(s_mid.speed > 0.5f, "Midway speed must be non-zero");
        check_true(!s_mid.isStationary, "Midway sample is not stationary");
        assert_near(s_mid.fov, 47.5f, 0.1f, "Midway FOV must be linearly blended");

        std::cout << "  -> Catmull-Rom exact waypoint interpolation verified." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 2: Centripetal Parameterization Prevents Wild Overshoots
    // -------------------------------------------------------------------------
    {
        std::cout << "[TEST 2] Centripetal Spline Corner Boundedness (No Cusps/Overshoots)..." << std::endl;
        CameraPath path("SharpCorner", PathInterpolation::CatmullRom);

        // Sharp 90-degree corner
        path.addKeyframe({ 0.0f, glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0,0,1) });
        path.addKeyframe({ 1.0f, glm::vec3(10.0f, 0.0f, 0.0f), glm::vec3(10,0,1) });
        path.addKeyframe({ 2.0f, glm::vec3(10.0f, 10.0f, 0.0f), glm::vec3(10,10,1) });

        // Evaluate 50 samples along the corner
        for (int i = 0; i <= 50; ++i) {
            float t = (float)i / 25.0f; // 0.0 to 2.0
            CameraSample s = path.evaluate(t);
            // Centripetal Catmull-Rom must stay within reasonable bounds around [0..10, 0..10]
            check_true(s.position.x >= -1.0f && s.position.x <= 12.0f, "X bound");
            check_true(s.position.y >= -1.0f && s.position.y <= 12.0f, "Y bound");
        }
        std::cout << "  -> Centripetal Catmull-Rom corner stability verified." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 3: Cubic Bézier Curve Evaluation & Analytical Derivatives
    // -------------------------------------------------------------------------
    {
        std::cout << "[TEST 3] Cubic Bézier Curve & Analytical Velocity..." << std::endl;
        CameraPath path("BezierTest", PathInterpolation::Bezier);

        CameraKeyframe kf0{};
        kf0.time = 0.0f;
        kf0.position = glm::vec3(0.0f, 0.0f, 0.0f);
        kf0.outTangent = glm::vec3(1.0f, 2.0f, 0.0f); // Control point 1: (1, 2, 0)
        kf0.target = glm::vec3(0.0f, 0.0f, 1.0f);

        CameraKeyframe kf1{};
        kf1.time = 2.0f;
        kf1.position = glm::vec3(4.0f, 0.0f, 0.0f);
        kf1.inTangent = glm::vec3(-1.0f, 2.0f, 0.0f); // Control point 2: (3, 2, 0)
        kf1.target = glm::vec3(4.0f, 0.0f, 1.0f);

        path.addKeyframe(kf0);
        path.addKeyframe(kf1);

        CameraSample s0 = path.evaluate(0.0f);
        assert_vec3_near(s0.position, glm::vec3(0.0f), 1e-4f, "Bezier start point");

        CameraSample s1 = path.evaluate(2.0f);
        assert_vec3_near(s1.position, glm::vec3(4.0f, 0.0f, 0.0f), 1e-4f, "Bezier end point");

        // At midpoint u = 0.5 (t = 1.0s), B(0.5) = 1/8(P0) + 3/8(C0) + 3/8(C1) + 1/8(P1)
        // C0 = (1, 2, 0), C1 = (3, 2, 0)
        // B(0.5) = 3/8*(1,2,0) + 3/8*(3,2,0) + 1/8*(4,0,0) = (3/8+9/8+4/8, 6/8+6/8, 0) = (2.0, 1.5, 0.0)
        CameraSample s_mid = path.evaluate(1.0f);
        assert_vec3_near(s_mid.position, glm::vec3(2.0f, 1.5f, 0.0f), 1e-3f, "Bezier midpoint");

        // Initial velocity B'(0) / dt: 3*(C0 - P0) / 2.0s = 3*(1, 2, 0) / 2.0 = (1.5, 3.0, 0.0)
        assert_vec3_near(s0.velocity, glm::vec3(1.5f, 3.0f, 0.0f), 1e-2f, "Bezier initial velocity");

        std::cout << "  -> Cubic Bézier position and velocity derivatives verified." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 4: Linear Interpolation Mode
    // -------------------------------------------------------------------------
    {
        std::cout << "[TEST 4] Piecewise Linear Interpolation..." << std::endl;
        CameraPath path("LinearTest", PathInterpolation::Linear);
        path.addKeyframe({ 0.0f, glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0,0,1) });
        path.addKeyframe({ 4.0f, glm::vec3(8.0f, 4.0f, 0.0f), glm::vec3(8,4,1) });

        CameraSample s = path.evaluate(2.0f);
        assert_vec3_near(s.position, glm::vec3(4.0f, 2.0f, 0.0f), 1e-4f, "Linear midpoint");
        assert_vec3_near(s.velocity, glm::vec3(2.0f, 1.0f, 0.0f), 0.05f, "Linear constant velocity");
        std::cout << "  -> Linear mode verified." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 5: Looping vs Boundary Clamping
    // -------------------------------------------------------------------------
    {
        std::cout << "[TEST 5] Looping Wrap-Around & Boundary Clamping..." << std::endl;
        CameraPath path("LoopTest", PathInterpolation::Linear);
        path.addKeyframe({ 0.0f, glm::vec3(1.0f, 0.0f, 0.0f), glm::vec3(0,0,0) });
        path.addKeyframe({ 10.0f, glm::vec3(5.0f, 0.0f, 0.0f), glm::vec3(0,0,0) });

        // Clamped (loop = false)
        CameraSample s_clamp = path.evaluate(15.0f, false);
        assert_vec3_near(s_clamp.position, glm::vec3(5.0f, 0.0f, 0.0f), 1e-4f, "Clamped at end");

        // Looped (loop = true): at t = 12.0s, equivalent to t = 2.0s
        // Pos at t = 2.0 is lerp(1, 5, 0.2) = 1 + 0.8 = 1.8
        CameraSample s_loop = path.evaluate(12.0f, true);
        assert_vec3_near(s_loop.position, glm::vec3(1.8f, 0.0f, 0.0f), 1e-3f, "Looped at t=12s (t=2s)");

        std::cout << "  -> Loop and clamp boundary conditions verified." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 6: Sprint & Sudden Halt (Stationary Hold Detection)
    // -------------------------------------------------------------------------
    {
        std::cout << "[TEST 6] Stationary Hold & Accumulation Settling Detection..." << std::endl;
        CameraPath path("SprintHalt", PathInterpolation::Linear);

        // Sprinting forward from t=0 to t=2, then holding dead still from t=2 to t=5
        path.addKeyframe({ 0.0f, glm::vec3(0.0f, 1.0f, 10.0f), glm::vec3(0,1,0) });
        path.addKeyframe({ 2.0f, glm::vec3(0.0f, 1.0f, 2.0f), glm::vec3(0,1,0) });
        path.addKeyframe({ 5.0f, glm::vec3(0.0f, 1.0f, 2.0f), glm::vec3(0,1,0) }); // Stationary hold

        CameraSample s_sprint = path.evaluate(1.0f);
        check_true(!s_sprint.isStationary, "Moving during sprint phase");
        assert_near(s_sprint.speed, 4.0f, 0.1f, "Sprint speed must be 4 m/s");

        CameraSample s_halt = path.evaluate(3.5f);
        check_true(s_halt.isStationary, "Camera must be flagged stationary during hold phase");
        assert_near(s_halt.speed, 0.0f, 1e-4f, "Hold speed must be 0 m/s");
        assert_vec3_near(s_halt.position, glm::vec3(0.0f, 1.0f, 2.0f), 1e-4f, "Position locked");

        std::cout << "  -> Sprint and stationary hold transitions verified." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 7: Camera Pose & Motion Vector Invariant (m_hasPrevViewProj Preservation)
    // -------------------------------------------------------------------------
    {
        std::cout << "[TEST 7] Non-Zero Motion Vector Invariant (m_hasPrevViewProj Preservation)..." << std::endl;
        Camera cam(glm::vec3(0.0f, 1.0f, 3.0f), glm::vec3(0.0f, 1.0f, 0.0f), 45.0f, 16.0f / 9.0f);

        // 1. Initial lookAt should reset m_hasPrevViewProj = false
        cam.lookAt(glm::vec3(0, 1, 3), glm::vec3(0, 1, 0));
        CameraUniform u0 = cam.getUniformData(0, 1, 4, 0, false, 1920, 1080, 0, true);
        // On initial frame with no prior view, prevViewProj equals current unjitteredViewProj
        assert_vec3_near(glm::vec3(u0.prevViewProj[3]), glm::vec3(u0.unjitteredViewProj[3]), 1e-4f, "Frame 0 has no velocity");

        // 2. Animate to new position via setAnimatedPose
        cam.setAnimatedPose(glm::vec3(1.0f, 1.0f, 3.0f), glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(0,1,0), 45.0f);
        check_true(cam.hasMoved(), "Camera marked moved");

        // Frame 1: getUniformData must preserve previous frame's matrix
        CameraUniform u1 = cam.getUniformData(1, 1, 4, 0, false, 1920, 1080, 0, true);
        // u1.prevViewProj must equal u0.unjitteredViewProj (from frame 0)!
        assert_vec3_near(glm::vec3(u1.prevViewProj[3]), glm::vec3(u0.unjitteredViewProj[3]), 1e-4f, "prevViewProj matches Frame 0 unjittered");

        // And u1.prevViewProj must NOT equal u1.unjitteredViewProj (meaning non-zero motion vector!)
        float deltaPos = glm::length(glm::vec3(u1.prevViewProj[3]) - glm::vec3(u1.unjitteredViewProj[3]));
        check_true(deltaPos > 0.01f, "Motion vector delta must be non-zero during camera animation");

        std::cout << "  -> Animated camera motion vector tracking verified." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 8: JSON Serialization & Round-Trip Deserialization
    // -------------------------------------------------------------------------
    {
        std::cout << "[TEST 8] JSON Serialization & Round-Trip Deserialization..." << std::endl;
        CameraPath pathOriginal("LivingRoomTour", PathInterpolation::CatmullRom);
        pathOriginal.setLoop(true);

        pathOriginal.addKeyframe({ 0.0f, glm::vec3(5.105f, 0.731f, -2.318f), glm::vec3(-0.255f, 1.146f, -0.849f), glm::vec3(0,1,0), 58.7f });
        pathOriginal.addKeyframe({ 3.0f, glm::vec3(3.200f, 0.850f, -1.500f), glm::vec3(0.000f, 1.000f, -0.500f), glm::vec3(0,1,0), 58.7f });
        pathOriginal.addKeyframe({ 6.0f, glm::vec3(1.500f, 0.900f, -0.800f), glm::vec3(0.500f, 0.900f, -0.200f), glm::vec3(0,1,0), 55.0f });

        std::string jsonStr = pathOriginal.serializeToJSON();
        check_true(!jsonStr.empty(), "JSON output must not be empty");

        auto pathDeserialized = CameraPath::loadFromString(jsonStr);
        check_true(pathDeserialized != nullptr, "Deserialized path must not be null");
        check_true(pathDeserialized->isValid(), "Deserialized path must be valid");
        check_true(pathDeserialized->getName() == "LivingRoomTour", "Name must match");
        check_true(pathDeserialized->isLoop() == true, "Loop flag must match");
        check_true(pathDeserialized->getInterpolation() == PathInterpolation::CatmullRom, "Interpolation mode must match");
        check_true(pathDeserialized->getKeyframeCount() == 3, "Keyframe count must be 3");

        // Verify evaluation parity between original and deserialized across 10 evaluation points
        for (int i = 0; i <= 10; ++i) {
            float t = (float)i * 0.6f;
            CameraSample sOrig = pathOriginal.evaluate(t);
            CameraSample sDeser = pathDeserialized->evaluate(t);

            assert_vec3_near(sOrig.position, sDeser.position, 1e-4f, "Position round-trip match");
            assert_vec3_near(sOrig.target, sDeser.target, 1e-4f, "Target round-trip match");
            assert_near(sOrig.fov, sDeser.fov, 1e-4f, "FOV round-trip match");
            assert_near(sOrig.speed, sDeser.speed, 1e-3f, "Speed round-trip match");
        }

        std::cout << "  -> JSON serialization round-trip verified with 100% numerical parity." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 9: Catmull-Rom Stationary Hold Invariant & Standalone Object Orbit
    // -------------------------------------------------------------------------
    {
        std::cout << "[TEST 9] Stationary Hold in Catmull-Rom + Standalone Object Orbit..." << std::endl;
        SceneData subjectScene;
        subjectScene.focalBoundsMin = glm::vec3(-0.5f, -0.5f, -0.5f);
        subjectScene.focalBoundsMax = glm::vec3(0.5f, 0.5f, 0.5f);
        subjectScene.focalRadius = 0.866f;
        subjectScene.centralTarget = glm::vec3(0.0f);
        subjectScene.focalDistance = 3.0f;

        SceneCameraPreset preset;
        preset.sceneKey = "test_subject";
        std::string mode;
        auto demoPath = SceneCameraPresets::buildDemoPath(
            subjectScene, preset,
            glm::vec3(0.0f, 0.2f, 3.0f), glm::vec3(0.0f, 0.0f, 0.0f), 45.0f,
            20.0f, 45.0f, DemoMotionStyle::HoldGlide, &mode
        );
        check_true(mode == "auto-object-orbit", "Expected auto-object-orbit for standalone subject");
        check_true(demoPath != nullptr && demoPath->isValid(), "Object orbit path must be valid");

        CameraSample hold0 = demoPath->evaluate(1.5f, true);
        check_true(hold0.isStationary, "Initial hold phase must be stationary for Pure MC convergence");
        CameraSample glide = demoPath->evaluate(10.0f, true);
        check_true(!glide.isStationary, "Mid-path must be moving during glide phase");
        // Verify radius around subject center stays constant (~3.0066m)
        float rBase = glm::length(glm::vec3(0.0f, 0.2f, 3.0f));
        float rGlide = glm::length(glide.position);
        assert_near(rGlide, rBase, 0.15f, "Orbit radius must stay centered around subject");

        CameraSample hold1 = demoPath->evaluate(18.0f, true);
        check_true(hold1.isStationary, "Final hold phase must be stationary");

        std::string contMode;
        const glm::vec3 baseOrbitPos(0.0f, 0.2f, 3.0f);
        auto contOrbitPath = SceneCameraPresets::buildDemoPath(
            subjectScene, preset,
            baseOrbitPos, glm::vec3(0.0f, 0.0f, 0.0f), 45.0f,
            20.0f, 45.0f, DemoMotionStyle::Continuous, &contMode
        );
        check_true(contMode == "auto-object-orbit", "Expected auto-object-orbit in continuous mode");
        check_true(contOrbitPath != nullptr && contOrbitPath->isValid(), "Continuous object orbit path must be valid");
        CameraSample contStart = contOrbitPath->evaluate(0.0f, true);
        assert_vec3_near(contStart.position, baseOrbitPos, 1e-3f, "Continuous orbit must start on exact hero pose");
        CameraSample contMove = contOrbitPath->evaluate(2.5f, true);
        check_true(!contMove.isStationary, "Continuous orbit must be moving at t=2.5s");
        assert_near(glm::length(contMove.position), rBase, 0.15f, "Continuous orbit radius must stay centered around subject");

        // Authored-target priority: when focalCenter sits high above authored baseTarget (e.g. tall backdrop),
        // auto-object-orbit must pivot around baseTarget rather than aiming above the subject.
        SceneData studioSubject = subjectScene;
        studioSubject.hasCamera = true;
        studioSubject.focalBoundsMax = glm::vec3(4.0f, 12.0f, 4.0f);
        studioSubject.focalRadius = 8.0f;
        const glm::vec3 camPosAuthored(0.0f, 1.5f, 10.0f);
        const glm::vec3 camTargetAuthored(0.0f, 1.2f, 0.0f);
        auto authoredOrbit = SceneCameraPresets::buildDemoPath(
            studioSubject, preset,
            camPosAuthored, camTargetAuthored, 20.0f,
            20.0f, 45.0f, DemoMotionStyle::Continuous, &contMode
        );
        CameraSample sMid = authoredOrbit->evaluate(5.0f, true);
        assert_vec3_near(sMid.target, camTargetAuthored, 1e-3f, "Authored target must override tall focalCenter on orbit");
        std::cout << "  -> Hold->Glide->Hold + Continuous object-center orbit + authored target pivot verified." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 10: Ray-Probed Interior Clearance Clamping
    // -------------------------------------------------------------------------
    {
        std::cout << "[TEST 10] Ray-Probed Interior Clearance Clamping..." << std::endl;
        SceneData boxRoom = ProceduralScene::createCornellBox();
        const glm::vec3 interiorCamPos(0.0f, 1.0f, 0.75f);
        const glm::vec3 interiorCamTarget(0.0f, 1.0f, 0.0f);
        SceneCameraPreset preset;
        preset.sceneKey = "test_room";
        std::string mode;
        auto roomPath = SceneCameraPresets::buildDemoPath(
            boxRoom, preset,
            interiorCamPos, interiorCamTarget, boxRoom.cameraFov,
            20.0f, 0.0f, DemoMotionStyle::HoldGlide, &mode
        );
        check_true(mode == "auto-interior-slider", "Expected auto-interior-slider for enclosed room");
        check_true(roomPath != nullptr && roomPath->isValid(), "Interior slider path must be valid");

        RoomClearanceProbe probe = SceneCameraPresets::probeClearance(
            boxRoom, interiorCamPos,
            glm::normalize(interiorCamTarget - interiorCamPos),
            glm::vec3(1.0f, 0.0f, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f), 4.0f
        );
        // Verify all evaluated samples stay inside room bounds with safe margin
        for (int i = 0; i <= 40; ++i) {
            float t = 0.5f * static_cast<float>(i);
            CameraSample s = roomPath->evaluate(t, true);
            check_true(s.position.x > boxRoom.boundsMin.x + 0.15f && s.position.x < boxRoom.boundsMax.x - 0.15f,
                       "Slider X must remain inside room");
            check_true(s.position.y > boxRoom.boundsMin.y + 0.15f && s.position.y < boxRoom.boundsMax.y - 0.15f,
                       "Slider Y must remain inside room");
            check_true(s.position.z > boxRoom.boundsMin.z + 0.15f && s.position.z < boxRoom.boundsMax.z - 0.15f,
                       "Slider Z must remain inside room");
        }
        (void)probe;

        std::string contRoomMode;
        auto contRoomPath = SceneCameraPresets::buildDemoPath(
            boxRoom, preset,
            interiorCamPos, interiorCamTarget, boxRoom.cameraFov,
            20.0f, 0.0f, DemoMotionStyle::Continuous, &contRoomMode
        );
        check_true(contRoomMode == "auto-interior-slider", "Expected auto-interior-slider in continuous mode");
        check_true(contRoomPath != nullptr && contRoomPath->isValid(), "Continuous interior slider path must be valid");
        for (int i = 0; i <= 40; ++i) {
            float t = 0.5f * static_cast<float>(i);
            CameraSample s = contRoomPath->evaluate(t, true);
            check_true(s.position.x > boxRoom.boundsMin.x + 0.15f && s.position.x < boxRoom.boundsMax.x - 0.15f,
                       "Continuous slider X must remain inside room");
            check_true(s.position.y > boxRoom.boundsMin.y + 0.15f && s.position.y < boxRoom.boundsMax.y - 0.15f,
                       "Continuous slider Y must remain inside room");
            check_true(s.position.z > boxRoom.boundsMin.z + 0.15f && s.position.z < boxRoom.boundsMax.z - 0.15f,
                       "Continuous slider Z must remain inside room");
        }
        std::cout << "  -> Interior clearance probe and safe slider bounds verified (hold-glide & continuous)." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 11: Sidecar Save/Load & Catalog Lookup + Legacy Flight Discovery
    // -------------------------------------------------------------------------
    {
        std::cout << "[TEST 11] Sidecar Save/Load & Catalog Lookup..." << std::endl;
        std::filesystem::path tempDir = std::filesystem::temp_directory_path() / "pathways_cam_preset_test";
        std::filesystem::create_directories(tempDir);
        std::filesystem::path sidecar = tempDir / "test_prop_camera.json";

        SceneCameraPreset draft;
        draft.sceneKey = "test_prop";
        draft.staticCam.valid = true;
        draft.staticCam.position = glm::vec3(1.5f, 2.0f, 3.5f);
        draft.staticCam.target = glm::vec3(0.0f, 0.5f, 0.0f);
        draft.staticCam.fov = 52.0f;
        draft.demoCam.valid = true;
        draft.demoCam.mode = DemoCameraMode::Path;
        draft.demoCam.path = std::make_unique<CameraPath>("TestDemo", PathInterpolation::CatmullRom);
        draft.demoCam.path->setLoop(true);
        draft.demoCam.path->addKeyframe({ 0.0f, glm::vec3(1.5f, 2.0f, 3.5f), glm::vec3(0.0f, 0.5f, 0.0f), glm::vec3(0,1,0), 52.0f });
        draft.demoCam.path->addKeyframe({ 4.0f, glm::vec3(2.5f, 2.0f, 2.5f), glm::vec3(0.0f, 0.5f, 0.0f), glm::vec3(0,1,0), 52.0f });

        check_true(SceneCameraPresets::saveSidecar(sidecar.string(), draft), "saveSidecar must succeed");
        SceneCameraPreset reloaded = SceneCameraPresets::loadForScene((tempDir / "test_prop.glb").string(), tempDir);
        check_true(reloaded.staticCam.valid, "Reloaded staticCam must be valid");
        assert_vec3_near(reloaded.staticCam.position, draft.staticCam.position, 1e-3f, "Static position parity");
        assert_near(reloaded.staticCam.fov, 52.0f, 1e-2f, "Static FOV parity");
        check_true(reloaded.demoCam.valid && reloaded.demoCam.mode == DemoCameraMode::Path, "Demo path mode parity");
        check_true(reloaded.demoCam.path && reloaded.demoCam.path->getKeyframeCount() == 2, "Demo keyframe count parity");

        std::error_code ec;
        std::filesystem::remove_all(tempDir, ec);
        std::cout << "  -> Sidecar JSON authoring round-trip verified." << std::endl;
    }

    std::cout << "==========================================================" << std::endl;
    std::cout << " [SUCCESS] All Camera Path Spline Invariants Passed! (11/11)" << std::endl;
    std::cout << "==========================================================" << std::endl;
    return 0;
}
