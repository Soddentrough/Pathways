#include "core/Config.hpp"
#include "core/Engine.hpp"
#include "core/Logger.hpp"

#include <exception>

int main(int argc, char* argv[]) {
    try {
        pathways::Config config = pathways::Config::parse(argc, argv);

        pathways::Logger::info("==========================================================");
        pathways::Logger::info("  Pathways: Pure Vulkan 1.4 Real-Time Path Tracer Engine");
        pathways::Logger::info("  Hardware-Accelerated Ray Tracing & Multi-GPU Viewport");
        if (config.custom_resolution || config.headless) {
            pathways::Logger::info("  Target Resolution: {}x{} | SPP: {} | Max Bounces: {}",
                                   config.width, config.height, config.spp, config.max_bounces);
        } else {
            pathways::Logger::info("  Target Resolution: Auto (Native Display) | SPP: {} | Max Bounces: {}",
                                   config.spp, config.max_bounces);
        }
        pathways::Logger::info("  Mode: {} | Target Frame Budget: <{:.1f} ms",
                               config.headless ? "Headless Testing & Verification" : "Interactive Real-Time Viewport",
                               config.target_frame_time_ms);
        pathways::Logger::info("==========================================================");

        pathways::Engine engine(config);
        engine.run();

        engine.printExecutionSummary();
        auto stats = engine.getStats();
        return stats.validation_errors == 0 ? 0 : 1;

    } catch (const std::exception& e) {
        pathways::Logger::error("Fatal Engine Exception: {}", e.what());
        return 1;
    } catch (...) {
        pathways::Logger::error("Fatal Unknown Exception!");
        return 1;
    }
}
