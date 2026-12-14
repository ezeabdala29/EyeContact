#pragma once
// Persistent application settings (settings.ini next to the executable).
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

#include "core/Pipeline.hpp"

namespace ec {

struct OverlayOptions {
    bool iris = true;
    bool eyelids = true;
    bool target = true;
    bool glare = true;
    bool mesh = false;
};

struct AppConfig {
    PipelineSettings pipeline;
    InferenceDevice device = InferenceDevice::Auto;
    int cameraIndex = 0;
    int resolution = 0;  // 0 = 1280x720, 1 = 1920x1080, 2 = 640x480
    int fps = 30;
    bool calibrated = false;
    std::array<cv::Point2f, 2> calibration{cv::Point2f(0, 0), cv::Point2f(0, 0)};
    bool debugOverlay = false;
    OverlayOptions overlay;
    bool showCleanWindow = true;

    // True when any setting the worker uses differs.
    [[nodiscard]] bool workerSettingsDiffer(const AppConfig& o) const {
        const auto &a = pipeline.gaze, &b = o.pipeline.gaze;
        const auto &c = pipeline.deglare, &d = o.pipeline.deglare;
        return a.enabled != b.enabled || a.mode != b.mode || a.intensity != b.intensity || a.earThreshold != b.earThreshold ||
               a.headPoseCompensation != b.headPoseCompensation || a.userOffset != b.userOffset || a.catchlight != b.catchlight || a.neural != b.neural ||
               c.level != d.level || c.strength != d.strength || c.sensitivity != d.sensitivity || c.tint != d.tint ||
               pipeline.smoothing != o.pipeline.smoothing || device != o.device || cameraIndex != o.cameraIndex ||
               resolution != o.resolution || fps != o.fps || calibrated != o.calibrated;
    }

    // True when a panel-only preference differs (saved, not sent to the worker).
    [[nodiscard]] bool uiSettingsDiffer(const AppConfig& o) const {
        return debugOverlay != o.debugOverlay || overlay.iris != o.overlay.iris || overlay.eyelids != o.overlay.eyelids ||
               overlay.target != o.overlay.target || overlay.glare != o.overlay.glare || overlay.mesh != o.overlay.mesh ||
               showCleanWindow != o.showCleanWindow;
    }

    [[nodiscard]] cv::Size captureSize() const {
        switch (resolution) {
            case 1: return {1920, 1080};
            case 2: return {640, 480};
            default: return {1280, 720};
        }
    }

    bool save(const std::filesystem::path& path) const {
        std::ofstream f(path);
        if (!f) return false;
        const auto& g = pipeline.gaze;
        const auto& d = pipeline.deglare;
        f << "# EyeContactCPP settings\n"
          << "enabled=" << g.enabled << "\nmode=" << static_cast<int>(g.mode) << "\nintensity=" << g.intensity
          << "\near_threshold=" << g.earThreshold << "\nhead_pose=" << g.headPoseCompensation << "\noffset_x=" << g.userOffset.x
          << "\noffset_y=" << g.userOffset.y << "\ncatchlight=" << g.catchlight << "\nneural=" << g.neural << "\ndeglare_level=" << static_cast<int>(d.level)
          << "\ndeglare_strength=" << d.strength << "\ndeglare_sensitivity=" << d.sensitivity << "\ndeglare_tint=" << d.tint << "\nsmoothing=" << pipeline.smoothing
          << "\ndevice=" << static_cast<int>(device) << "\ncamera=" << cameraIndex << "\nresolution=" << resolution << "\nfps=" << fps
          << "\ncalibrated=" << calibrated << "\ncal_rx=" << calibration[0].x << "\ncal_ry=" << calibration[0].y
          << "\ncal_lx=" << calibration[1].x << "\ncal_ly=" << calibration[1].y << "\ndebug=" << debugOverlay
          << "\nov_iris=" << overlay.iris << "\nov_eyelids=" << overlay.eyelids << "\nov_target=" << overlay.target
          << "\nov_glare=" << overlay.glare << "\nov_mesh=" << overlay.mesh << "\nshow_clean=" << showCleanWindow << "\n";
        return static_cast<bool>(f);
    }

    void load(const std::filesystem::path& path) {
        std::ifstream f(path);
        if (!f) return;
        std::map<std::string, std::string> kv;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            const auto eq = line.find('=');
            if (eq != std::string::npos) kv[line.substr(0, eq)] = line.substr(eq + 1);
        }
        auto num = [&](const char* k, float def) {
            auto it = kv.find(k);
            if (it == kv.end()) return def;
            try {
                return std::stof(it->second);
            } catch (...) {
                return def;
            }
        };
        auto& g = pipeline.gaze;
        auto& d = pipeline.deglare;
        g.enabled = num("enabled", 1) != 0;
        g.mode = static_cast<GazeMode>(std::clamp(static_cast<int>(num("mode", 0)), 0, 2));
        g.intensity = std::clamp(num("intensity", g.intensity), 0.0f, 1.0f);
        g.earThreshold = std::clamp(num("ear_threshold", g.earThreshold), 0.08f, 0.35f);
        g.headPoseCompensation = num("head_pose", 1) != 0;
        g.userOffset = {std::clamp(num("offset_x", 0), -0.2f, 0.2f), std::clamp(num("offset_y", 0), -0.2f, 0.2f)};
        g.catchlight = num("catchlight", 1) != 0;
        g.neural = num("neural", 1) != 0;
        d.level = static_cast<DeglareLevel>(std::clamp(static_cast<int>(num("deglare_level", 2)), 0, 2));
        d.strength = std::clamp(num("deglare_strength", d.strength), 0.0f, 1.0f);
        d.sensitivity = std::clamp(num("deglare_sensitivity", d.sensitivity), 0.0f, 1.0f);
        d.tint = num("deglare_tint", 1) != 0;
        pipeline.smoothing = std::clamp(static_cast<int>(num("smoothing", static_cast<float>(pipeline.smoothing))), 0, 100);
        device = static_cast<InferenceDevice>(std::clamp(static_cast<int>(num("device", 0)), 0, 2));
        cameraIndex = std::max(0, static_cast<int>(num("camera", 0)));
        resolution = std::clamp(static_cast<int>(num("resolution", 0)), 0, 2);
        fps = num("fps", 30) >= 59 ? 60 : 30;
        calibrated = num("calibrated", 0) != 0;
        calibration[0] = {num("cal_rx", 0), num("cal_ry", 0)};
        calibration[1] = {num("cal_lx", 0), num("cal_ly", 0)};
        debugOverlay = num("debug", 0) != 0;
        overlay.iris = num("ov_iris", 1) != 0;
        overlay.eyelids = num("ov_eyelids", 1) != 0;
        overlay.target = num("ov_target", 1) != 0;
        overlay.glare = num("ov_glare", 1) != 0;
        overlay.mesh = num("ov_mesh", 0) != 0;
        showCleanWindow = num("show_clean", 1) != 0;
    }
};

}  // namespace ec
