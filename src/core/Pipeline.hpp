#pragma once
// -----------------------------------------------------------------------------
//  Pipeline: face tracking -> glasses deglare -> landmark smoothing -> gaze.
//  Shared by the GUI app, the offline CLI and the tests.
// -----------------------------------------------------------------------------
#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "Deglare.hpp"
#include "FaceMesh.hpp"
#include "GazeCorrector.hpp"
#include "NeuralGaze.hpp"
#include "OneEuroFilter.hpp"

namespace ec {

enum class InferenceDevice { Auto = 0, DirectML = 1, CPU = 2 };

struct PipelineSettings {
    GazeSettings gaze;
    DeglareSettings deglare;
    int smoothing = 45;  // 0 = fastest response, 100 = most stable
};

struct PipelineDebug {
    GazeDebugInfo gaze;
    std::vector<cv::Point3f> landmarks;
    bool tracking = false;
    float presence = 0.0f;
    double inferMs = 0, deglareMs = 0, gazeMs = 0, totalMs = 0;
    int glarePixels = 0;
    bool glasses = false;      // glasses frame detected (Lens level)
    float glassesScore = 0.0f;
    bool wantGlareMask = false;
    cv::Mat glareMask;
};

class Pipeline {
public:
    Pipeline(const std::filesystem::path& modelPath, const std::filesystem::path& cascadePath, bool preferDirectML)
        : Pipeline(modelPath, cascadePath, preferDirectML ? InferenceDevice::DirectML : InferenceDevice::CPU) {}

    // Auto: benchmarks DirectML and CPU and keeps DirectML unless the CPU is
    // clearly faster (the GPU path leaves the CPU free for OBS / the call app).
    Pipeline(const std::filesystem::path& modelPath, const std::filesystem::path& cascadePath, InferenceDevice device)
        : detector_(cascadePath, modelPath.parent_path() / "face_detection_yunet_2023mar.onnx") {
        if (device == InferenceDevice::Auto) {
            auto dml = std::make_unique<FaceMeshModel>(modelPath, true);
            if (dml->usingDirectML()) {
                dmlMs_ = dml->benchmark();
                auto cpu = std::make_unique<FaceMeshModel>(modelPath, false);
                cpuMs_ = cpu->benchmark();
                mesh_ = (cpuMs_ * 1.5 < dmlMs_) ? std::move(cpu) : std::move(dml);
            } else {
                mesh_ = std::move(dml);  // already fell back to CPU
                cpuMs_ = mesh_->benchmark();
            }
        } else {
            mesh_ = std::make_unique<FaceMeshModel>(modelPath, device == InferenceDevice::DirectML);
        }
        raw_.reserve(mesh::kLandmarkCount);
        smooth_.reserve(mesh::kLandmarkCount);
        // The small gaze network runs on the GPU (4 ms/eye vs 10 on the CPU
        // here) unless the user forced the CPU.
        loadNeuralGaze(modelPath.parent_path(), device != InferenceDevice::CPU);
    }

    // Neural gaze redirection models (gaze_warp_L/R.onnx) next to the face model.
    [[nodiscard]] bool neuralGazeLoaded() const noexcept { return neural_ != nullptr; }
    [[nodiscard]] const NeuralGaze* neuralGaze() const noexcept { return neural_.get(); }

    [[nodiscard]] const std::string& provider() const noexcept { return mesh_->provider(); }
    [[nodiscard]] bool usingDirectML() const noexcept { return mesh_->usingDirectML(); }
    [[nodiscard]] double benchmarkDirectMLms() const noexcept { return dmlMs_; }
    [[nodiscard]] double benchmarkCpuMs() const noexcept { return cpuMs_; }
    GazeCorrector& corrector() noexcept { return corrector_; }
    [[nodiscard]] const std::vector<cv::Point3f>& landmarks() const noexcept { return smooth_; }

    void loadNeuralGaze(const std::filesystem::path& dir, bool preferDirectML) {
        const auto l = dir / "gaze_warp_L.onnx", r = dir / "gaze_warp_R.onnx";
        std::error_code ec;
        if (!std::filesystem::is_regular_file(l, ec) || !std::filesystem::is_regular_file(r, ec)) return;
        try {
            neural_ = std::make_unique<NeuralGaze>(l, r, preferDirectML);
            corrector_.setNeural(neural_.get());
        } catch (const std::exception& e) {
            std::cerr << "[WARN] Neural gaze models not loaded: " << e.what() << "\n";
            neural_.reset();
            corrector_.setNeural(nullptr);
        }
    }

    void resetTracking() {
        tracking_ = false;
        smooth_.clear();
        smoother_.reset();
        corrector_.reset();
        if (neural_) neural_->resetGains();
        steadyFrames_ = 0;
    }

    // t: monotonic timestamp (s). dt: time since the previous frame (s).
    void process(const cv::Mat& frame, cv::Mat& out, double t, double dt, const PipelineSettings& s,
                 PipelineDebug* dbg = nullptr) {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        frame.copyTo(work_);

        // 1) Reflections, located with the previous frame's landmarks (the face
        //    moves little in 33 ms and the work areas are padded).
        int glare = 0;
        cv::Mat* glareMask = (dbg != nullptr && dbg->wantGlareMask) ? &dbg->glareMask : nullptr;
        if (tracking_ && smooth_.size() == mesh::kLandmarkCount) glare = deglare_.process(work_, smooth_, s.deglare, glareMask);
        else if (glareMask != nullptr) {
            glareMask->create(frame.size(), CV_8UC1);
            glareMask->setTo(cv::Scalar::all(0));
        }
        const auto t1 = Clock::now();

        // 2) Landmarks.
        bool have = false;
        float presence = 0.0f;
        if (tracking_) {
            have = mesh_->infer(work_, roi_, raw_, presence) && presence >= kPresenceThreshold &&
                   landmarksLookValid(raw_, work_.size());
            if (have) roi_ = roiFromLandmarks(raw_);
        }
        if (!have) {
            const bool justLost = tracking_;
            ++framesWithoutFace_;
            if (justLost || framesWithoutFace_ % kDetectEvery == 0) {
                if (auto det = detector_.detect(work_)) have = acquire(*det, presence);
            }
            if (have) {
                smoother_.reset();
                corrector_.reset();
            }
        }
        if (have) framesWithoutFace_ = 0;
        tracking_ = have;
        const auto t2 = Clock::now();

        if (tracking_) {
            smooth_.assign(raw_.begin(), raw_.end());
            const double minCutoff = 3.0 * std::pow(0.02, static_cast<double>(std::clamp(s.smoothing, 0, 100)) / 100.0);
            smoother_.setParameters(minCutoff, kFilterBeta, 1.0);
            smoother_.apply(smooth_, t);
        } else {
            smooth_.clear();
        }

        // Per-user neural gain, once, on a steady face with open eyes.
        steadyFrames_ = tracking_ ? steadyFrames_ + 1 : 0;
        if (neural_ && s.gaze.enabled && s.gaze.neural && steadyFrames_ >= kCalibrateAfter && !neural_->gain(0).measured &&
            eyesOpen(raw_))
            calibrateNeural();

        // 3) Gaze.
        corrector_.process(work_, out, smooth_, s.gaze, dt, dbg != nullptr ? &dbg->gaze : nullptr);
        const auto t3 = Clock::now();

        if (dbg != nullptr) {
            dbg->landmarks.assign(smooth_.begin(), smooth_.end());
            dbg->tracking = tracking_;
            dbg->presence = presence;
            dbg->glarePixels = glare;
            dbg->glasses = deglare_.glassesDetected();
            dbg->glassesScore = deglare_.glassesScore();
            dbg->deglareMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            dbg->inferMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
            dbg->gazeMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
            dbg->totalMs = std::chrono::duration<double, std::milli>(t3 - t0).count();
        }
    }

private:
    static constexpr float kPresenceThreshold = 0.5f;
    static constexpr int kDetectEvery = 3;
    static constexpr double kFilterBeta = 0.02;

    // Detector box -> 3 refinement passes; presence is judged on the final,
    // well-centred crop (the first crop is often too loose to score high).
    bool acquire(const FaceRoi& start, float& presence) {
        FaceRoi r = start;
        for (int pass = 0; pass < 3; ++pass) {
            if (!mesh_->infer(work_, r, raw_, presence) || !landmarksLookValid(raw_, work_.size())) return false;
            r = roiFromLandmarks(raw_);
        }
        if (!mesh_->infer(work_, r, raw_, presence) || presence < kPresenceThreshold || !landmarksLookValid(raw_, work_.size()))
            return false;
        roi_ = roiFromLandmarks(raw_);
        return true;
    }

    std::unique_ptr<FaceMeshModel> mesh_;
    FaceDetector detector_;
    double dmlMs_ = 0.0, cpuMs_ = 0.0;
    Deglare deglare_;
    std::unique_ptr<NeuralGaze> neural_;  // declared before corrector_ uses it
    int steadyFrames_ = 0;
    static constexpr int kCalibrateAfter = 15;

    static NeuralGaze::EyeInput neuralEyeInput(const std::vector<cv::Point3f>& lm, int side) {
        const auto& idx = side == 0 ? mesh::kRightEyeEar : mesh::kLeftEyeEar;
        NeuralGaze::EyeInput in;
        for (int k = 0; k < 6; ++k) in.pts[k] = cv::Point2f(lm[idx[k]].x, lm[idx[k]].y);
        in.a = in.pts[0];
        in.b = in.pts[3];
        if (in.a.x > in.b.x) std::swap(in.a, in.b);
        const int iris = side == 0 ? mesh::kRightIrisCenter : mesh::kLeftIrisCenter;
        in.iris = cv::Point2f(lm[iris].x, lm[iris].y);
        return in;
    }

    static bool eyesOpen(const std::vector<cv::Point3f>& lm) {
        if (lm.size() != mesh::kLandmarkCount) return false;
        for (int side = 0; side < 2; ++side) {
            const auto in = neuralEyeInput(lm, side);
            const auto d = [](const cv::Point2f& p, const cv::Point2f& q) { return static_cast<float>(cv::norm(p - q)); };
            const float ear = (d(in.pts[1], in.pts[5]) + d(in.pts[2], in.pts[4])) / (2.0f * std::max(1.0f, d(in.pts[0], in.pts[3])));
            if (ear < 0.2f) return false;
        }
        return true;
    }

    // Measures how far the network moves this user's iris per degree, in
    // each of the four directions, exactly as the corrector will see it:
    // both eyes are redirected by +-20 degrees and the face mesh is run on
    // the result. Directions whose measurement is implausible keep the
    // default gain. Five mesh inferences, once.
    void calibrateNeural() {
        constexpr float kProbe = 20.0f;
        std::vector<cv::Point3f> base, moved;
        float presence = 0.0f;
        if (!mesh_->infer(work_, roi_, base, presence) || presence < kPresenceThreshold) return;
        std::array<NeuralGaze::EyeInput, 2> in{neuralEyeInput(base, 0), neuralEyeInput(base, 1)};
        std::array<NeuralGaze::Gain, 2> g{};
        const auto sane = [](float v, float fallback) { return (v > 0.0015f && v < 0.012f) ? v : fallback; };
        const std::array<cv::Point2f, 4> probes{cv::Point2f(0, kProbe), cv::Point2f(0, -kProbe), cv::Point2f(kProbe, 0),
                                                cv::Point2f(-kProbe, 0)};  // (V, H)
        cv::Mat probe;
        for (int p = 0; p < 4; ++p) {
            work_.copyTo(probe);
            for (int side = 0; side < 2; ++side)
                if (!neural_->redirect(work_, probe, in[side], side, probes[p].x, probes[p].y)) return;
            if (!mesh_->infer(probe, roi_, moved, presence) || presence < kPresenceThreshold) return;
            for (int side = 0; side < 2; ++side) {
                const float w = std::max(1.0f, static_cast<float>(cv::norm(in[side].b - in[side].a)));
                const cv::Point2f ex = (in[side].b - in[side].a) * (1.0f / w), ey(-ex.y, ex.x);
                const cv::Point2f d = (neuralEyeInput(moved, side).iris - in[side].iris) * (1.0f / w);
                const float along = p < 2 ? d.dot(ex) : d.dot(ey);
                switch (p) {
                    case 0: g[side].hPos = sane(along / kProbe, g[side].hPos); break;
                    case 1: g[side].hNeg = sane(-along / kProbe, g[side].hNeg); break;
                    case 2: g[side].vPos = sane(-along / kProbe, g[side].vPos); break;
                    default: g[side].vNeg = sane(along / kProbe, g[side].vNeg); break;
                }
            }
        }
        for (int side = 0; side < 2; ++side) {
            g[side].measured = true;
            neural_->setGain(side, g[side]);
        }
    }
    GazeCorrector corrector_;
    LandmarkSmoother smoother_;
    FaceRoi roi_;
    bool tracking_ = false;
    int framesWithoutFace_ = 0;
    cv::Mat work_;
    std::vector<cv::Point3f> raw_, smooth_;
};

}  // namespace ec
