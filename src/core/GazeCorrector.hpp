#pragma once
// -----------------------------------------------------------------------------
//  GazeCorrector
//
//  Places each iris where it would be if the user looked into the camera,
//  wherever they are actually looking, and keeps it there frame after frame.
//
//   * RERENDER  The original iris is removed (sclera reconstructed by a
//               normalized convolution of the visible sclera) and the user's
//               own iris, from a template learned over time and colour-matched
//               to the current frame, is drawn at the target with sub-pixel
//               bilinear resampling and a soft limbus. Works for any
//               deviation (left, right, up, down, corners).
//   * WARP      Dense backward displacement (cv::remap) with a Gaussian
//               profile around the iris. Natural for small deviations only.
//   * AUTO      Re-renders as soon as the iris template is learned (warps
//               until then). There is no per-frame switching between
//               renderers, so nothing flickers when the gaze moves.
//
//   * NEURAL    (default when the models are present) a warping CNN moves
//               the user's real eye (iris, lids, lashes, light) by the angle
//               that puts the iris on the target, up to its trained range
//               (~25 degrees); it is never mixed with the re-render.
//
//  Stability: the target is filtered in eye-local coordinates (relative to
//  the eye corners, in eye widths). It follows head motion instantly through
//  the current eye frame while landmark jitter is filtered out, so the
//  rendered iris does not tremble.
//
//  Target ("looking at the camera"): along the eye, the middle between the
//  corners; across it, a fixed height above the corner line (the lids follow
//  the eye up and down, so the lid middle cannot tell an upward look from a
//  straight one; the corners do not move). Moved by the head orientation (3-D landmarks) plus a per-user calibration stored in
//  eye-local units (valid wherever the head moves). Every modified pixel is
//  inside the eyelid polygon; the alpha ramps to 0 at the contour, so
//  glasses frames, brows and skin are never touched.
//
//  All work buffers are pre-allocated and used through sub-views.
// -----------------------------------------------------------------------------
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

#include "MeshTopology.hpp"
#include "NeuralGaze.hpp"
#include "OneEuroFilter.hpp"

namespace ec {

enum class GazeMode { Auto = 0, Warp = 1, Rerender = 2 };

struct GazeSettings {
    bool enabled = true;
    GazeMode mode = GazeMode::Auto;
    float intensity = 1.0f;         // 0..1 fraction of the deviation corrected
    float earThreshold = 0.18f;     // eye considered closed below this EAR
    bool headPoseCompensation = true;
    cv::Point2f userOffset{0, 0};   // fine aim, in eye widths (+x right, +y down)
    bool catchlight = true;         // subtle corneal highlight on re-rendered iris
    float deadzone = 0.002f;        // deviations below this (eye widths) are left alone
    float maxCorrection = 0.50f;    // deviations above this (eye widths) fade the effect out
    float kYaw = 1.0f;              // scale of the horizontal head-pose compensation
    float kPitch = 1.0f;            // scale of the vertical head-pose compensation
    bool temporalSmoothing = true;  // filter the target in eye coordinates (no trembling)
    bool neural = true;             // use the neural redirector when its models are loaded
};

struct EyeDebugInfo {
    std::vector<cv::Point2f> contour;
    cv::Point2f irisCenter{}, target{}, renderedCenter{};
    cv::Point2f irisCenterDetected{}, irisCenterTarget{}, offsetApplied{};
    float irisRadius = 0.0f, ear = 0.0f, deviation = 0.0f, templateCoverage = 0.0f;
    float shiftRatio = 0.0f, fade = 1.0f;
    float neuralV = 0.0f, neuralH = 0.0f;  // angles sent to the network (degrees)
    bool neural = false;                   // corrected by the network this frame
    bool valid = false;
    bool correctionApplied = false;
};

struct GazeDebugInfo {
    std::array<EyeDebugInfo, 2> eyes{};
    cv::Point3f headForward{0, 0, -1};
    float minEar = 0, blinkFactor = 0, yawFactor = 0, strength = 0, rerenderBlend = 0;
    float headPoseYaw = 0, headPosePitch = 0;
    bool facePresent = false;
    int calibrationFramesLeft = 0;
    bool calibrated = false;
};

class GazeCorrector {
public:
    static constexpr int kMaxSide = 512;
    static constexpr int kTemplateSize = 64;
    static constexpr float kTemplateRadius = 26.0f;

    GazeCorrector() {
        hard_.create(kMaxSide, kMaxSide, CV_8UC1);
        eroded_.create(kMaxSide, kMaxSide, CV_8UC1);
        dist_.create(kMaxSide, kMaxSide, CV_32FC1);
        mapX_.create(kMaxSide, kMaxSide, CV_32FC1);
        mapY_.create(kMaxSide, kMaxSide, CV_32FC1);
        warped_.create(kMaxSide, kMaxSide, CV_8UC3);
        clean_.create(kMaxSide, kMaxSide, CV_8UC3);
        numF_.create(kMaxSide, kMaxSide, CV_32FC3);
        denF_.create(kMaxSide, kMaxSide, CV_32FC1);
        orig_.create(kMaxSide, kMaxSide, CV_8UC1);
        irisLayer_.create(kMaxSide, kMaxSide, CV_8UC3);
        irisAlpha_.create(kMaxSide, kMaxSide, CV_32FC1);
        for (auto& t : templates_) t.allocate();
        sampleT_.create(kTemplateSize, kTemplateSize, CV_8UC3);
        visT_.create(kTemplateSize, kTemplateSize, CV_8UC1);
        filledT_.create(kTemplateSize, kTemplateSize, CV_8UC3);
        holeT_.create(kTemplateSize, kTemplateSize, CV_8UC1);
        discT_.create(kTemplateSize, kTemplateSize, CV_8UC1);
        discT_.setTo(cv::Scalar::all(0));
        const cv::Point c(kTemplateSize / 2, kTemplateSize / 2);
        cv::circle(discT_, c, static_cast<int>(kTemplateRadius) + 3, cv::Scalar(255), cv::FILLED, cv::LINE_8);
        discArea_ = cv::countNonZero(discT_);
        // Soft limbus: the iris edge fades over ~1.5 template pixels.
        cv::Mat hardDisc = cv::Mat::zeros(kTemplateSize, kTemplateSize, CV_8UC1);
        cv::circle(hardDisc, c, static_cast<int>(kTemplateRadius), cv::Scalar(255), cv::FILLED, cv::LINE_AA);
        hardDisc.convertTo(discSoftT_, CV_32F, 1.0 / 255.0);
        cv::GaussianBlur(discSoftT_, discSoftT_, cv::Size(0, 0), 1.2);
        polygon_.reserve(16);
        resetFrameFilters();
    }

    void reset() noexcept {
        strength_ = 0.0f;
        rerenderBlend_ = 0.0f;
        for (auto& k : radiusRatio_) k = 0.0f;
        for (auto& f : localInit_) f = false;
        forwardInit_ = false;
        for (auto& c : colourInit_) c = false;
        resetFrameFilters();
    }
    void resetTemplates() noexcept {
        for (auto& t : templates_) t.clear();
        for (auto& c : colourInit_) c = false;
    }
    // Look into the camera lens while calibration runs.
    void startCalibration(int frames = 15) noexcept {
        calibFramesLeft_ = std::max(1, frames);
        calibAccum_ = {cv::Point2f(0, 0), cv::Point2f(0, 0)};
        calibCount_ = 0;
    }
    void clearCalibration() noexcept {
        calibration_ = {cv::Point2f(0, 0), cv::Point2f(0, 0)};
        calibrated_ = false;
        calibFramesLeft_ = 0;
    }
    // Optional neural redirector (owned by the caller; nullptr disables it).
    void setNeural(NeuralGaze* n) noexcept { neural_ = n; }
    [[nodiscard]] bool hasNeural() const noexcept { return neural_ != nullptr; }
    [[nodiscard]] bool calibrated() const noexcept { return calibrated_; }
    [[nodiscard]] std::array<cv::Point2f, 2> calibration() const noexcept { return calibration_; }
    void setCalibration(const std::array<cv::Point2f, 2>& c) noexcept {
        calibration_ = c;
        calibrated_ = true;
    }

    // src: BGR frame (already deglared). dst: output (reused).
    // lm: 478 smoothed landmarks (x, y in px, z in the same scale) or empty.
    void process(const cv::Mat& src, cv::Mat& dst, const std::vector<cv::Point3f>& lm, const GazeSettings& s,
                 double dtSeconds, GazeDebugInfo* debug = nullptr) {
        CV_Assert(src.type() == CV_8UC3);
        dst.create(src.size(), src.type());
        src.copyTo(dst);
        const float dt = static_cast<float>(std::clamp(dtSeconds, 0.0, 0.25));

        const bool face = lm.size() >= mesh::kLandmarkCount;
        Eye eyes[2];
        float minEar = 0, blink = 0, yaw = 0;
        cv::Point3f forward(0, 0, -1);
        if (face) {
            forward = headForward(lm);
            // The head direction is smoothed (it drives the target of both eyes).
            if (!forwardInit_) forwardS_ = forward;
            forwardS_ += (forward - forwardS_) * (1.0f - std::exp(-kForwardRate * dt));
            forwardInit_ = true;
            eyes[0] = measureEye(lm, mesh::kRightEyeContour, mesh::kRightEyeEar, mesh::kRightIrisCenter, mesh::kRightIrisRing,
                                 mesh::kRightUpperLid, mesh::kRightLowerLid, 0, dt);
            eyes[1] = measureEye(lm, mesh::kLeftEyeContour, mesh::kLeftEyeEar, mesh::kLeftIrisCenter, mesh::kLeftIrisRing,
                                 mesh::kLeftUpperLid, mesh::kLeftLowerLid, 1, dt);
            minEar = std::min(eyes[0].ear, eyes[1].ear);
            blink = smoothstep(s.earThreshold, s.earThreshold + kEarFadeBand, minEar);
            yaw = yawFactor(lm, s.headPoseCompensation);
            clock_ += dt > 0.0f ? dt : 1.0f / 30.0f;
            for (int e = 0; e < 2; ++e) {
                stabiliseFrame(eyes[e], e);
                eyes[e].target = computeTarget(eyes[e], forward, s, e);
                eyes[e].renderTarget = smoothTarget(eyes[e], computeTarget(eyes[e], forwardS_, s, e), s, e, dt);
            }
            updateCalibration(eyes, blink, forward, s);
        } else {
            for (auto& f : localInit_) f = false;
            forwardInit_ = false;
            resetFrameFilters();
        }

        // Large look-aways (beyond maxCorrection) fade the effect out.
        float maxDev = 0.0f;
        for (const Eye& e : eyes)
            if (e.valid) maxDev = std::max(maxDev, length(e.renderTarget - e.iris) / e.width);
        float lookAway = 1.0f - smoothstep(s.maxCorrection, s.maxCorrection * 1.4f, maxDev);
        // Neural: also beyond the range the network redirects cleanly (one
        // factor for both eyes, so they are never corrected one without the other).
        float rangeUse = 0.0f;
        if (neural_ != nullptr && s.neural)
            for (int e = 0; e < 2; ++e)
                if (eyes[e].valid) rangeUse = std::max(rangeUse, neural_->rangeUse(neuralWanted(eyes[e], eyes[e].renderTarget - eyes[e].iris), e));
        if (neural_ != nullptr && s.neural) lookAway *= 1.0f - smoothstep(1.0f, 1.5f, rangeUse);
        const float wanted = (s.enabled && face) ? std::clamp(s.intensity, 0.0f, 1.0f) * blink * yaw * lookAway : 0.0f;
        const float rate = wanted < strength_ ? kFadeOutRate : kFadeInRate;
        strength_ += (wanted - strength_) * (1.0f - std::exp(-rate * dt));
        if (!face) strength_ = 0.0f;

        // Renderer: in Auto, re-render once both iris templates are learned.
        const bool templatesReady = templates_[0].coverage >= kTemplateReady && templates_[1].coverage >= kTemplateReady;
        float wantRerender = 0.0f;
        if (s.mode == GazeMode::Rerender) wantRerender = 1.0f;
        else if (s.mode == GazeMode::Auto) wantRerender = templatesReady ? 1.0f : 0.0f;
        rerenderBlend_ += (wantRerender - rerenderBlend_) * (1.0f - std::exp(-kModeRate * dt));
        if (s.mode == GazeMode::Warp) rerenderBlend_ = 0.0f;
        if (s.mode == GazeMode::Rerender) rerenderBlend_ = 1.0f;

        if (debug != nullptr) {
            debug->facePresent = face;
            debug->minEar = minEar;
            debug->blinkFactor = blink;
            debug->yawFactor = yaw;
            debug->strength = strength_;
            debug->rerenderBlend = rerenderBlend_;
            debug->headForward = forward;
            debug->headPoseYaw = std::asin(std::clamp(-forward.x, -1.0f, 1.0f));
            debug->headPosePitch = std::asin(std::clamp(-forward.y, -1.0f, 1.0f));
            debug->calibrationFramesLeft = calibFramesLeft_;
            debug->calibrated = calibrated_;
            for (int e = 0; e < 2; ++e) {
                EyeDebugInfo& d = debug->eyes[e];
                d.valid = eyes[e].valid;
                d.contour.assign(eyes[e].contour.begin(), eyes[e].contour.end());
                d.irisCenter = d.irisCenterDetected = eyes[e].iris;
                d.target = eyes[e].target;
                d.irisCenterTarget = eyes[e].renderTarget;
                d.renderedCenter = eyes[e].iris;
                d.offsetApplied = cv::Point2f(0, 0);
                d.irisRadius = eyes[e].irisRadius;
                d.ear = eyes[e].ear;
                d.deviation = eyes[e].valid ? length(eyes[e].target - eyes[e].iris) / eyes[e].width : 0.0f;
                d.templateCoverage = templates_[e].coverage;
                d.shiftRatio = 0.0f;
                d.fade = lookAway;
                d.correctionApplied = false;
                d.neural = false;
                d.neuralV = d.neuralH = 0.0f;
            }
        }
        if (!face) return;

        for (int e = 0; e < 2; ++e) {
            if (!eyes[e].valid) continue;
            // Learn the iris appearance whenever the eye is open and clearly visible.
            if (eyes[e].ear > s.earThreshold + 0.03f && blink > 0.99f) learnTemplate(src, eyes[e], templates_[e]);
            if (strength_ < 1e-3f) continue;
            if (eyes[e].ear < s.earThreshold * 0.8f) continue;  // wink: leave that eye alone
            const cv::Point2f shift = (eyes[e].renderTarget - eyes[e].iris) * strength_;
            cv::Point2f rendered;
            if (neural_ != nullptr && s.neural) {
                rendered = renderNeural(src, dst, lm, eyes[e], s, e, shift, blink, dt, debug);
            } else {
                if (length(shift) < s.deadzone * eyes[e].width) continue;
                rendered = renderEye(src, dst, eyes[e], templates_[e], s, e, shift, dt);
            }
            if (debug != nullptr) {
                EyeDebugInfo& d = debug->eyes[e];
                d.renderedCenter = rendered;
                d.offsetApplied = rendered - eyes[e].iris;
                d.shiftRatio = length(d.offsetApplied) / std::max(1.0f, eyes[e].irisRadius);
                d.correctionApplied = true;
            }
        }
    }

private:
    struct Eye {
        std::array<cv::Point2f, 16> contour{};
        cv::Point2f stableMid{}, stableEx{1, 0}, stableEy{0, 1};
        float stableWidth = 0;
        cv::Point2f outer{}, inner{}, cornerMid{}, opening{}, ex{1, 0}, ey{0, 1}, iris{}, target{}, renderTarget{};
        float width = 0, irisRadius = 0, ear = 0, warpLimit = 1, rollRad = 0, upperV = 0, lowerV = 0;
        bool valid = false;
    };

    struct IrisTemplate {
        cv::Mat acc;   // CV_32FC3
        cv::Mat seen;  // CV_8UC1
        float coverage = 0.0f;
        void allocate() {
            acc.create(kTemplateSize, kTemplateSize, CV_32FC3);
            seen.create(kTemplateSize, kTemplateSize, CV_8UC1);
            clear();
        }
        void clear() {
            acc.setTo(cv::Scalar::all(0));
            seen.setTo(cv::Scalar::all(0));
            coverage = 0.0f;
        }
    };

    static constexpr float kEarFadeBand = 0.05f;
    static constexpr float kFadeOutRate = 30.0f;
    static constexpr float kFadeInRate = 8.0f;
    static constexpr float kModeRate = 4.0f;
    static constexpr float kForwardRate = 10.0f;
    static constexpr float kTargetCutoffHz = 2.5f;   // eye-local target low-pass
    static constexpr double kFrameMinCutoff = 1.5;  // Hz, eye frame at rest
    static constexpr double kFrameBeta = 0.30;      // cutoff gain per px/s of motion
    static constexpr float kColourRate = 6.0f;       // iris colour adaptation
    static constexpr float kTemplateReady = 0.35f;
    static constexpr float kMinEyeWidth = 10.0f;
    static constexpr float kSigmaPerIrisRadius = 1.5f;
    static constexpr float kEyeballRadiusPerWidth = 0.40f;

    static float length(const cv::Point2f& v) noexcept { return std::sqrt(v.x * v.x + v.y * v.y); }
    static float distance(const cv::Point2f& a, const cv::Point2f& b) noexcept { return length(a - b); }
    static cv::Point2f xy(const cv::Point3f& p) noexcept { return {p.x, p.y}; }

    static float smoothstep(float e0, float e1, float x) noexcept {
        if (e1 <= e0) return x >= e1 ? 1.0f : 0.0f;
        const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    static float eyeAspectRatio(const std::vector<cv::Point3f>& p, const std::array<int, 6>& i) noexcept {
        const float h = distance(xy(p[i[0]]), xy(p[i[3]]));
        if (h < 1e-3f) return 0.0f;
        return (distance(xy(p[i[1]]), xy(p[i[5]])) + distance(xy(p[i[2]]), xy(p[i[4]]))) / (2.0f * h);
    }

    // Unit vector pointing OUT of the face (towards the viewer when frontal).
    static cv::Point3f headForward(const std::vector<cv::Point3f>& p) noexcept {
        const cv::Point3f xAxis = p[mesh::kLeftEyeOuter] - p[mesh::kRightEyeOuter];  // image left -> right
        const cv::Point3f yAxis = p[mesh::kChin] - p[mesh::kForehead];               // top -> bottom
        cv::Point3f n = xAxis.cross(yAxis);                                          // into the head
        const float len = std::sqrt(n.dot(n));
        if (len < 1e-6f) return {0, 0, -1};
        n *= -1.0f / len;
        return n;
    }

    static float yawFactor(const std::vector<cv::Point3f>& p, bool headPose) noexcept {
        const float dR = distance(xy(p[mesh::kNoseTip]), xy(p[mesh::kFaceSideRight]));
        const float dL = distance(xy(p[mesh::kNoseTip]), xy(p[mesh::kFaceSideLeft]));
        const float sum = dR + dL;
        if (sum < 1.0f) return 0.0f;
        const float asym = std::abs(dR - dL) / sum;
        return headPose ? 1.0f - smoothstep(0.50f, 0.75f, asym) : 1.0f - smoothstep(0.25f, 0.5f, asym);
    }

    Eye measureEye(const std::vector<cv::Point3f>& lm, const std::array<int, 16>& contour, const std::array<int, 6>& ear,
                   int irisIdx, const std::array<int, 4>& ring, int upperIdx, int lowerIdx, int side, float dt) {
        Eye e;
        for (std::size_t i = 0; i < contour.size(); ++i) e.contour[i] = xy(lm[contour[i]]);
        e.outer = xy(lm[ear[0]]);
        e.inner = xy(lm[ear[3]]);
        // Image-oriented axes: ex from the image-left corner to the image-right corner.
        const cv::Point2f a = e.outer.x < e.inner.x ? e.outer : e.inner;
        const cv::Point2f b = e.outer.x < e.inner.x ? e.inner : e.outer;
        e.width = distance(a, b);
        if (e.width < kMinEyeWidth) return e;
        e.ex = (b - a) * (1.0f / e.width);
        e.ey = cv::Point2f(-e.ex.y, e.ex.x);
        e.rollRad = std::atan2(e.ex.y, e.ex.x);
        e.cornerMid = (e.outer + e.inner) * 0.5f;
        const cv::Point2f upper = xy(lm[upperIdx]);
        const cv::Point2f lower = xy(lm[lowerIdx]);
        e.iris = xy(lm[irisIdx]);
        float r = 0.0f;
        for (int idx : ring) r += distance(xy(lm[idx]), e.iris);
        const float ratio = std::clamp(r * 0.25f / e.width, 0.14f, 0.30f);
        // The iris/eye-width ratio is anatomically constant: smooth it strongly.
        float& k = radiusRatio_[side];
        k = (k <= 0.0f) ? ratio : k + (ratio - k) * (1.0f - std::exp(-2.0f * dt));
        e.irisRadius = k * e.width;
        // Opening centre: along the eye from the corners; across it, a relaxed
        // gaze tucks the top of the iris slightly under the upper lid.
        e.upperV = (upper - e.cornerMid).dot(e.ey);
        e.lowerV = (lower - e.cornerMid).dot(e.ey);
        const float v = (e.lowerV - e.upperV) > 2.0f * e.irisRadius ? e.upperV + 0.85f * e.irisRadius : 0.5f * (e.upperV + e.lowerV);
        e.opening = e.cornerMid + e.ey * v;
        e.ear = eyeAspectRatio(lm, ear);
        e.warpLimit = std::min(0.9f * kSigmaPerIrisRadius * e.irisRadius, 0.25f * e.width);
        e.valid = true;
        return e;
    }

    // Iris position of a straight look, before head pose and calibration:
    // measured on real sessions (with and without glasses, three light
    // levels) at 0.04-0.06 eye widths above the corner line.
    static constexpr float kRestAboveCorners = 0.05f;
    static constexpr float kNeuralDeadzoneH = 0.010f;  // eye widths
    static constexpr float kNeuralDeadzoneV = 0.020f;  // vertical landmarks are noisier
    static cv::Point2f restPoint(const Eye& e) { return e.cornerMid - e.ey * (kRestAboveCorners * e.width); }

    // Shift for the network, eye-local (x along the eye, y down; eye widths),
    // with a soft dead zone: shifts this small are landmark noise (and a look
    // at the lens), but the network answers even a few degrees by moving the
    // lids, which made straight-looking eyes droop in dim light.
    static cv::Point2f neuralWanted(const Eye& e, const cv::Point2f& shift) {
        auto soft = [](float v, float dz) { return v > dz ? v - dz : (v < -dz ? v + dz : 0.0f); };
        return {soft(shift.dot(e.ex) / e.width, kNeuralDeadzoneH), soft(shift.dot(e.ey) / e.width, kNeuralDeadzoneV)};
    }

    // Where the iris would be when looking into the camera (frame px).
    cv::Point2f computeTarget(const Eye& e, const cv::Point3f& forward, const GazeSettings& s, int side) const {
        if (!e.valid) return {};
        cv::Point2f t = restPoint(e);
        if (s.headPoseCompensation) {
            // The eyeball faces where the head faces; looking into the camera
            // rotates it back, moving the iris opposite to the head direction.
            const float R = kEyeballRadiusPerWidth * e.width;
            t -= cv::Point2f(forward.x * R * s.kYaw, forward.y * R * s.kPitch);
        }
        const cv::Point2f cal = calibration_[side];
        t += (e.ex * (cal.x + s.userOffset.x) + e.ey * (cal.y + s.userOffset.y)) * e.width;
        // Keep the iris inside the opening: never pushed into a corner or lid.
        cv::Point2f d = t - e.opening;
        float u = d.dot(e.ex), v = d.dot(e.ey);
        const float uMax = std::max(0.0f, 0.5f * e.width - 1.1f * e.irisRadius);
        const float vMax = 0.10f * e.width;
        u = std::clamp(u, -uMax, uMax);
        v = std::clamp(v, -vMax, vMax);
        return e.opening + e.ex * u + e.ey * v;
    }

    // Low-pass the target in eye-local coordinates (relative to the corner
    // midpoint, in eye widths): head motion is followed instantly through the
    // current eye frame, landmark jitter is removed.
    cv::Point2f smoothTarget(const Eye& e, const cv::Point2f& target, const GazeSettings& s, int side, float dt) {
        if (!e.valid) return target;
        const cv::Point2f d = (target - e.cornerMid) * (1.0f / e.width);
        const cv::Point2f local(d.dot(e.ex), d.dot(e.ey));
        if (!s.temporalSmoothing || !localInit_[side]) {
            localTarget_[side] = local;
            localInit_[side] = true;
        } else {
            const float alpha = 1.0f - std::exp(-2.0f * static_cast<float>(CV_PI) * kTargetCutoffHz * dt);
            localTarget_[side] += (local - localTarget_[side]) * alpha;
        }
        const cv::Point2f l = localTarget_[side];
        // Back to the frame through the stabilised eye frame: corner jitter
        // does not reach the rendered iris, head motion still does.
        return e.stableMid + (e.stableEx * l.x + e.stableEy * l.y) * e.stableWidth;
    }

    // One Euro filtering of the eye frame (corner midpoint, width, roll):
    // still eyes get heavy smoothing, moving heads almost none.
    void stabiliseFrame(Eye& e, int side) {
        if (!e.valid) return;
        OneEuroFilter* f = &frameFilters_[static_cast<std::size_t>(side) * 4];
        const double t = clock_;
        const float mx = static_cast<float>(f[0].filter(e.cornerMid.x, t));
        const float my = static_cast<float>(f[1].filter(e.cornerMid.y, t));
        const float w = static_cast<float>(f[2].filter(e.width, t));
        const float roll = static_cast<float>(f[3].filter(e.rollRad, t));
        e.stableMid = cv::Point2f(mx, my);
        e.stableWidth = std::max(1.0f, w);
        e.stableEx = cv::Point2f(std::cos(roll), std::sin(roll));
        e.stableEy = cv::Point2f(-e.stableEx.y, e.stableEx.x);
    }
    void resetFrameFilters() {
        frameFilters_.clear();
        for (int side = 0; side < 2; ++side) {
            for (int k = 0; k < 3; ++k) frameFilters_.emplace_back(kFrameMinCutoff, kFrameBeta, 1.0);
            frameFilters_.emplace_back(kFrameMinCutoff, kFrameBeta * 0.01, 1.0);  // roll (rad)
        }
    }

    void updateCalibration(const Eye eyes[2], float blink, const cv::Point3f& forward, const GazeSettings& s) {
        if (calibFramesLeft_ <= 0) return;
        if (!eyes[0].valid || !eyes[1].valid || blink < 0.99f) return;
        for (int e = 0; e < 2; ++e) {
            // Offset (eye-local units) that maps the uncalibrated target onto the
            // observed iris while the user looks into the lens.
            const Eye& eye = eyes[e];
            cv::Point2f t = restPoint(eye);
            if (s.headPoseCompensation) {
                const float R = kEyeballRadiusPerWidth * eye.width;
                t -= cv::Point2f(forward.x * R * s.kYaw, forward.y * R * s.kPitch);
            }
            const cv::Point2f d = (eye.iris - t) * (1.0f / eye.width);
            calibAccum_[e] += cv::Point2f(d.dot(eye.ex), d.dot(eye.ey)) - s.userOffset;
        }
        ++calibCount_;
        if (--calibFramesLeft_ == 0 && calibCount_ > 0) {
            for (int e = 0; e < 2; ++e) {
                cv::Point2f c = calibAccum_[e] * (1.0f / static_cast<float>(calibCount_));
                c.x = std::clamp(c.x, -0.25f, 0.25f);
                c.y = std::clamp(c.y, -0.25f, 0.25f);
                calibration_[e] = c;
                localInit_[e] = false;  // jump to the new target, no glide
            }
            calibrated_ = true;
        }
    }

    // Affine frame -> template for an iris at `center` with radius r.
    static cv::Matx23f frameToTemplate(const cv::Point2f& center, float r, float roll) {
        const float sc = kTemplateRadius / r;
        const float c = std::cos(roll) * sc, sn = std::sin(roll) * sc;
        const float h = kTemplateSize * 0.5f;
        // p_t = R(-roll) * (p - center) * sc + h
        return cv::Matx23f(c, sn, -(c * center.x + sn * center.y) + h, -sn, c, -(-sn * center.x + c * center.y) + h);
    }
    // Same affine for coordinates local to `area`.
    static cv::Matx23f areaToTemplate(const cv::Point2f& center, float r, float roll, const cv::Rect& area) {
        cv::Matx23f A = frameToTemplate(center, r, roll);
        A(0, 2) += A(0, 0) * static_cast<float>(area.x) + A(0, 1) * static_cast<float>(area.y);
        A(1, 2) += A(1, 0) * static_cast<float>(area.x) + A(1, 1) * static_cast<float>(area.y);
        return A;
    }

    cv::Rect workArea(const Eye& e, const cv::Size& frame, int pad, const cv::Point2f* extra = nullptr, float extraR = 0) const {
        float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
        for (const auto& p : e.contour) {
            minX = std::min(minX, p.x);
            maxX = std::max(maxX, p.x);
            minY = std::min(minY, p.y);
            maxY = std::max(maxY, p.y);
        }
        if (extra != nullptr) {
            minX = std::min(minX, extra->x - extraR);
            maxX = std::max(maxX, extra->x + extraR);
            minY = std::min(minY, extra->y - extraR);
            maxY = std::max(maxY, extra->y + extraR);
        }
        cv::Rect r(static_cast<int>(std::floor(minX)) - pad, static_cast<int>(std::floor(minY)) - pad,
                   static_cast<int>(std::ceil(maxX - minX)) + 2 * pad + 1, static_cast<int>(std::ceil(maxY - minY)) + 2 * pad + 1);
        return r & cv::Rect(0, 0, frame.width, frame.height);
    }

    void fillEyePolygon(cv::Mat& hard, const Eye& e, const cv::Rect& area) {
        polygon_.clear();
        for (const auto& p : e.contour)
            polygon_.emplace_back(static_cast<int>(std::lround(p.x)) - area.x, static_cast<int>(std::lround(p.y)) - area.y);
        hard.setTo(cv::Scalar::all(0));
        const cv::Point* pts = polygon_.data();
        const int n = static_cast<int>(polygon_.size());
        cv::fillPoly(hard, &pts, &n, 1, cv::Scalar(255), cv::LINE_8);
    }

    void learnTemplate(const cv::Mat& src, const Eye& e, IrisTemplate& t) {
        const float dev = distance(e.target, e.iris) / e.width;
        const float trust = 1.0f - smoothstep(0.12f, 0.40f, dev);  // round iris when looking near centre
        if (trust <= 0.01f) return;
        const cv::Rect area = workArea(e, src.size(), 3);
        if (area.width < 4 || area.height < 4 || area.width > kMaxSide || area.height > kMaxSide) return;
        const cv::Rect local(0, 0, area.width, area.height);
        cv::Mat hard = hard_(local), eroded = eroded_(local);
        fillEyePolygon(hard, e, area);
        cv::erode(hard, eroded, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)), cv::Point(-1, -1), 1,
                  cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar::all(0));

        const cv::Matx23f A = frameToTemplate(e.iris, e.irisRadius, e.rollRad);
        cv::warpAffine(src, sampleT_, A, sampleT_.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        cv::warpAffine(eroded, visT_, areaToTemplate(e.iris, e.irisRadius, e.rollRad, area), visT_.size(), cv::INTER_NEAREST,
                       cv::BORDER_CONSTANT, cv::Scalar::all(0));
        cv::bitwise_and(visT_, discT_, visT_);

        // Reject residual highlights (catchlights / glare) brighter than the iris median.
        std::array<int, 256> hist{};
        int n = 0;
        for (int y = 0; y < kTemplateSize; ++y) {
            const uchar* v = visT_.ptr<uchar>(y);
            const uchar* p = sampleT_.ptr<uchar>(y);
            for (int x = 0; x < kTemplateSize; ++x)
                if (v[x]) {
                    ++hist[(p[3 * x] + p[3 * x + 1] + p[3 * x + 2]) / 3];
                    ++n;
                }
        }
        if (n < discArea_ / 6) return;
        int median = 0;
        for (int acc = 0; median < 255; ++median) {
            acc += hist[median];
            if (acc * 2 >= n) break;
        }
        const float lambda = 0.15f * trust;
        int seenCount = 0;
        for (int y = 0; y < kTemplateSize; ++y) {
            const uchar* v = visT_.ptr<uchar>(y);
            const uchar* p = sampleT_.ptr<uchar>(y);
            const uchar* d = discT_.ptr<uchar>(y);
            float* a = t.acc.ptr<float>(y);
            uchar* sn = t.seen.ptr<uchar>(y);
            for (int x = 0; x < kTemplateSize; ++x) {
                if (v[x] && (p[3 * x] + p[3 * x + 1] + p[3 * x + 2]) / 3 <= median + 60) {
                    for (int c = 0; c < 3; ++c) {
                        const float px = static_cast<float>(p[3 * x + c]);
                        a[3 * x + c] = sn[x] ? a[3 * x + c] + lambda * (px - a[3 * x + c]) : px;
                    }
                    sn[x] = 255;
                }
                if (sn[x] && d[x]) ++seenCount;
            }
        }
        t.coverage = static_cast<float>(seenCount) / static_cast<float>(std::max(1, discArea_));
    }

    // Builds filledT_ (complete iris image) from the template, or from the
    // current frame when the template has not seen enough of the iris yet.
    void prepareIris(const cv::Mat& src, const Eye& e, const IrisTemplate& t, const cv::Rect& area, const cv::Mat& eroded) {
        if (t.coverage >= kTemplateReady) {
            t.acc.convertTo(filledT_, CV_8UC3);
            cv::bitwise_not(t.seen, holeT_);
        } else {
            const cv::Matx23f A = frameToTemplate(e.iris, e.irisRadius, e.rollRad);
            cv::warpAffine(src, filledT_, A, filledT_.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
            cv::warpAffine(eroded, visT_, areaToTemplate(e.iris, e.irisRadius, e.rollRad, area), visT_.size(), cv::INTER_NEAREST,
                           cv::BORDER_CONSTANT, cv::Scalar::all(0));
            cv::bitwise_not(visT_, holeT_);
        }
        cv::bitwise_and(holeT_, discT_, holeT_);
        if (cv::countNonZero(holeT_) > 0) cv::inpaint(filledT_, holeT_, filledT_, 5.0, cv::INPAINT_TELEA);
    }

    // Matches the template's colour to the iris visible in the current frame
    // (lighting, white balance and exposure change; a stale template would
    // look pasted on). Per-channel mean shift plus a luminance gain, smoothed
    // over time so it never flickers.
    void matchIrisColour(const cv::Mat& srcArea, const cv::Mat& eroded, const Eye& e, const cv::Rect& area, int side, float dt) {
        const float r = 0.85f * e.irisRadius, r2 = r * r;
        cv::Vec3d sum(0, 0, 0);
        int n = 0;
        std::array<int, 256> hist{};
        for (int y = 0; y < area.height; ++y) {
            const uchar* m = eroded.ptr<uchar>(y);
            const uchar* p = srcArea.ptr<uchar>(y);
            const float dy = static_cast<float>(area.y + y) - e.iris.y;
            for (int x = 0; x < area.width; ++x) {
                const float dx = static_cast<float>(area.x + x) - e.iris.x;
                if (!m[x] || dx * dx + dy * dy > r2) continue;
                ++hist[(p[3 * x] + p[3 * x + 1] + p[3 * x + 2]) / 3];
                ++n;
            }
        }
        const float discPx = static_cast<float>(CV_PI) * r2;
        if (n < std::max(12.0f, 0.2f * discPx)) return;  // iris mostly hidden: keep the last match
        int median = 0;
        for (int acc = 0; median < 255; ++median) {
            acc += hist[median];
            if (acc * 2 >= n) break;
        }
        int used = 0;
        for (int y = 0; y < area.height; ++y) {
            const uchar* m = eroded.ptr<uchar>(y);
            const uchar* p = srcArea.ptr<uchar>(y);
            const float dy = static_cast<float>(area.y + y) - e.iris.y;
            for (int x = 0; x < area.width; ++x) {
                const float dx = static_cast<float>(area.x + x) - e.iris.x;
                if (!m[x] || dx * dx + dy * dy > r2) continue;
                if ((p[3 * x] + p[3 * x + 1] + p[3 * x + 2]) / 3 > median + 40) continue;  // glints
                sum += cv::Vec3d(p[3 * x], p[3 * x + 1], p[3 * x + 2]);
                ++used;
            }
        }
        if (used < 8) return;
        const cv::Vec3d cur = sum * (1.0 / used);
        // Template mean over the same central disc.
        cv::Vec3d tsum(0, 0, 0);
        int tn = 0;
        const float tr = 0.85f * kTemplateRadius, tr2 = tr * tr, h = kTemplateSize * 0.5f;
        for (int y = 0; y < kTemplateSize; ++y) {
            const uchar* p = filledT_.ptr<uchar>(y);
            for (int x = 0; x < kTemplateSize; ++x) {
                const float dx = static_cast<float>(x) - h, dy = static_cast<float>(y) - h;
                if (dx * dx + dy * dy > tr2) continue;
                tsum += cv::Vec3d(p[3 * x], p[3 * x + 1], p[3 * x + 2]);
                ++tn;
            }
        }
        if (tn == 0) return;
        const cv::Vec3d tm = tsum * (1.0 / tn);
        const double lumCur = (cur[0] + cur[1] + cur[2]) / 3.0, lumT = (tm[0] + tm[1] + tm[2]) / 3.0;
        const float gain = static_cast<float>(std::clamp(lumT > 1.0 ? lumCur / lumT : 1.0, 0.6, 1.6));
        cv::Vec3f offset;
        for (int c = 0; c < 3; ++c) offset[c] = static_cast<float>(cur[c] - tm[c] * gain);
        if (!colourInit_[side]) {
            colourGain_[side] = gain;
            colourOffset_[side] = offset;
            colourInit_[side] = true;
        } else {
            const float a = 1.0f - std::exp(-kColourRate * dt);
            colourGain_[side] += (gain - colourGain_[side]) * a;
            colourOffset_[side] += (offset - colourOffset_[side]) * a;
        }
    }

    // Draws the corrected eye. Returns the rendered iris centre (frame px).
    cv::Point2f renderEye(const cv::Mat& src, cv::Mat& dst, const Eye& e, const IrisTemplate& t, const GazeSettings& s, int side,
                          const cv::Point2f& shift, float dt) {
        const cv::Point2f newC = e.iris + shift;
        const float r = e.irisRadius;
        const int feather = std::clamp(static_cast<int>(std::lround(e.width * 0.06f)), 3, 5);
        const cv::Rect area = workArea(e, src.size(), feather + 2, &newC, r * 1.3f);
        if (area.width < 4 || area.height < 4 || area.width > kMaxSide || area.height > kMaxSide) return e.iris;
        const cv::Rect local(0, 0, area.width, area.height);
        cv::Mat hard = hard_(local), eroded = eroded_(local), dist = dist_(local);
        cv::Mat srcArea = src(area), dstArea = dst(area);
        fillEyePolygon(hard, e, area);
        cv::erode(hard, eroded, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)), cv::Point(-1, -1), 1,
                  cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar::all(0));
        cv::distanceTransform(hard, dist, cv::DIST_L2, cv::DIST_MASK_5, CV_32F);

        const float blend = rerenderBlend_;
        cv::Mat warped = warped_(local), rer = clean_(local);
        cv::Point2f rendered = newC;

        // ---- Warp: smooth backward displacement around the iris -------------
        if (blend < 0.999f) {
            cv::Point2f ws = shift;
            const float len = length(ws);
            if (len > e.warpLimit) ws *= e.warpLimit / len;
            const float sigma = kSigmaPerIrisRadius * r;
            const float inv2s2 = 1.0f / (2.0f * sigma * sigma);
            const cv::Point2f c = e.iris + ws;
            cv::Mat mx = mapX_(local), my = mapY_(local);
            for (int y = 0; y < area.height; ++y) {
                float* px = mx.ptr<float>(y);
                float* py = my.ptr<float>(y);
                const float gy = static_cast<float>(area.y + y);
                for (int x = 0; x < area.width; ++x) {
                    const float gx = static_cast<float>(area.x + x);
                    const float dx = gx - c.x, dy = gy - c.y;
                    const float w = std::exp(-(dx * dx + dy * dy) * inv2s2);
                    px[x] = static_cast<float>(x) - ws.x * w;
                    py[x] = static_cast<float>(y) - ws.y * w;
                }
            }
            cv::remap(srcArea, warped, mx, my, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
            if (blend <= 0.001f) rendered = e.iris + ws;
        }

        // ---- Re-render: remove the iris, draw the learned one at the target --
        if (blend > 0.001f) {
            cv::Mat orig = orig_(local);
            reconstructSclera(srcArea, rer, eroded, hard, orig, e, area);
            prepareIris(src, e, t, area, eroded);
            matchIrisColour(srcArea, eroded, e, area, side, dt);
            if (colourInit_[side]) {
                filledT_.convertTo(filledT_, CV_8UC3, colourGain_[side]);
                cv::add(filledT_, cv::Scalar(colourOffset_[side][0], colourOffset_[side][1], colourOffset_[side][2]), filledT_);
            }
            // Template -> area with sub-pixel bilinear sampling (no stair-stepping).
            const cv::Matx23f A = areaToTemplate(newC, r, e.rollRad, area);
            cv::Mat layer = irisLayer_(local), alpha = irisAlpha_(local);
            cv::warpAffine(filledT_, layer, A, area.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_REPLICATE);
            cv::warpAffine(discSoftT_, alpha, A, area.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_CONSTANT,
                           cv::Scalar::all(0));
            // A soft shadow from the upper lid keeps the iris "inside" the eye.
            for (int y = 0; y < area.height; ++y) {
                const float* a = alpha.ptr<float>(y);
                const uchar* l = layer.ptr<uchar>(y);
                uchar* o = rer.ptr<uchar>(y);
                const float gy = static_cast<float>(area.y + y);
                for (int x = 0; x < area.width; ++x) {
                    if (a[x] <= 0.002f) continue;
                    const float gx = static_cast<float>(area.x + x);
                    const float v = (cv::Point2f(gx, gy) - e.cornerMid).dot(e.ey);
                    const float shade = 1.0f - 0.25f * (1.0f - smoothstep(e.upperV, e.upperV + 0.35f * r, v));
                    for (int c = 0; c < 3; ++c)
                        o[3 * x + c] = cv::saturate_cast<uchar>(o[3 * x + c] + (l[3 * x + c] * shade - o[3 * x + c]) * a[x]);
                }
            }
            if (s.catchlight) drawCatchlight(rer, hard, e, newC, area);
        }

        // ---- Composite inside the eyelid polygon with a feathered edge -------
        const float invFeather = 1.0f / static_cast<float>(feather);
        for (int y = 0; y < area.height; ++y) {
            const float* d = dist.ptr<float>(y);
            const uchar* sp = srcArea.ptr<uchar>(y);
            const uchar* wp = warped.ptr<uchar>(y);
            const uchar* rp = rer.ptr<uchar>(y);
            uchar* out = dstArea.ptr<uchar>(y);
            for (int x = 0; x < area.width; ++x) {
                if (d[x] <= 0.0f) continue;
                const float tt = std::min(d[x] * invFeather, 1.0f);
                const float a = tt * tt * (3.0f - 2.0f * tt);
                for (int c = 0; c < 3; ++c) {
                    const int i = 3 * x + c;
                    const float wv = blend < 0.999f ? static_cast<float>(wp[i]) : 0.0f;
                    const float rv = blend > 0.001f ? static_cast<float>(rp[i]) : 0.0f;
                    const float v = wv * (1.0f - blend) + rv * blend;
                    out[i] = cv::saturate_cast<uchar>(sp[i] + (v - sp[i]) * a);
                }
            }
        }
        return rendered;
    }

    // Neural redirection. The network only ever warps the real eye, so there
    // is always exactly one iris: deviations beyond its trained range are
    // corrected as far as the range allows (never blended with the re-render,
    // which would show two half-transparent irises).
    cv::Point2f renderNeural(const cv::Mat& src, cv::Mat& dst, const std::vector<cv::Point3f>& lm, const Eye& e,
                             const GazeSettings& s, int side, const cv::Point2f& shift, float /*blink*/, float dt,
                             GazeDebugInfo* debug) {
        const std::array<int, 6>& idx = side == 0 ? mesh::kRightEyeEar : mesh::kLeftEyeEar;
        NeuralGaze::EyeInput in;
        for (int k = 0; k < 6; ++k) in.pts[k] = xy(lm[idx[k]]);
        in.a = xy(lm[idx[0]]);
        in.b = xy(lm[idx[3]]);
        if (in.a.x > in.b.x) std::swap(in.a, in.b);
        in.iris = e.iris;
        const cv::Point2f wanted = neuralWanted(e, shift);
        float v = 0, h = 0;
        const cv::Point2f got = neural_->anglesFor(wanted, side, v, h);
        // The angles already scale with strength_; the paste blend only hides
        // the network's near-identity output while the effect is almost off.
        const float blend = std::min(1.0f, strength_ * 10.0f);
        const cv::Point2f moved = (e.ex * got.x + e.ey * got.y) * e.width;
        if (!neural_->redirect(src, dst, in, side, v, h, blend, moved))
            return renderEye(src, dst, e, templates_[side], s, side, shift, dt);
        (void)dt;
        if (debug != nullptr) {
            debug->eyes[side].neural = true;
            debug->eyes[side].neuralV = v;
            debug->eyes[side].neuralH = h;
        }
        return e.iris + moved;
    }

    // Small corneal highlight up and towards the light, fixed relative to the iris.
    static void drawCatchlight(cv::Mat& img, const cv::Mat& hard, const Eye& e, const cv::Point2f& c, const cv::Rect& area) {
        const float hr = std::clamp(0.18f * e.irisRadius, 1.5f, 5.0f);
        const cv::Point2f hl = c + (e.ey * -0.38f + e.ex * 0.22f) * e.irisRadius;
        const int x0 = std::max(0, static_cast<int>(hl.x - hr) - 1 - area.x), x1 = std::min(area.width - 1, static_cast<int>(hl.x + hr) + 1 - area.x);
        const int y0 = std::max(0, static_cast<int>(hl.y - hr) - 1 - area.y), y1 = std::min(area.height - 1, static_cast<int>(hl.y + hr) + 1 - area.y);
        for (int y = y0; y <= y1; ++y) {
            const uchar* h = hard.ptr<uchar>(y);
            uchar* o = img.ptr<uchar>(y);
            for (int x = x0; x <= x1; ++x) {
                if (!h[x]) continue;
                const float d = distance(cv::Point2f(static_cast<float>(area.x + x), static_cast<float>(area.y + y)), hl);
                if (d >= hr) continue;
                const float t = 1.0f - d / hr;
                const float w = 0.55f * t * t * (3.0f - 2.0f * t);
                for (int k = 0; k < 3; ++k) o[3 * x + k] = cv::saturate_cast<uchar>(o[3 * x + k] + (245.0f - o[3 * x + k]) * w);
            }
        }
    }

    // Removes the original iris. The sclera is predicted everywhere by a
    // normalised convolution of the visible SCLERA pixels (bright eye pixels;
    // lashes, lid shadow and iris are excluded) with an anisotropic Gaussian:
    // wide along the eye, narrow across it, so each row keeps its own shading.
    void reconstructSclera(const cv::Mat& srcArea, cv::Mat& clean, const cv::Mat& eroded, const cv::Mat& hard, cv::Mat& orig,
                           const Eye& e, const cv::Rect& area) {
        srcArea.copyTo(clean);
        const cv::Rect local(0, 0, area.width, area.height);
        cv::Mat num = numF_(local), den = denF_(local);
        const float rr = e.irisRadius * 1.12f + 1.0f;   // full replacement inside
        const float rOut = rr + 3.0f;                     // feathered to 0 here
        const float rOut2 = rOut * rOut;

        std::array<int, 256> hist{};
        int n = 0;
        for (int y = 0; y < area.height; ++y) {
            const uchar* h = hard.ptr<uchar>(y);
            uchar* o = orig.ptr<uchar>(y);
            const uchar* p = srcArea.ptr<uchar>(y);
            const float dy = static_cast<float>(area.y + y) - e.iris.y;
            for (int x = 0; x < area.width; ++x) {
                const float dx = static_cast<float>(area.x + x) - e.iris.x;
                const float d2 = dx * dx + dy * dy;
                // Never whiten the band below the iris (lower lid / under-eye
                // skin): with side gaze the removal disc overlaps the lid and
                // becomes a bright blotch.
                const bool belowLid = dy > e.irisRadius * 0.40f;
                o[x] = (h[x] && d2 <= rOut2 && !belowLid) ? cv::saturate_cast<uchar>(255.0f * std::clamp((rOut - std::sqrt(d2)) / (rOut - rr), 0.0f, 1.0f)) : 0;
                if (eroded.ptr<uchar>(y)[x] && !o[x]) {
                    ++hist[(p[3 * x] * 29 + p[3 * x + 1] * 150 + p[3 * x + 2] * 77) >> 8];
                    ++n;
                }
            }
        }
        // Sclera = the brighter half of the non-iris eye pixels.
        int thr = 0;
        for (int acc = 0; thr < 255 && n > 0; ++thr) {
            acc += hist[thr];
            if (acc * 100 >= n * 55) break;
        }

        // The landmark iris can be off by a few pixels: also replace clearly
        // dark leftovers of the iris around it. The annulus is tight and warm
        // skin (lower lid / under-eye area) is excluded, so dark skin under the
        // eyelid is never whitened into a blotch when looking to the side.
        const float rExt = 1.25f * e.irisRadius;
        const float rExt2 = rExt * rExt;
        const int darkThr = thr - 30;
        bool extended = false;
        for (int y = 0; y < area.height; ++y) {
            const uchar* er = eroded.ptr<uchar>(y);
            uchar* o = orig.ptr<uchar>(y);
            const uchar* p = srcArea.ptr<uchar>(y);
            const float dy = static_cast<float>(area.y + y) - e.iris.y;
            for (int x = 0; x < area.width; ++x) {
                if (o[x] || !er[x]) continue;
                const float dx = static_cast<float>(area.x + x) - e.iris.x;
                if (dx * dx + dy * dy > rExt2) continue;
                if (dy > e.irisRadius * 0.40f) continue;
                const int lum = (p[3 * x] * 29 + p[3 * x + 1] * 150 + p[3 * x + 2] * 77) >> 8;
                const bool warmSkin = p[3 * x + 2] > p[3 * x] + 10;
                if (lum < darkThr && !warmSkin) {
                    o[x] = 255;
                    extended = true;
                }
            }
        }
        if (extended) {
            cv::dilate(orig, orig, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)), cv::Point(-1, -1), 1,
                       cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar::all(0));
            cv::bitwise_and(orig, hard, orig);
        }

        cv::Vec3f sum(0, 0, 0);
        int sn = 0;
        for (int y = 0; y < area.height; ++y) {
            const uchar* h = eroded.ptr<uchar>(y);
            const uchar* o = orig.ptr<uchar>(y);
            const uchar* p = srcArea.ptr<uchar>(y);
            float* nm = num.ptr<float>(y);
            float* dn = den.ptr<float>(y);
            for (int x = 0; x < area.width; ++x) {
                const int lum = (p[3 * x] * 29 + p[3 * x + 1] * 150 + p[3 * x + 2] * 77) >> 8;
                const bool sclera = h[x] && !o[x] && lum >= thr;
                dn[x] = sclera ? 1.0f : 0.0f;
                for (int c = 0; c < 3; ++c) nm[3 * x + c] = sclera ? static_cast<float>(p[3 * x + c]) : 0.0f;
                if (sclera) {
                    sum += cv::Vec3f(p[3 * x], p[3 * x + 1], p[3 * x + 2]);
                    ++sn;
                }
            }
        }
        const cv::Vec3f fallback = sn > 0 ? sum * (1.0f / static_cast<float>(sn)) : cv::Vec3f(190, 195, 205);
        const double sx = std::max(2.0, 0.30 * e.width), sy = std::max(1.0, 0.08 * e.width);
        cv::GaussianBlur(num, num, cv::Size(0, 0), sx, sy, cv::BORDER_CONSTANT | cv::BORDER_ISOLATED);
        cv::GaussianBlur(den, den, cv::Size(0, 0), sx, sy, cv::BORDER_CONSTANT | cv::BORDER_ISOLATED);

        for (int y = 0; y < area.height; ++y) {
            const uchar* o = orig.ptr<uchar>(y);
            const float* nm = num.ptr<float>(y);
            const float* dn = den.ptr<float>(y);
            uchar* c = clean.ptr<uchar>(y);
            for (int x = 0; x < area.width; ++x) {
                if (!o[x]) continue;
                // Blend towards the global sclera colour where support is weak.
                const float w = std::clamp(dn[x] * 8.0f, 0.0f, 1.0f);
                for (int k = 0; k < 3; ++k) {
                    const float est = dn[x] > 1e-4f ? nm[3 * x + k] / dn[x] : fallback[k];
                    const float fill = fallback[k] + (est - fallback[k]) * w;
                    const float a = o[x] * (1.0f / 255.0f);
                    c[3 * x + k] = cv::saturate_cast<uchar>(c[3 * x + k] + (fill - c[3 * x + k]) * a);
                }
            }
        }
    }

    float strength_ = 0.0f;
    float rerenderBlend_ = 0.0f;
    std::array<float, 2> radiusRatio_{0.0f, 0.0f};
    std::array<IrisTemplate, 2> templates_;
    std::array<cv::Point2f, 2> calibration_{cv::Point2f(0, 0), cv::Point2f(0, 0)};
    std::array<cv::Point2f, 2> calibAccum_{cv::Point2f(0, 0), cv::Point2f(0, 0)};
    int calibFramesLeft_ = 0;
    int calibCount_ = 0;
    bool calibrated_ = false;

    double clock_ = 0.0;
    std::vector<OneEuroFilter> frameFilters_;  // 4 per eye: mid x, mid y, width, roll
    cv::Point3f forwardS_{0, 0, -1};
    bool forwardInit_ = false;
    std::array<cv::Point2f, 2> localTarget_{cv::Point2f(0, 0), cv::Point2f(0, 0)};
    std::array<bool, 2> localInit_{false, false};
    std::array<float, 2> colourGain_{1.0f, 1.0f};
    std::array<cv::Vec3f, 2> colourOffset_{cv::Vec3f(0, 0, 0), cv::Vec3f(0, 0, 0)};
    std::array<bool, 2> colourInit_{false, false};

    NeuralGaze* neural_ = nullptr;
    cv::Mat hard_, eroded_, dist_, mapX_, mapY_, warped_, clean_, orig_, numF_, denF_, irisLayer_, irisAlpha_;
    cv::Mat sampleT_, visT_, filledT_, holeT_, discT_, discSoftT_;
    int discArea_ = 1;
    std::vector<cv::Point> polygon_;
};

}  // namespace ec
