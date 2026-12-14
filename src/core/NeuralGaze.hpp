#pragma once
// -----------------------------------------------------------------------------
//  NeuralGaze: neural eye-gaze redirection.
//
//  Model: the warping CNN of "Look at Me! Correcting Eye Gaze in Live Video
//  Communication" (Hsu, Wang, Lei, Chen; ACM TOMM 2019), BSD-3 licensed,
//  https://github.com/chihfanhsu/gaze_correction. One network per eye,
//  converted to ONNX by tests/eval/convert_gaze_warp.py (verified against the
//  original TensorFlow graph).
//
//  The network receives a 64x48 eye patch, six eye-contour anchor maps and a
//  redirection angle (vertical, horizontal; degrees) and predicts a dense flow
//  plus a light-correction map. The patch is warped by the flow and blended
//  back into the frame with a feathered border: the eye keeps the user's real
//  iris, eyelids, lashes and lighting.
//
//  Patch geometry follows the original code (box 1.5 eye widths wide, 1.125
//  high, 7/12 of it above the corner line), but is sampled with a rotated,
//  sub-pixel affine transform so head roll and landmark motion stay smooth.
// -----------------------------------------------------------------------------
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <dml_provider_factory.h>
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace ec {

class NeuralGaze {
public:
    static constexpr int kW = 64;
    static constexpr int kH = 48;
    static constexpr int kAnchors = 6;
    static constexpr float kMaxAngle = 25.0f;   // horizontal: trained range
    static constexpr float kMaxAngleV = 35.0f;  // vertical: the network mostly moves the lids, so it needs more

    // Eye geometry, frame pixels. `pts` in the model's order: image-left eye
    // (subject's right): 33,160,158,133,153,144; image-right eye (subject's
    // left): 263,387,385,362,380,373. `a`/`b` are the image-left and
    // image-right corners.
    struct EyeInput {
        std::array<cv::Point2f, kAnchors> pts{};
        cv::Point2f a{}, b{};
        cv::Point2f iris{};  // iris centre (landmark 468 / 473)
    };

    // Iris displacement per degree, eye widths, per direction. The network
    // does not respond symmetrically (it moves one user's iris almost twice
    // as far to one side as to the other), so a single gain over-corrects
    // the strong directions. Measured per user by the pipeline with the face
    // mesh itself (see Pipeline::calibrateNeural), which is the same sensor
    // the corrector steers by, so the correction neither falls short nor
    // overshoots in any direction.
    struct Gain {
        float hPos = 0.0050f, hNeg = 0.0050f;  // towards +x / -x of the image
        float vPos = 0.0042f, vNeg = 0.0042f;  // up / down (positive V = up)
        bool measured = false;
    };

    NeuralGaze(const std::filesystem::path& leftEyeModel, const std::filesystem::path& rightEyeModel,
               bool preferDirectML = false)
        : env_(ORT_LOGGING_LEVEL_WARNING, "NeuralGaze"),
          memoryInfo_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        createSessions(leftEyeModel, rightEyeModel, preferDirectML);
        img_.resize(static_cast<std::size_t>(kH) * kW * 3);
        anchor_.resize(static_cast<std::size_t>(kH) * kW * kAnchors * 2);
        patch_.create(kH, kW, CV_8UC3);
        out_.create(kH, kW, CV_8UC3);
        mapX_.create(kH, kW, CV_32FC1);
        mapY_.create(kH, kW, CV_32FC1);
        // Feathered paste mask: the original replaced the patch minus a 3-4 px
        // border; here the border fades smoothly so no seam is ever visible.
        mask_.create(kH, kW, CV_32FC1);
        for (int y = 0; y < kH; ++y)
            for (int x = 0; x < kW; ++x) {
                const float dx = std::min(x, kW - 1 - x) - 3.0f, dy = std::min(y, kH - 1 - y) - 3.0f;
                const float t = std::clamp(std::min(dx / 5.0f, dy / 5.0f), 0.0f, 1.0f);
                mask_.at<float>(y, x) = t * t * (3.0f - 2.0f * t);
            }
    }

    [[nodiscard]] const Gain& gain(int side) const noexcept { return gains_[side]; }
    void resetGains() noexcept { gains_ = {}; }

    void setGain(int side, const Gain& g) noexcept { gains_[side] = g; }

    // Range in which the network redirects cleanly. Beyond it the eye tears,
    // smears or ends half under a lid, so (as NVIDIA Broadcast does) the
    // correction fades out there and the real eyes are shown.
    static constexpr float kCleanH = 18.0f, kCleanV = 25.0f;

    // How much of the clean range a wanted shift needs (1 = at its edge).
    [[nodiscard]] float rangeUse(const cv::Point2f& wanted, int side) const {
        const Gain& g = gains_[side];
        const float h = std::abs(wanted.x) / (wanted.x >= 0 ? g.hPos : g.hNeg);
        const float v = std::abs(wanted.y) / (wanted.y <= 0 ? g.vPos : g.vNeg);
        return std::max(h / kCleanH, v / kCleanV);
    }

    // Converts a wanted iris shift (eye-local: x along the eye towards the
    // image right, y down; eye widths) into angles with the gain of that
    // direction, within the trained range; returns the expected shift.
    cv::Point2f anglesFor(const cv::Point2f& wanted, int side, float& vDeg, float& hDeg) const {
        const Gain& g = gains_[side];
        const float gh = wanted.x >= 0 ? g.hPos : g.hNeg;
        const float gv = wanted.y <= 0 ? g.vPos : g.vNeg;
        hDeg = std::clamp(wanted.x / gh, -kMaxAngle, kMaxAngle);
        vDeg = std::clamp(-wanted.y / gv, -kMaxAngleV, kMaxAngleV);  // positive V moves the iris up
        return {hDeg * gh, -vDeg * gv};
    }

    // Frame rectangle the patch of this eye covers.
    [[nodiscard]] cv::Rect frameRect(const EyeInput& e, const cv::Size& frame) const {
        return frameBox(patchTransform(e), frame);
    }

    // Redirects one eye of `dst` (sampled from `src`). Returns false when the
    // patch falls outside the frame.
    // `irisShift` (frame px): where the iris is expected to move; used to
    // carry its corneal highlight along (the warp blurs it away).
    bool redirect(const cv::Mat& src, cv::Mat& dst, const EyeInput& e, int side, float vDeg, float hDeg, float blend = 1.0f,
                  const cv::Point2f& irisShift = {}) {
        const cv::Matx23f A = patchTransform(e);
        if (!samplePatch(src, A)) return false;
        fillAnchors(e, A);
        runPatch(side, vDeg, hDeg);
        if (e.iris != cv::Point2f()) keepCatchlight(apply(A, e.iris), cv::Point2f(A(0, 0) * irisShift.x + A(0, 1) * irisShift.y,
                                                                                    A(1, 0) * irisShift.x + A(1, 1) * irisShift.y));
        const cv::Mat& out = out_;
        // Paste back: inverse affine of the corrected patch and of the mask.
        const cv::Rect box = frameBox(A, src.size());
        if (box.width <= 0 || box.height <= 0) return false;
        cv::Matx23f Abox = A;  // frame -> patch, for pixels local to `box`
        Abox(0, 2) += A(0, 0) * static_cast<float>(box.x) + A(0, 1) * static_cast<float>(box.y);
        Abox(1, 2) += A(1, 0) * static_cast<float>(box.x) + A(1, 1) * static_cast<float>(box.y);
        cv::warpAffine(out, back_, Abox, box.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_REPLICATE);
        cv::warpAffine(mask_, backMask_, Abox, box.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_CONSTANT,
                       cv::Scalar::all(0));
        for (int y = 0; y < box.height; ++y) {
            const float* m = backMask_.ptr<float>(y);
            const uchar* b = back_.ptr<uchar>(y);
            uchar* d = dst.ptr<uchar>(box.y + y) + 3 * box.x;
            for (int x = 0; x < box.width; ++x) {
                const float a = m[x] * blend;
                if (a <= 0.002f) continue;
                for (int c = 0; c < 3; ++c) d[3 * x + c] = cv::saturate_cast<uchar>(d[3 * x + c] + (b[3 * x + c] - d[3 * x + c]) * a);
            }
        }
        return true;
    }

    [[nodiscard]] const std::string& provider() const noexcept { return provider_; }

private:
    void createSessions(const std::filesystem::path& l, const std::filesystem::path& r, bool preferDirectML) {
        // Side 0 = image-left eye (the "R" network), side 1 = image-right ("L").
        if (preferDirectML) {
            try {
                Ort::SessionOptions dml;
                dml.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
                dml.DisableMemPattern();
                dml.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
#pragma warning(push)
#pragma warning(disable : 4996)
                Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(dml, 0));
#pragma warning(pop)
                sessions_[0] = std::make_unique<Ort::Session>(env_, r.c_str(), dml);
                sessions_[1] = std::make_unique<Ort::Session>(env_, l.c_str(), dml);
                provider_ = "DirectML";
                return;
            } catch (const Ort::Exception& e) {
                std::cerr << "[WARN] Neural gaze on DirectML not available (" << e.what() << "). Using CPU.\n";
            }
        }
        Ort::SessionOptions so;
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.SetIntraOpNumThreads(4);
        sessions_[0] = std::make_unique<Ort::Session>(env_, r.c_str(), so);
        sessions_[1] = std::make_unique<Ort::Session>(env_, l.c_str(), so);
        provider_ = "CPU";
    }

    // frame -> patch affine (rotated with the eye, sub-pixel).
    static cv::Matx23f patchTransform(const EyeInput& e) {
        const cv::Point2f mid = (e.a + e.b) * 0.5f;
        const float len = std::max(1.0f, static_cast<float>(cv::norm(e.b - e.a)));
        const float roll = std::atan2(e.b.y - e.a.y, e.b.x - e.a.x);
        const float bw = 0.75f * len, bh = 1.5f * bw;
        const float sx = static_cast<float>(kW) / (2.0f * bw), sy = static_cast<float>(kH) / bh;
        const float c = std::cos(roll), s = std::sin(roll);
        // p_patch = S * R(-roll) * (p - mid) + (bw*sx, bh*7/12*sy)
        const float ox = bw * sx, oy = bh * (7.0f / 12.0f) * sy;
        return cv::Matx23f(sx * c, sx * s, -(sx * c * mid.x + sx * s * mid.y) + ox, -sy * s, sy * c,
                           -(-sy * s * mid.x + sy * c * mid.y) + oy);
    }

    static cv::Point2f apply(const cv::Matx23f& A, const cv::Point2f& p) {
        return {A(0, 0) * p.x + A(0, 1) * p.y + A(0, 2), A(1, 0) * p.x + A(1, 1) * p.y + A(1, 2)};
    }

    static cv::Rect frameBox(const cv::Matx23f& A, const cv::Size& frame) {
        cv::Matx23f inv;
        cv::invertAffineTransform(A, inv);
        float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
        for (const cv::Point2f c : {cv::Point2f(0, 0), cv::Point2f(kW, 0), cv::Point2f(0, kH), cv::Point2f(kW, kH)}) {
            const cv::Point2f p = apply(inv, c);
            minX = std::min(minX, p.x);
            minY = std::min(minY, p.y);
            maxX = std::max(maxX, p.x);
            maxY = std::max(maxY, p.y);
        }
        const cv::Rect r(static_cast<int>(std::floor(minX)), static_cast<int>(std::floor(minY)),
                         static_cast<int>(std::ceil(maxX - minX)) + 1, static_cast<int>(std::ceil(maxY - minY)) + 1);
        return r & cv::Rect(0, 0, frame.width, frame.height);
    }

    bool samplePatch(const cv::Mat& src, const cv::Matx23f& A) {
        const cv::Rect box = frameBox(A, src.size());
        if (box.width < 8 || box.height < 6) return false;
        cv::warpAffine(src, patch_, A, cv::Size(kW, kH), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        // Light normalisation. The network was trained on well-lit eyes: in a
        // dim room its input is brightened (only what it sees; the warp moves
        // the original pixels), and the "add light" term of its output uses
        // this eye's own brightest tone (sclera / lids) instead of pure white,
        // which showed up as glowing blobs in the dark.
        std::array<std::array<int, 256>, 3> hist{};
        std::array<int, 256> luma{};
        int n = 0;
        for (int y = kH / 6; y < kH - kH / 6; ++y) {
            const uchar* p = patch_.ptr<uchar>(y);
            for (int x = kW / 6; x < kW - kW / 6; ++x, ++n) {
                for (int c = 0; c < 3; ++c) ++hist[c][p[3 * x + c]];
                ++luma[(p[3 * x] + 2 * p[3 * x + 1] + p[3 * x + 2]) / 4];
            }
        }
        auto pct = [n](const std::array<int, 256>& h, float q) {
            int acc = 0;
            for (int v = 0; v < 256; ++v)
                if ((acc += h[v]) >= static_cast<int>(q * static_cast<float>(n))) return v;
            return 255;
        };
        // Only in dim light: well-lit eyes keep exactly the original behaviour.
        const float bright = static_cast<float>(std::max(pct(luma, 0.95f), 1));
        const float dim = 1.0f - std::clamp((bright - 90.0f) / 70.0f, 0.0f, 1.0f);  // 1 below 90, 0 above 160
        for (int c = 0; c < 3; ++c)
            light_[c] = 255.0f + (static_cast<float>(std::max(pct(hist[c], 0.97f), 24)) - 255.0f) * dim;
        const float gain = 1.0f + (std::clamp(150.0f / bright, 1.0f, 4.0f) - 1.0f) * dim;
        for (int y = 0; y < kH; ++y) {
            const uchar* p = patch_.ptr<uchar>(y);
            float* d = img_.data() + static_cast<std::size_t>(y) * kW * 3;
            for (int i = 0; i < kW * 3; ++i) d[i] = std::min(1.0f, p[i] * gain * (1.0f / 255.0f));
        }
        return true;
    }

    void fillAnchors(const EyeInput& e, const cv::Matx23f& A) {
        std::array<cv::Point2f, kAnchors> q;
        for (int k = 0; k < kAnchors; ++k) {
            const cv::Point2f p = apply(A, e.pts[k]);
            q[k] = cv::Point2f(std::trunc(p.x), std::trunc(p.y));  // as in training (int())
        }
        float* d = anchor_.data();
        for (int y = 0; y < kH; ++y)
            for (int x = 0; x < kW; ++x)
                for (int k = 0; k < kAnchors; ++k) {
                    *d++ = static_cast<float>(x) - q[k].x;
                    *d++ = static_cast<float>(y) - q[k].y;
                }
    }

    // Runs the network on the current patch/anchors; returns the corrected patch.
    const cv::Mat& runPatch(int side, float vDeg, float hDeg) {
        const std::array<int64_t, 4> imgShape{1, kH, kW, 3};
        const std::array<int64_t, 4> ancShape{1, kH, kW, kAnchors * 2};
        const std::array<int64_t, 2> angShape{1, 2};
        std::array<float, 2> angle{vDeg, hDeg};
        std::array<Ort::Value, 3> inputs{
            Ort::Value::CreateTensor<float>(memoryInfo_, img_.data(), img_.size(), imgShape.data(), imgShape.size()),
            Ort::Value::CreateTensor<float>(memoryInfo_, anchor_.data(), anchor_.size(), ancShape.data(), ancShape.size()),
            Ort::Value::CreateTensor<float>(memoryInfo_, angle.data(), angle.size(), angShape.data(), angShape.size())};
        static const char* inNames[] = {"img", "anchor", "angle"};
        static const char* outNames[] = {"flow", "lcm"};
        auto outs = sessions_[side]->Run(Ort::RunOptions{nullptr}, inNames, inputs.data(), inputs.size(), outNames, 2);
        const float* flow = outs[0].GetTensorData<float>();
        const float* lcm = outs[1].GetTensorData<float>();
        const std::size_t plane = static_cast<std::size_t>(kH) * kW;
        // Same sampling grid as the original: x_pix = 0.5 * (gx + flow + 1) * W.
        for (int y = 0; y < kH; ++y) {
            float* mx = mapX_.ptr<float>(y);
            float* my = mapY_.ptr<float>(y);
            const float gy = -1.0f + 2.0f * static_cast<float>(y) / static_cast<float>(kH - 1);
            for (int x = 0; x < kW; ++x) {
                const float gx = -1.0f + 2.0f * static_cast<float>(x) / static_cast<float>(kW - 1);
                const std::size_t i = static_cast<std::size_t>(y) * kW + x;
                mx[x] = 0.5f * (gx + flow[i] + 1.0f) * static_cast<float>(kW);
                my[x] = 0.5f * (gy + flow[plane + i] + 1.0f) * static_cast<float>(kH);
            }
        }
        cv::remap(patch_, warped_, mapX_, mapY_, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        for (int y = 0; y < kH; ++y) {
            const uchar* w = warped_.ptr<uchar>(y);
            uchar* o = out_.ptr<uchar>(y);
            for (int x = 0; x < kW; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * kW + x;
                const float a = lcm[i], b = lcm[plane + i];
                for (int c = 0; c < 3; ++c) o[3 * x + c] = cv::saturate_cast<uchar>(w[3 * x + c] * a + light_[c] * b);
            }
        }
        return out_;
    }

    // The reflection of the screen / a lamp on the cornea is what makes eyes
    // look "at you", above all in dim light. It is a few pixels much brighter
    // than the pupil and iris around it: copy them from the original patch
    // onto the moved iris (patch px), softly, after the network's warp.
    void keepCatchlight(const cv::Point2f& iris, const cv::Point2f& shift) {
        constexpr int kR = 5;  // stays inside the iris (radius ~8 px in the patch)
        const int cx = static_cast<int>(std::lround(iris.x)), cy = static_cast<int>(std::lround(iris.y));
        if (cx < kR || cy < kR || cx >= kW - kR || cy >= kH - kR) return;
        std::array<int, 256> h{};
        int n = 0;
        auto luma = [](const uchar* p) { return (p[0] + 2 * p[1] + p[2]) / 4; };
        for (int y = cy - kR; y <= cy + kR; ++y)
            for (int x = cx - kR; x <= cx + kR; ++x)
                if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= kR * kR) {
                    ++h[luma(patch_.ptr<uchar>(y) + 3 * x)];
                    ++n;
                }
        int median = 0;
        for (int acc = 0; median < 255; ++median)
            if ((acc += h[median]) * 2 >= n) break;
        int bright = 0;
        for (int v = median + 40; v < 256; ++v) bright += h[v];
        if (bright == 0 || bright * 6 > n) return;  // none, or it is sclera rather than a highlight
        const int dx = static_cast<int>(std::lround(shift.x)), dy = static_cast<int>(std::lround(shift.y));
        for (int y = cy - kR; y <= cy + kR; ++y)
            for (int x = cx - kR; x <= cx + kR; ++x) {
                if ((x - cx) * (x - cx) + (y - cy) * (y - cy) > kR * kR) continue;
                const int tx = x + dx, ty = y + dy;
                if (tx < 0 || ty < 0 || tx >= kW || ty >= kH) continue;
                const uchar* s = patch_.ptr<uchar>(y) + 3 * x;
                const float w = std::clamp((static_cast<float>(luma(s) - median) - 30.0f) / 40.0f, 0.0f, 1.0f);
                if (w <= 0.0f) continue;
                uchar* o = out_.ptr<uchar>(ty) + 3 * tx;
                for (int c = 0; c < 3; ++c) o[c] = cv::saturate_cast<uchar>(o[c] + (std::max(o[c], s[c]) - o[c]) * w);
            }
    }

    Ort::Env env_;
    Ort::MemoryInfo memoryInfo_;
    std::array<float, 3> light_{255.0f, 255.0f, 255.0f};
    std::array<std::unique_ptr<Ort::Session>, 2> sessions_;
    std::string provider_;
    std::array<Gain, 2> gains_{};
    std::vector<float> img_, anchor_;
    cv::Mat patch_, warped_, out_, mapX_, mapY_, mask_, back_, backMask_;
};

}  // namespace ec
