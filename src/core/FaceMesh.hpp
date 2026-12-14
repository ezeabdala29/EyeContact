#pragma once
// -----------------------------------------------------------------------------
//  Face mesh inference (MediaPipe Face Mesh V2, 478 points incl. iris) with
//  ONNX Runtime + DirectML, plus the Haar-based face (re)acquisition.
// -----------------------------------------------------------------------------
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <dml_provider_factory.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

#include "MeshTopology.hpp"

namespace ec {

// Square, rotated region of interest in frame coordinates.
struct FaceRoi {
    cv::Point2f center{};
    float size = 0.0f;      // side length in pixels
    float angleDeg = 0.0f;  // roll of the face (eye line), degrees
};

// ROI for the next frame from the current landmarks (rotation-aware bbox).
inline FaceRoi roiFromLandmarks(const std::vector<cv::Point3f>& lm, float scale = 1.5f) {
    const cv::Point3f a = lm[mesh::kRightEyeOuter];
    const cv::Point3f b = lm[mesh::kLeftEyeOuter];
    const float angle = std::atan2(b.y - a.y, b.x - a.x);
    const float c = std::cos(angle);
    const float s = std::sin(angle);

    cv::Point2f centroid(0.0f, 0.0f);
    for (const auto& p : lm) centroid += cv::Point2f(p.x, p.y);
    centroid *= 1.0f / static_cast<float>(lm.size());

    float minX = std::numeric_limits<float>::max(), minY = minX;
    float maxX = -minX, maxY = -minX;
    for (const auto& p : lm) {
        const float dx = p.x - centroid.x;
        const float dy = p.y - centroid.y;
        const float rx = dx * c + dy * s;
        const float ry = -dx * s + dy * c;
        minX = std::min(minX, rx);
        maxX = std::max(maxX, rx);
        minY = std::min(minY, ry);
        maxY = std::max(maxY, ry);
    }
    const float bx = 0.5f * (minX + maxX);
    const float by = 0.5f * (minY + maxY);

    FaceRoi roi;
    roi.center = cv::Point2f(centroid.x + bx * c - by * s, centroid.y + bx * s + by * c);
    roi.size = std::max(maxX - minX, maxY - minY) * scale;
    roi.angleDeg = angle * 180.0f / static_cast<float>(CV_PI);
    return roi;
}

inline bool landmarksLookValid(const std::vector<cv::Point3f>& lm, const cv::Size& frame, float minSide = 40.0f) {
    if (lm.size() < mesh::kLandmarkCount) return false;
    float minX = std::numeric_limits<float>::max(), minY = minX, maxX = -minX, maxY = -minX;
    for (const auto& p : lm) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
        minX = std::min(minX, p.x);
        maxX = std::max(maxX, p.x);
        minY = std::min(minY, p.y);
        maxY = std::max(maxY, p.y);
    }
    if (maxX - minX < minSide || maxY - minY < minSide) return false;
    const float cx = 0.5f * (minX + maxX), cy = 0.5f * (minY + maxY);
    return cx >= 0.0f && cy >= 0.0f && cx < static_cast<float>(frame.width) && cy < static_cast<float>(frame.height);
}

// ---------------------------------------------------------------- FaceMesh --
class FaceMeshModel {
public:
    FaceMeshModel(const std::filesystem::path& modelPath, bool preferDirectML)
        : env_(ORT_LOGGING_LEVEL_ERROR, "EyeContactCPP"),
          memoryInfo_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        createSession(modelPath, preferDirectML);
        inspectModel();
        const int s = inputSize_;
        inputData_.assign(static_cast<std::size_t>(3) * s * s, 0.0f);
        crop_.create(s, s, CV_8UC3);
        cropRgb_.create(s, s, CV_8UC3);
        cropFloat_.create(s, s, CV_32FC3);
        if (nchw_) {
            for (int c = 0; c < 3; ++c)
                planes_[c] = cv::Mat(s, s, CV_32FC1, inputData_.data() + static_cast<std::size_t>(c) * s * s);
        } else {
            nhwcView_ = cv::Mat(s, s, CV_32FC3, inputData_.data());
        }
    }

    [[nodiscard]] const std::string& provider() const noexcept { return provider_; }
    [[nodiscard]] bool usingDirectML() const noexcept { return directML_; }
    [[nodiscard]] int inputSize() const noexcept { return inputSize_; }

    // Average inference time (ms) on a synthetic frame, after a warm-up.
    double benchmark(int iterations = 15) {
        cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(128, 128, 128));
        cv::randu(frame, cv::Scalar::all(0), cv::Scalar::all(255));
        FaceRoi roi;
        roi.center = {320, 240};
        roi.size = 300;
        std::vector<cv::Point3f> lm;
        float presence = 0;
        for (int i = 0; i < 3; ++i) infer(frame, roi, lm, presence);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) infer(frame, roi, lm, presence);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iterations;
    }

    // Landmarks in frame pixels (x, y) and depth z in the same pixel scale
    // (smaller z = closer to the camera). Returns false if no landmark tensor.
    bool infer(const cv::Mat& frameBgr, const FaceRoi& roi, std::vector<cv::Point3f>& out, float& presence) {
        if (roi.size < 8.0f) return false;
        const double size = static_cast<double>(inputSize_);
        const double scale = size / static_cast<double>(roi.size);
        const double angle = static_cast<double>(roi.angleDeg) * CV_PI / 180.0;
        const double alpha = scale * std::cos(angle);
        const double beta = scale * std::sin(angle);
        const double cx = roi.center.x, cy = roi.center.y;
        const cv::Matx23d m(alpha, beta, (1.0 - alpha) * cx - beta * cy + (size * 0.5 - cx),
                            -beta, alpha, beta * cx + (1.0 - alpha) * cy + (size * 0.5 - cy));

        cv::warpAffine(frameBgr, crop_, m, crop_.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar::all(0));
        cv::cvtColor(crop_, cropRgb_, cv::COLOR_BGR2RGB);
        if (nchw_) {
            cropRgb_.convertTo(cropFloat_, CV_32FC3, 1.0 / 255.0);
            cv::split(cropFloat_, planes_.data());
        } else {
            cropRgb_.convertTo(nhwcView_, CV_32FC3, 1.0 / 255.0);
        }

        Ort::Value input = Ort::Value::CreateTensor<float>(memoryInfo_, inputData_.data(), inputData_.size(),
                                                           inputShape_.data(), inputShape_.size());
        const char* inputName = inputName_.c_str();
        std::vector<Ort::Value> outputs = session_->Run(Ort::RunOptions{nullptr}, &inputName, &input, 1,
                                                        outputNamePtrs_.data(), outputNamePtrs_.size());

        const float* lmData = nullptr;
        float presenceLogit = std::numeric_limits<float>::quiet_NaN();
        float presenceFallback = std::numeric_limits<float>::quiet_NaN();
        for (auto& value : outputs) {
            if (!value.IsTensor()) continue;
            auto info = value.GetTensorTypeAndShapeInfo();
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) continue;
            const std::size_t count = info.GetElementCount();
            const float* data = value.GetTensorData<float>();
            if (lmData == nullptr && count >= mesh::kLandmarkCount * 3) {
                lmData = data;
            } else if (count == 1) {
                // MediaPipe's face flag is the rank-4 [1,1,1,1] logit (Identity_1);
                // the extra rank-2 scalar of this export is not a presence score.
                if (info.GetShape().size() == 4 && std::isnan(presenceLogit)) presenceLogit = data[0];
                else if (std::isnan(presenceFallback)) presenceFallback = data[0];
            }
        }
        if (lmData == nullptr) return false;
        const float raw = std::isnan(presenceLogit) ? presenceFallback : presenceLogit;
        presence = std::isnan(raw) ? 1.0f : 1.0f / (1.0f + std::exp(-raw));

        float maxAbs = 0.0f;
        for (std::size_t i = 0; i < mesh::kLandmarkCount; ++i)
            maxAbs = std::max({maxAbs, std::abs(lmData[3 * i]), std::abs(lmData[3 * i + 1])});
        const float coordScale = maxAbs <= 2.0f ? static_cast<float>(size) : 1.0f;

        const double det = alpha * alpha + beta * beta;
        const double i00 = alpha / det, i01 = -beta / det, i10 = beta / det, i11 = alpha / det;
        const double tx = m(0, 2), ty = m(1, 2);
        const double i02 = -(i00 * tx + i01 * ty), i12 = -(i10 * tx + i11 * ty);
        const float zScale = static_cast<float>(1.0 / scale) * coordScale;

        out.resize(mesh::kLandmarkCount);
        for (std::size_t i = 0; i < mesh::kLandmarkCount; ++i) {
            const double x = static_cast<double>(lmData[3 * i]) * coordScale;
            const double y = static_cast<double>(lmData[3 * i + 1]) * coordScale;
            out[i] = cv::Point3f(static_cast<float>(i00 * x + i01 * y + i02), static_cast<float>(i10 * x + i11 * y + i12),
                                 lmData[3 * i + 2] * zScale);
        }
        return true;
    }

private:
    void createSession(const std::filesystem::path& modelPath, bool preferDirectML) {
        if (preferDirectML) {
            Ort::SessionOptions dml;
            dml.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            dml.DisableMemPattern();
            dml.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            try {
#pragma warning(push)
#pragma warning(disable : 4996)
                Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(dml, 0));
#pragma warning(pop)
                session_ = std::make_unique<Ort::Session>(env_, modelPath.c_str(), dml);
                provider_ = "DirectML";
                directML_ = true;
                return;
            } catch (const Ort::Exception& e) {
                std::cerr << "[WARN] DirectML not available (" << e.what() << "). Using CPU.\n";
            }
        }
        Ort::SessionOptions cpu;
        cpu.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        cpu.SetIntraOpNumThreads(4);  // measured fastest on 4C/8T Ryzen 3 7320U
        session_ = std::make_unique<Ort::Session>(env_, modelPath.c_str(), cpu);
        provider_ = "CPU";
        directML_ = false;
    }

    void inspectModel() {
        Ort::AllocatorWithDefaultOptions allocator;
        if (session_->GetInputCount() < 1 || session_->GetOutputCount() < 1)
            throw std::runtime_error("The ONNX model has no inputs or no outputs.");
        inputName_ = session_->GetInputNameAllocated(0, allocator).get();
        Ort::TypeInfo typeInfo = session_->GetInputTypeInfo(0);
        auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
        if (tensorInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("The model input must be float32.");
        const std::vector<int64_t> shape = tensorInfo.GetShape();
        if (shape.size() != 4) throw std::runtime_error("The model input must be a 4-D image tensor.");
        auto dimOr = [](int64_t d, int64_t fallback) { return d > 0 ? d : fallback; };
        if (shape[3] == 3) {
            nchw_ = false;
            inputSize_ = static_cast<int>(dimOr(shape[1], 256));
        } else if (shape[1] == 3) {
            nchw_ = true;
            inputSize_ = static_cast<int>(dimOr(shape[2], 256));
        } else {
            throw std::runtime_error("Unsupported input layout: expected [N,H,W,3] or [N,3,H,W].");
        }
        const int64_t s = inputSize_;
        inputShape_ = nchw_ ? std::vector<int64_t>{1, 3, s, s} : std::vector<int64_t>{1, s, s, 3};
        const std::size_t outputCount = session_->GetOutputCount();
        outputNames_.reserve(outputCount);
        for (std::size_t i = 0; i < outputCount; ++i)
            outputNames_.emplace_back(session_->GetOutputNameAllocated(i, allocator).get());
        for (const auto& name : outputNames_) outputNamePtrs_.push_back(name.c_str());
    }

    Ort::Env env_;
    Ort::MemoryInfo memoryInfo_;
    std::unique_ptr<Ort::Session> session_;
    std::string provider_;
    bool directML_ = false;
    std::string inputName_;
    std::vector<std::string> outputNames_;
    std::vector<const char*> outputNamePtrs_;
    std::vector<int64_t> inputShape_;
    int inputSize_ = 256;
    bool nchw_ = false;
    std::vector<float> inputData_;
    cv::Mat crop_, cropRgb_, cropFloat_, nhwcView_;
    std::array<cv::Mat, 3> planes_;
};

// ------------------------------------------------------------ FaceDetector --
// Used only while the face is lost. YuNet (a small CNN, OpenCV Zoo, MIT)
// when its model is present: the Haar cascade misses faces with thick
// glasses frames in roughly half the frames of a real session, which left
// the gaze uncorrected until it happened to fire. Haar is the fallback.
class FaceDetector {
public:
    explicit FaceDetector(const std::filesystem::path& cascadePath, const std::filesystem::path& yunetPath = {}) {
        if (!yunetPath.empty() && std::filesystem::exists(yunetPath)) {
            try {
                yunet_ = cv::FaceDetectorYN::create(yunetPath.string(), "", cv::Size(kWorkWidth, kWorkWidth), 0.6f, 0.3f, 5);
            } catch (const cv::Exception&) {
                yunet_.release();
            }
        }
        if (!yunet_ && !cascade_.load(cascadePath.string()))
            throw std::runtime_error("Could not load Haar cascade: " + cascadePath.string());
        faces_.reserve(16);
    }

    [[nodiscard]] bool usesYuNet() const noexcept { return static_cast<bool>(yunet_); }

    std::optional<FaceRoi> detect(const cv::Mat& frameBgr) {
        const double scale = static_cast<double>(kWorkWidth) / frameBgr.cols;
        const cv::Size workSize(kWorkWidth, std::max(1, static_cast<int>(std::lround(frameBgr.rows * scale))));
        cv::resize(frameBgr, small_, workSize, 0.0, 0.0, cv::INTER_AREA);
        if (yunet_) return detectYuNet(scale);
        cv::cvtColor(small_, gray_, cv::COLOR_BGR2GRAY);
        cv::equalizeHist(gray_, gray_);
        faces_.clear();
        cascade_.detectMultiScale(gray_, faces_, 1.1, 3, cv::CASCADE_SCALE_IMAGE, cv::Size(24, 24));
        if (faces_.empty()) return std::nullopt;
        const cv::Rect best = *std::max_element(faces_.begin(), faces_.end(),
                                                [](const cv::Rect& a, const cv::Rect& b) { return a.area() < b.area(); });
        const float inv = static_cast<float>(1.0 / scale);
        FaceRoi roi;
        roi.center = cv::Point2f((best.x + best.width * 0.5f) * inv, (best.y + best.height * 0.55f) * inv);
        roi.size = static_cast<float>(std::max(best.width, best.height)) * inv * 1.6f;
        return roi;
    }

private:
    std::optional<FaceRoi> detectYuNet(double scale) {
        yunet_->setInputSize(small_.size());
        yunet_->detect(small_, yunetOut_);
        if (yunetOut_.empty()) return std::nullopt;
        int best = 0;  // largest face
        for (int i = 1; i < yunetOut_.rows; ++i)
            if (yunetOut_.at<float>(i, 2) * yunetOut_.at<float>(i, 3) > yunetOut_.at<float>(best, 2) * yunetOut_.at<float>(best, 3))
                best = i;
        const float x = yunetOut_.at<float>(best, 0), y = yunetOut_.at<float>(best, 1);
        const float w = yunetOut_.at<float>(best, 2), h = yunetOut_.at<float>(best, 3);
        const float inv = static_cast<float>(1.0 / scale);
        FaceRoi roi;
        roi.center = cv::Point2f((x + w * 0.5f) * inv, (y + h * 0.5f) * inv);
        roi.size = std::max(w, h) * inv * 1.5f;
        return roi;
    }

    static constexpr int kWorkWidth = 320;
    cv::Ptr<cv::FaceDetectorYN> yunet_;
    cv::Mat yunetOut_;
    cv::CascadeClassifier cascade_;
    cv::Mat small_, gray_;
    std::vector<cv::Rect> faces_;
};

}  // namespace ec
