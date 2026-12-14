#pragma once
// -----------------------------------------------------------------------------
//  Deglare: removes specular reflections of glasses lenses around the eyes.
//
//  A reflection is a small, bright, desaturated blob that stands out from its
//  surroundings. It is found with a white top-hat (bright detail smaller than
//  the kernel) plus brightness / saturation gates, then filled with Telea
//  inpainting and blended back with a soft mask.
//
//    * Eye level:  only inside the eyelid polygon. The gate is relative to the
//                  sclera brightness so the white of the eye is never removed.
//    * Lens level: also on the skin covered by the lens (an ellipse around the
//                  eye). The glasses frame itself is dark and is never a
//                  candidate, so it stays intact.
//
//  Large uniform washes (a whole lens reflecting a bright screen) are not
//  small bright blobs and cannot be recovered by any filter: they are left
//  untouched rather than smeared.
// -----------------------------------------------------------------------------
#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

#include "MeshTopology.hpp"

namespace ec {

enum class DeglareLevel { Off = 0, Eyes = 1, Lens = 2 };

struct DeglareSettings {
    DeglareLevel level = DeglareLevel::Lens;
    float strength = 1.0f;     // 0..1 blend of the inpainted result
    float sensitivity = 0.5f;  // 0..1, higher removes dimmer reflections
    bool tint = true;          // Lens level: also remove diffuse coloured reflections
};

class Deglare {
public:
    static constexpr int kMaxSide = 512;

    Deglare() {
        patch_.create(kMaxSide, kMaxSide, CV_8UC3);
        value_.create(kMaxSide, kMaxSide, CV_8UC1);
        tophat_.create(kMaxSide, kMaxSide, CV_8UC1);
        region_.create(kMaxSide, kMaxSide, CV_8UC1);
        eyeMask_.create(kMaxSide, kMaxSide, CV_8UC1);
        candidates_.create(kMaxSide, kMaxSide, CV_8UC1);
        soft_.create(kMaxSide, kMaxSide, CV_32FC1);
        polygon_.reserve(16);
    }

    // Cleans `frame` in place. `debugMask` (optional, CV_8UC1 frame-sized)
    // receives 255 where a reflection was removed. Returns removed pixel count.
    int process(cv::Mat& frame, const std::vector<cv::Point3f>& lm, const DeglareSettings& settings,
                cv::Mat* debugMask = nullptr) {
        if (debugMask != nullptr) {
            debugMask->create(frame.size(), CV_8UC1);
            debugMask->setTo(cv::Scalar::all(0));
        }
        if (settings.level == DeglareLevel::Off || settings.strength <= 0.0f || lm.size() < mesh::kLandmarkCount) return 0;
        const Lens r = lensOf(lm, mesh::kRightEyeOuter, mesh::kRightEyeInner);
        const Lens l = lensOf(lm, mesh::kLeftEyeOuter, mesh::kLeftEyeInner);
        // Lens-wide processing only makes sense when glasses are actually worn:
        // on bare skin, natural colour variation (cheeks, under-eye) would be
        // mistaken for reflections. Without glasses, fall back to the eye level.
        DeglareSettings eff = settings;
        if (settings.level == DeglareLevel::Lens) {
            // A glasses frame has two rims; an object near one eye (hand, phone,
            // hair) rarely mimics both, so the weaker eye decides.
            const float score = std::min(frameScoreImpl(frame, r), frameScoreImpl(frame, l));
            glassesScore_ = glassesInit_ ? glassesScore_ * 0.8f + score * 0.2f : score;
            glassesInit_ = true;
            glasses_ = glasses_ ? glassesScore_ > 0.30f : glassesScore_ > 0.50f;
            if (!glasses_) eff.level = DeglareLevel::Eyes;
        }
        int removed = 0;
        removed += processEye(frame, lm, mesh::kRightEyeContour, mesh::kRightEyeOuter, mesh::kRightEyeInner, eff, debugMask);
        removed += processEye(frame, lm, mesh::kLeftEyeContour, mesh::kLeftEyeOuter, mesh::kLeftEyeInner, eff, debugMask);
        if (eff.level == DeglareLevel::Lens && eff.tint) {
            faceHull_.clear();
            for (const auto& p : lm) faceHull_.emplace_back(p.x, p.y);
            cv::convexHull(std::vector<cv::Point2f>(faceHull_), faceHull_);
            removed += removeTint(frame, lm, mesh::kRightEyeContour, r, l, settings, debugMask);
            removed += removeTint(frame, lm, mesh::kLeftEyeContour, l, r, settings, debugMask);
        }
        return removed;
    }

    // True when the last frames showed a glasses frame (Lens level only).
    [[nodiscard]] bool glassesDetected() const noexcept { return glasses_; }
    [[nodiscard]] float glassesScore() const noexcept { return glassesScore_; }
    void reset() noexcept {
        glassesInit_ = false;
        glasses_ = false;
        glassesScore_ = 0.0f;
    }

private:
    static int oddClamp(float v, int lo, int hi) {
        int k = std::clamp(static_cast<int>(std::lround(v)), lo, hi);
        return (k % 2 == 0) ? k + 1 : k;
    }

    int processEye(cv::Mat& frame, const std::vector<cv::Point3f>& lm, const std::array<int, 16>& contour, int outerIdx,
                   int innerIdx, const DeglareSettings& s, cv::Mat* debugMask) {
        const cv::Point2f outer(lm[outerIdx].x, lm[outerIdx].y);
        const cv::Point2f inner(lm[innerIdx].x, lm[innerIdx].y);
        const cv::Point2f center = (outer + inner) * 0.5f;
        const cv::Point2f axis = inner - outer;
        const float eyeWidth = std::sqrt(axis.dot(axis));
        if (eyeWidth < 8.0f) return 0;
        const float rollDeg = std::atan2(axis.y, axis.x) * 180.0f / static_cast<float>(CV_PI);
        const bool lens = s.level == DeglareLevel::Lens;

        // Region: lens ellipse or eye bounding box, plus a margin for the filters.
        const cv::Size2f lensAxes(eyeWidth * 1.05f, eyeWidth * 0.8f);
        cv::Rect area;
        if (lens) {
            area = cv::RotatedRect(center, cv::Size2f(lensAxes.width * 2.0f, lensAxes.height * 2.0f), rollDeg).boundingRect();
        } else {
            std::vector<cv::Point2f> pts;
            pts.reserve(16);
            for (int idx : contour) pts.emplace_back(lm[idx].x, lm[idx].y);
            area = cv::boundingRect(pts);
        }
        const int pad = 8;
        area = cv::Rect(area.x - pad, area.y - pad, area.width + 2 * pad, area.height + 2 * pad) &
               cv::Rect(0, 0, frame.cols, frame.rows);
        if (area.width < 8 || area.height < 8 || area.width > kMaxSide || area.height > kMaxSide) return 0;

        const cv::Rect local(0, 0, area.width, area.height);
        cv::Mat patch = patch_(local), value = value_(local), tophat = tophat_(local);
        cv::Mat region = region_(local), eyeMask = eyeMask_(local), cand = candidates_(local), soft = soft_(local);
        frame(area).copyTo(patch);

        // Eyelid polygon and processing region in patch coordinates.
        polygon_.clear();
        for (int idx : contour)
            polygon_.emplace_back(static_cast<int>(std::lround(lm[idx].x)) - area.x, static_cast<int>(std::lround(lm[idx].y)) - area.y);
        eyeMask.setTo(cv::Scalar::all(0));
        const cv::Point* pp = polygon_.data();
        const int np = static_cast<int>(polygon_.size());
        cv::fillPoly(eyeMask, &pp, &np, 1, cv::Scalar(255), cv::LINE_8);
        region.setTo(cv::Scalar::all(0));
        if (lens) {
            cv::ellipse(region, cv::RotatedRect(center - cv::Point2f(static_cast<float>(area.x), static_cast<float>(area.y)),
                                                cv::Size2f(lensAxes.width * 2.0f, lensAxes.height * 2.0f), rollDeg),
                        cv::Scalar(255), cv::FILLED, cv::LINE_8);
            cv::bitwise_or(region, eyeMask, region);
        } else {
            eyeMask.copyTo(region);
        }

        // Brightness V = max(B,G,R); white top-hat isolates small bright detail.
        for (int y = 0; y < area.height; ++y) {
            const uchar* p = patch.ptr<uchar>(y);
            uchar* v = value.ptr<uchar>(y);
            for (int x = 0; x < area.width; ++x) v[x] = std::max({p[3 * x], p[3 * x + 1], p[3 * x + 2]});
        }
        const int kEye = oddClamp(eyeWidth * 0.22f, 5, 15);
        const int kLens = oddClamp(eyeWidth * 0.45f, 9, 31);
        cv::morphologyEx(value, tophat, cv::MORPH_TOPHAT,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(lens ? kLens : kEye, lens ? kLens : kEye)),
                         cv::Point(-1, -1), 1, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);

        // Sclera reference: 85th percentile of V inside the eye.
        std::array<int, 256> hist{};
        int eyeCount = 0;
        for (int y = 0; y < area.height; ++y) {
            const uchar* m = eyeMask.ptr<uchar>(y);
            const uchar* v = value.ptr<uchar>(y);
            for (int x = 0; x < area.width; ++x)
                if (m[x]) {
                    ++hist[v[x]];
                    ++eyeCount;
                }
        }
        int scleraP85 = 200;
        if (eyeCount > 0) {
            int acc = 0;
            for (int i = 0; i < 256; ++i) {
                acc += hist[i];
                if (acc >= eyeCount * 85 / 100) {
                    scleraP85 = i;
                    break;
                }
            }
        }

        const float sens = std::clamp(s.sensitivity, 0.0f, 1.0f);
        const int eyeAbs = std::max(scleraP85 + static_cast<int>(18 - 6 * sens), static_cast<int>(225 - 35 * sens));
        const int eyeTop = static_cast<int>(28 - 14 * sens);
        const int lensAbs = static_cast<int>(228 - 40 * sens);
        const int lensTop = static_cast<int>(34 - 16 * sens);
        // Specular glints are near-white; skin (even pale skin) is more saturated.
        const float lensSat = 0.16f + 0.06f * sens;
        int count = 0, regionCount = 0;
        for (int y = 0; y < area.height; ++y) {
            const uchar* p = patch.ptr<uchar>(y);
            const uchar* v = value.ptr<uchar>(y);
            const uchar* t = tophat.ptr<uchar>(y);
            const uchar* r = region.ptr<uchar>(y);
            const uchar* m = eyeMask.ptr<uchar>(y);
            uchar* c = cand.ptr<uchar>(y);
            for (int x = 0; x < area.width; ++x) {
                c[x] = 0;
                if (!r[x]) continue;
                ++regionCount;
                if (m[x]) {
                    if (v[x] >= eyeAbs && t[x] >= eyeTop) c[x] = 255;
                } else {
                    const int mn = std::min({p[3 * x], p[3 * x + 1], p[3 * x + 2]});
                    const float sat = v[x] > 0 ? static_cast<float>(v[x] - mn) / static_cast<float>(v[x]) : 0.0f;
                    if (v[x] >= lensAbs && t[x] >= lensTop && sat < lensSat) c[x] = 255;
                }
                if (c[x]) ++count;
            }
        }
        if (count == 0 || regionCount == 0) return 0;
        // A huge area is a uniform wash, not removable reflections.
        if (count > regionCount * 35 / 100) return 0;

        // Grow the candidates a little; glints found inside the eye stay inside
        // the eyelids, lens glints stay inside the lens region.
        const cv::Mat k5 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
        cv::bitwise_and(cand, eyeMask, candEye_);
        cv::bitwise_xor(cand, candEye_, cand);
        cv::dilate(candEye_, candEye_, k5, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar::all(0));
        cv::dilate(cand, cand, k5, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar::all(0));
        cv::bitwise_and(candEye_, eyeMask, candEye_);
        cv::bitwise_and(cand, region, cand);
        cv::bitwise_or(cand, candEye_, cand);
        cv::inpaint(patch, cand, inpainted_, 3.0, cv::INPAINT_TELEA);
        cand.convertTo(soft, CV_32F, 1.0 / 255.0);
        cv::GaussianBlur(soft, soft, cv::Size(3, 3), 0.8, 0.8, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);

        const float strength = std::clamp(s.strength, 0.0f, 1.0f);
        cv::Mat dst = frame(area);
        int removed = 0;
        for (int y = 0; y < area.height; ++y) {
            const float* a = soft.ptr<float>(y);
            const uchar* r = region.ptr<uchar>(y);
            const uchar* src = patch.ptr<uchar>(y);
            const uchar* inp = inpainted_.ptr<uchar>(y);
            uchar* o = dst.ptr<uchar>(y);
            uchar* dbg = debugMask != nullptr ? debugMask->ptr<uchar>(area.y + y) + area.x : nullptr;
            for (int x = 0; x < area.width; ++x) {
                if (!r[x] || a[x] <= 0.001f) continue;
                const float w = a[x] * strength;
                for (int c = 0; c < 3; ++c)
                    o[3 * x + c] = cv::saturate_cast<uchar>(src[3 * x + c] + (inp[3 * x + c] - src[3 * x + c]) * w);
                ++removed;
                if (dbg != nullptr) dbg[x] = 255;
            }
        }
        return removed;
    }

    static float smoothstep(float e0, float e1, float x) {
        const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    // Approximate lens of one eye (same geometry as the glint pass).
    struct Lens {
        cv::Point2f center{};
        float eyeWidth = 0.0f, rollDeg = 0.0f;
        [[nodiscard]] cv::RotatedRect ellipse(float scale) const {
            return {center, cv::Size2f(eyeWidth * 2.1f * scale, eyeWidth * 1.6f * scale), rollDeg};
        }
    };
    static Lens lensOf(const std::vector<cv::Point3f>& lm, int outerIdx, int innerIdx) {
        const cv::Point2f outer(lm[outerIdx].x, lm[outerIdx].y), inner(lm[innerIdx].x, lm[innerIdx].y);
        const cv::Point2f axis = inner - outer;
        Lens l;
        l.center = (outer + inner) * 0.5f;
        l.eyeWidth = std::sqrt(axis.dot(axis));
        l.rollDeg = std::atan2(axis.y, axis.x) * 180.0f / static_cast<float>(CV_PI);
        return l;
    }
    // Evidence of a glasses frame under one eye: in most columns below the eye
    // there is a thin dark line (the lower rim) that is continuous from column
    // to column. Under-eye shadows are wide and soft; nostrils are local.
    // Returns 0..1.
    static float frameScoreImpl(const cv::Mat& frame, const Lens& lens) {
        const float W = lens.eyeWidth;
        if (W < 12.0f) return 0.0f;
        const int x0 = std::max(0, static_cast<int>(lens.center.x - 0.55f * W));
        const int x1 = std::min(frame.cols - 1, static_cast<int>(lens.center.x + 0.55f * W));
        const int y0 = std::max(0, static_cast<int>(lens.center.y + 0.30f * W));
        const int y1 = std::min(frame.rows - 1, static_cast<int>(lens.center.y + 1.05f * W));
        if (x1 - x0 < 8 || y1 - y0 < 8) return 0.0f;
        const int n = y1 - y0 + 1;
        std::vector<int> col(static_cast<std::size_t>(n)), sorted(static_cast<std::size_t>(n));
        std::vector<int> lineY;
        lineY.reserve(static_cast<std::size_t>(x1 - x0 + 1));
        int columns = 0, hits = 0;
        const float maxWidth = std::max(3.0f, 0.22f * W);
        for (int x = x0; x <= x1; ++x) {
            ++columns;
            for (int i = 0; i < n; ++i) {
                const cv::Vec3b p = frame.at<cv::Vec3b>(y0 + i, x);
                col[static_cast<std::size_t>(i)] = (p[0] * 29 + p[1] * 150 + p[2] * 77) >> 8;
            }
            sorted = col;
            std::nth_element(sorted.begin(), sorted.begin() + n / 2, sorted.end());
            const int med = sorted[static_cast<std::size_t>(n / 2)];
            const auto mnIt = std::min_element(col.begin(), col.end());
            const int mn = *mnIt;
            if (med - mn < 30) {
                lineY.push_back(-1);
                continue;
            }
            const int half = mn + (med - mn) / 2;
            const int at = static_cast<int>(mnIt - col.begin());
            int a = at, b = at;
            while (a > 0 && col[static_cast<std::size_t>(a - 1)] < half) --a;
            while (b < n - 1 && col[static_cast<std::size_t>(b + 1)] < half) ++b;
            if (static_cast<float>(b - a + 1) > maxWidth) {
                lineY.push_back(-1);
                continue;
            }
            ++hits;
            lineY.push_back(at);
        }
        if (columns == 0) return 0.0f;
        int pairs = 0, continuous = 0;
        const float step = 2.0f + 0.03f * W;
        for (std::size_t i = 1; i < lineY.size(); ++i) {
            if (lineY[i] < 0 || lineY[i - 1] < 0) continue;
            ++pairs;
            if (std::abs(lineY[i] - lineY[i - 1]) <= step) ++continuous;
        }
        const float coverage = static_cast<float>(hits) / static_cast<float>(columns);
        const float continuity = pairs > 0 ? static_cast<float>(continuous) / static_cast<float>(pairs) : 0.0f;
        return coverage * continuity;
    }

    static cv::RotatedRect shifted(cv::RotatedRect r, const cv::Rect& area) {
        r.center -= cv::Point2f(static_cast<float>(area.x), static_cast<float>(area.y));
        return r;
    }

    // Normalized convolution: out = blur(v * w) / blur(w); den receives blur(w).
    static void normConv(const cv::Mat& v, const cv::Mat& w, double sigma, cv::Mat& out, cv::Mat& den, cv::Mat& tmp) {
        cv::GaussianBlur(w, den, cv::Size(), sigma, sigma, cv::BORDER_REPLICATE);
        cv::multiply(v, w, tmp);
        cv::GaussianBlur(tmp, tmp, cv::Size(), sigma, sigma, cv::BORDER_REPLICATE);
        cv::divide(tmp, cv::max(den, 1e-6), out);
    }

    // Diffuse coloured lens reflections (screen / window bouncing off the
    // anti-reflective coating) are not small bright spots, so the top-hat pass
    // misses them. They appear as a blue/cyan chroma shift plus extra
    // luminance on the skin seen THROUGH the lens. Light falling on the face
    // (e.g. the screen lighting one cheek) is present inside and outside the
    // lens alike, so the skin reference comes from a ring just outside the
    // frame (within the face, excluding the other lens). Model: observed =
    // skin + reflection; replace the chroma and subtract the excess luminance.
    int removeTint(cv::Mat& frame, const std::vector<cv::Point3f>& lm, const std::array<int, 16>& contour, const Lens& lens,
                   const Lens& other, const DeglareSettings& s, cv::Mat* debugMask) {
        const float W = lens.eyeWidth;
        if (W < 8.0f) return 0;
        const cv::Rect area = lens.ellipse(1.55f).boundingRect() & cv::Rect(0, 0, frame.cols, frame.rows);
        if (area.width < 16 || area.height < 16 || area.width > kMaxSide || area.height > kMaxSide) return 0;
        cv::Mat dst = frame(area);
        const cv::Size sz = dst.size();

        // Masks in area coordinates.
        lensM_.create(sz, CV_8UC1);
        ringM_.create(sz, CV_8UC1);
        eyeDil_.create(sz, CV_8UC1);
        lensM_.setTo(0);
        ringM_.setTo(0);
        eyeDil_.setTo(0);
        cv::ellipse(lensM_, shifted(lens.ellipse(1.0f), area), cv::Scalar(255), cv::FILLED);
        cv::ellipse(ringM_, shifted(lens.ellipse(1.5f), area), cv::Scalar(255), cv::FILLED);
        cv::ellipse(ringM_, shifted(lens.ellipse(1.12f), area), cv::Scalar(0), cv::FILLED);
        cv::ellipse(ringM_, shifted(other.ellipse(1.12f), area), cv::Scalar(0), cv::FILLED);
        faceM_.create(sz, CV_8UC1);
        faceM_.setTo(0);
        polygon_.clear();
        for (const auto& p : faceHull_)
            polygon_.emplace_back(static_cast<int>(std::lround(p.x)) - area.x, static_cast<int>(std::lround(p.y)) - area.y);
        if (polygon_.size() >= 3) cv::fillConvexPoly(faceM_, polygon_, cv::Scalar(255));
        cv::bitwise_and(ringM_, faceM_, ringM_);
        polygon_.clear();
        for (int idx : contour)
            polygon_.emplace_back(static_cast<int>(std::lround(lm[idx].x)) - area.x, static_cast<int>(std::lround(lm[idx].y)) - area.y);
        cv::fillPoly(eyeDil_, std::vector<std::vector<cv::Point>>{polygon_}, cv::Scalar(255));
        const int ke = oddClamp(W * 0.06f, 3, 9);
        cv::dilate(eyeDil_, eyeDil_, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(ke, ke)));

        dst.convertTo(labF_, CV_32FC3, 1.0 / 255.0);
        cv::cvtColor(labF_, labF_, cv::COLOR_BGR2Lab);  // L 0..100, a/b signed
        cv::split(labF_, labCh_);
        const cv::Mat &L = labCh_[0], &A = labCh_[1], &B = labCh_[2];

        // Skin samples: bright enough (not frame, brows, lashes, hair, shadow).
        ringW_.create(sz, CV_32FC1);
        lensW_.create(sz, CV_32FC1);
        int ringCount = 0;
        for (int y = 0; y < sz.height; ++y) {
            const uchar *rg = ringM_.ptr<uchar>(y), *ln = lensM_.ptr<uchar>(y), *e = eyeDil_.ptr<uchar>(y);
            const float* l = L.ptr<float>(y);
            float *rw = ringW_.ptr<float>(y), *lw = lensW_.ptr<float>(y);
            for (int x = 0; x < sz.width; ++x) {
                const bool skin = l[x] > 30.0f;
                rw[x] = (rg[x] && skin) ? 1.0f : 0.0f;
                lw[x] = (ln[x] && !e[x] && skin) ? 1.0f : 0.0f;
                ringCount += rg[x] && skin;
            }
        }
        if (ringCount < 40) return 0;

        // Reference skin colour: least-squares plane per Lab channel fitted to
        // the ring samples. Illumination gradients across a lens are close to
        // planar and extrapolate correctly; a reflection is a local deviation.
        {
            cv::Matx33d ata = cv::Matx33d::zeros();
            cv::Matx<double, 3, 3> atb = cv::Matx<double, 3, 3>::zeros();  // column c = channel
            const cv::Point2f c0(lens.center.x - static_cast<float>(area.x), lens.center.y - static_cast<float>(area.y));
            for (int y = 0; y < sz.height; ++y) {
                const float* rw = ringW_.ptr<float>(y);
                const float *l = L.ptr<float>(y), *a = A.ptr<float>(y), *b = B.ptr<float>(y);
                for (int x = 0; x < sz.width; ++x) {
                    if (rw[x] <= 0.0f) continue;
                    const double u = (x - c0.x) / W, v = (y - c0.y) / W;
                    const cv::Vec3d r(1.0, u, v);
                    const cv::Vec3d val(l[x], a[x], b[x]);
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) ata(i, j) += r[i] * r[j];
                        for (int c = 0; c < 3; ++c) atb(i, c) += r[i] * val[c];
                    }
                }
            }
            // Mild ridge on the slopes keeps one-sided rings from extrapolating wildly.
            ata(1, 1) += ringCount * 0.02;
            ata(2, 2) += ringCount * 0.02;
            cv::Matx<double, 3, 3> coef;
            cv::solve(ata, atb, coef, cv::DECOMP_SVD);
            for (int c = 0; c < 3; ++c) {
                ref_[c].create(sz, CV_32FC1);
                for (int y = 0; y < sz.height; ++y) {
                    float* o = ref_[c].ptr<float>(y);
                    const double v = (y - c0.y) / W;
                    for (int x = 0; x < sz.width; ++x)
                        o[x] = static_cast<float>(coef(0, c) + coef(1, c) * ((x - c0.x) / W) + coef(2, c) * v);
                }
            }
        }
        // Denoised lens colour (reflections are smooth).
        const double sn = std::max(1.0, W * 0.03);
        normConv(A, lensW_, sn, smoothA_, weight_, num_);
        normConv(B, lensW_, sn, smoothB_, weight_, num_);
        normConv(L, lensW_, std::max(0.8, W * 0.05), lowL_, weight_, num_);

        const float t0 = 2.5f + (0.5f - std::clamp(s.sensitivity, 0.0f, 1.0f)) * 3.0f;  // 1.0 .. 4.0
        mask_.create(sz, CV_32FC1);
        for (int y = 0; y < sz.height; ++y) {
            const float *a = smoothA_.ptr<float>(y), *b = smoothB_.ptr<float>(y), *l = lowL_.ptr<float>(y);
            const float *fa = ref_[1].ptr<float>(y), *fb = ref_[2].ptr<float>(y), *fl = ref_[0].ptr<float>(y);
            const float* lw = lensW_.ptr<float>(y);
            float* m = mask_.ptr<float>(y);
            for (int x = 0; x < sz.width; ++x) {
                if (lw[x] <= 0.0f) {
                    m[x] = 0.0f;
                    continue;
                }
                const float dev = 0.65f * (fa[x] - a[x]) + 0.35f * (fb[x] - b[x]);
                // Additive light never darkens: neutral but darker pixels are rejected.
                m[x] = smoothstep(t0, t0 + 5.0f, dev) * smoothstep(fl[x] - 8.0f, fl[x] - 2.0f, l[x]);
            }
        }
        const double sm = std::max(0.8, W * 0.05);
        cv::GaussianBlur(mask_, mask_, cv::Size(), sm, sm, cv::BORDER_REPLICATE);
        eyeDil_.convertTo(weight_, CV_32F, 1.0 / 255.0);
        const double se = std::max(0.6, W * 0.03);
        cv::GaussianBlur(weight_, weight_, cv::Size(), se, se, cv::BORDER_REPLICATE);

        const float strength = std::clamp(s.strength, 0.0f, 1.0f);
        int changed = 0;
        for (int y = 0; y < sz.height; ++y) {
            float *l = labCh_[0].ptr<float>(y), *a = labCh_[1].ptr<float>(y), *b = labCh_[2].ptr<float>(y);
            const float *fl = ref_[0].ptr<float>(y), *fa = ref_[1].ptr<float>(y), *fb = ref_[2].ptr<float>(y);
            const float *lo = lowL_.ptr<float>(y), *ex = weight_.ptr<float>(y);
            const uchar* ln = lensM_.ptr<uchar>(y);
            float* m = mask_.ptr<float>(y);
            uchar* dbg = debugMask != nullptr ? debugMask->ptr<uchar>(area.y + y) + area.x : nullptr;
            for (int x = 0; x < sz.width; ++x) {
                const float w = ln[x] ? std::min(1.0f, m[x] * 1.5f) * (1.0f - ex[x]) * strength : 0.0f;
                m[x] = w;
                if (w < 0.003f) continue;
                a[x] += w * (fa[x] - a[x]);
                b[x] += w * (fb[x] - b[x]);
                l[x] -= w * std::max(0.0f, lo[x] - fl[x]);
                if (w > 0.25f) {
                    ++changed;
                    if (dbg != nullptr) dbg[x] = 255;
                }
            }
        }
        if (changed == 0) return 0;
        cv::merge(labCh_, 3, labF_);
        cv::cvtColor(labF_, labF_, cv::COLOR_Lab2BGR);
        labF_.convertTo(tintOut_, CV_8UC3, 255.0);
        // Write back only where the mask is active (elsewhere keep exact bytes).
        for (int y = 0; y < sz.height; ++y) {
            const float* m = mask_.ptr<float>(y);
            const uchar* src = tintOut_.ptr<uchar>(y);
            uchar* o = dst.ptr<uchar>(y);
            for (int x = 0; x < sz.width; ++x)
                if (m[x] >= 0.003f) std::memcpy(o + 3 * x, src + 3 * x, 3);
        }
        return changed;
    }

    cv::Mat patch_, value_, tophat_, region_, eyeMask_, candidates_, soft_, inpainted_;
    cv::Mat labF_, labCh_[3], ref_[3], eyeDil_, mask_, weight_, den_, num_, lowL_, tintOut_, smoothA_, smoothB_, candEye_, lensM_, ringM_, faceM_, ringW_, lensW_;
    std::vector<cv::Point2f> faceHull_;
    float glassesScore_ = 0.0f;
    bool glassesInit_ = false, glasses_ = false;
    std::vector<cv::Point> polygon_;
};

}  // namespace ec
