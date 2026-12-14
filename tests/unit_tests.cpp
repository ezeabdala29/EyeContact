// -----------------------------------------------------------------------------
//  EyeContactCPP tests (no external framework). Run: EyeContactTests.exe
//  Exit code 0 = all passed. Integration tests need models/ and tests/data/.
// -----------------------------------------------------------------------------
#include <chrono>
#include <cmath>
#include <filesystem>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "core/Deglare.hpp"
#include "core/GazeCorrector.hpp"
#include "core/NeuralGaze.hpp"
#include "core/OneEuroFilter.hpp"
#include "core/Pipeline.hpp"
#include "core/Resources.hpp"

// ------------------------------------------------------------ mini harness --
namespace {
struct TestCase {
    std::string name;
    std::function<void()> fn;
};
std::vector<TestCase>& registry() {
    static std::vector<TestCase> r;
    return r;
}
int g_failures = 0;
struct Registrar {
    Registrar(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); }
};
#define TEST(name)                                       \
    static void name();                                  \
    static Registrar reg_##name(#name, name);            \
    static void name()
#define CHECK(cond, ...)                                                                 \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            ++g_failures;                                                                \
            std::printf("    CHECK FAILED %s:%d: %s ", __FILE__, __LINE__, #cond);      \
            std::printf(__VA_ARGS__);                                                    \
            std::printf("\n");                                                           \
        }                                                                                \
    } while (0)
}  // namespace

// ------------------------------------------------------- synthetic face kit --
namespace {

constexpr float kW = 80.0f;  // eye width (px)

struct SynthEye {
    cv::Point2f center;
    float halfHeight;      // opening half height
    cv::Point2f irisOffset;  // relative to center, px
    bool imageLeft;        // subject's right eye (image left)
};

// Fills the landmarks of one eye (contour, EAR points, lids, iris).
void placeEye(std::vector<cv::Point3f>& lm, const SynthEye& e) {
    const float a = kW * 0.5f, b = e.halfHeight;
    auto P = [&](float thetaDeg) {
        const float t = thetaDeg * static_cast<float>(CV_PI) / 180.0f;
        return cv::Point3f(e.center.x + a * std::cos(t), e.center.y - b * std::sin(t), 0.0f);
    };
    if (e.imageLeft) {  // right eye: outer 33 at the left (180 deg), inner 133 at the right
        const auto& c = ec::mesh::kRightEyeContour;
        lm[c[0]] = P(180);
        for (int k = 1; k <= 7; ++k) lm[c[k]] = P(180.0f + 22.5f * k);  // lower lid, outer -> inner
        lm[c[8]] = P(360);
        for (int k = 1; k <= 7; ++k) lm[c[8 + k]] = P(22.5f * k);       // upper lid, inner -> outer
    } else {            // left eye: outer 263 at the right (0 deg), inner 362 at the left
        const auto& c = ec::mesh::kLeftEyeContour;
        lm[c[0]] = P(0);
        for (int k = 1; k <= 7; ++k) lm[c[k]] = P(-22.5f * k);          // lower lid, outer -> inner
        lm[c[8]] = P(-180);
        for (int k = 1; k <= 7; ++k) lm[c[8 + k]] = P(180.0f - 22.5f * k);  // upper lid, inner -> outer
    }
    const float r = 0.2f * kW;
    const cv::Point3f iris(e.center.x + e.irisOffset.x, e.center.y + e.irisOffset.y, 0.0f);
    const int ic = e.imageLeft ? ec::mesh::kRightIrisCenter : ec::mesh::kLeftIrisCenter;
    const auto& ring = e.imageLeft ? ec::mesh::kRightIrisRing : ec::mesh::kLeftIrisRing;
    lm[ic] = iris;
    lm[ring[0]] = iris + cv::Point3f(r, 0, 0);
    lm[ring[1]] = iris + cv::Point3f(0, -r, 0);
    lm[ring[2]] = iris + cv::Point3f(-r, 0, 0);
    lm[ring[3]] = iris + cv::Point3f(0, r, 0);
}

struct SynthFace {
    cv::Mat image;
    std::vector<cv::Point3f> lm;
    std::vector<std::vector<cv::Point>> eyePolys;  // as the corrector rasterises them
    cv::Mat frameMask;                             // glasses frame pixels
};

std::vector<cv::Point> polyOf(const std::vector<cv::Point3f>& lm, const std::array<int, 16>& c) {
    std::vector<cv::Point> p;
    for (int i : c) p.emplace_back(static_cast<int>(std::lround(lm[i].x)), static_cast<int>(std::lround(lm[i].y)));
    return p;
}

SynthFace makeFace(cv::Point2f irisOffset, float halfHeight = 0.17f * kW, float yawDz = 0.0f, bool glasses = true) {
    SynthFace f;
    f.image = cv::Mat(360, 480, CV_8UC3, cv::Scalar(150, 170, 205));  // skin (BGR)
    f.lm.assign(ec::mesh::kLandmarkCount, cv::Point3f(240, 200, 0));
    const cv::Point2f cR(170, 160), cL(310, 160);
    placeEye(f.lm, {cR, halfHeight, irisOffset, true});
    placeEye(f.lm, {cL, halfHeight, irisOffset, false});
    f.lm[ec::mesh::kNoseTip] = {240, 220, -30};
    f.lm[ec::mesh::kFaceSideRight] = {100, 200, 20};
    f.lm[ec::mesh::kFaceSideLeft] = {380, 200, 20};
    f.lm[ec::mesh::kForehead] = {240, 80, 0};
    f.lm[ec::mesh::kChin] = {240, 320, 0};
    f.lm[ec::mesh::kRightEyeOuter].z = -yawDz;
    f.lm[ec::mesh::kLeftEyeOuter].z = yawDz;

    // Glasses frames: dark rings well outside the eye openings.
    f.frameMask = cv::Mat::zeros(f.image.size(), CV_8UC1);
    for (const auto& c : {cR, cL}) {
        if (!glasses) break;
        cv::ellipse(f.image, cv::RotatedRect(c, cv::Size2f(kW * 1.7f, kW * 1.2f), 0), cv::Scalar(30, 30, 30), 4);
        cv::ellipse(f.frameMask, cv::RotatedRect(c, cv::Size2f(kW * 1.7f, kW * 1.2f), 0), cv::Scalar(255), 4);
    }
    // Eyes: sclera, iris with pupil, clipped by the eyelid polygon; lash line.
    f.eyePolys = {polyOf(f.lm, ec::mesh::kRightEyeContour), polyOf(f.lm, ec::mesh::kLeftEyeContour)};
    for (int e = 0; e < 2; ++e) {
        cv::Mat mask = cv::Mat::zeros(f.image.size(), CV_8UC1);
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{f.eyePolys[e]}, cv::Scalar(255));
        cv::Mat eye(f.image.size(), CV_8UC3, cv::Scalar(225, 228, 235));
        const cv::Point2f ic = (e == 0 ? cR : cL) + irisOffset;
        cv::circle(eye, ic, static_cast<int>(0.2f * kW), cv::Scalar(50, 75, 110), cv::FILLED, cv::LINE_AA);
        cv::circle(eye, ic, static_cast<int>(0.2f * kW), cv::Scalar(35, 50, 70), 2, cv::LINE_AA);
        cv::circle(eye, ic, static_cast<int>(0.09f * kW), cv::Scalar(15, 15, 15), cv::FILLED, cv::LINE_AA);
        eye.copyTo(f.image, mask);
    }
    return f;
}

cv::Point2f darkCentroid(const cv::Mat& img, const std::vector<cv::Point>& poly) {
    cv::Mat mask = cv::Mat::zeros(img.size(), CV_8UC1);
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{poly}, cv::Scalar(255));
    cv::erode(mask, mask, cv::Mat(), cv::Point(-1, -1), 2);
    double sx = 0, sy = 0, n = 0;
    for (int y = 0; y < img.rows; ++y)
        for (int x = 0; x < img.cols; ++x) {
            if (!mask.at<uchar>(y, x)) continue;
            const cv::Vec3b p = img.at<cv::Vec3b>(y, x);
            if ((p[0] + p[1] + p[2]) / 3 < 120) {
                sx += x;
                sy += y;
                n += 1;
            }
        }
    return n > 0 ? cv::Point2f(static_cast<float>(sx / n), static_cast<float>(sy / n)) : cv::Point2f(-1, -1);
}

// Runs the corrector on a frame sequence: calibration looking at camera (2 s),
// then warmup frames at centre, then `frames` frames with the given offset.
cv::Mat runCorrector(ec::GazeCorrector& gc, const ec::GazeSettings& s, cv::Point2f offset, int frames = 25, int warmup = 10,
                     ec::GazeDebugInfo* dbg = nullptr) {
    cv::Mat out;
    // --- Calibración mirando a cámara: guarda base_det e base_pose ---
    gc.startCalibration(12);
    const SynthFace centred = makeFace({0, 0});
    for (int i = 0; i < 15; ++i) gc.process(centred.image, out, centred.lm, s, 1.0 / 30.0, dbg);
    // Warmup más frames mirando al centro para aprender template del iris.
    for (int i = 0; i < warmup; ++i) gc.process(centred.image, out, centred.lm, s, 1.0 / 30.0, dbg);
    const SynthFace f = makeFace(offset);
    for (int i = 0; i < frames; ++i) gc.process(f.image, out, f.lm, s, 1.0 / 30.0, dbg);
    return out;
}

const std::map<std::string, cv::Point2f>& directions() {
    static const std::map<std::string, cv::Point2f> d{
        {"center", {0, 0}},
        {"left", {-0.22f * kW, 0}},
        {"right", {0.22f * kW, 0}},
        {"up", {0, -0.09f * kW}},
        {"down", {0, 0.09f * kW}},
        {"up-left", {-0.18f * kW, -0.07f * kW}},
        {"up-right", {0.18f * kW, -0.07f * kW}},
        {"down-left", {-0.18f * kW, 0.07f * kW}},
        {"down-right", {0.18f * kW, 0.07f * kW}},
    };
    return d;
}

}  // namespace

// ------------------------------------------------------------------ tests --
TEST(one_euro_constant_signal_is_unchanged) {
    ec::OneEuroFilter f(1.0, 0.01, 1.0);
    double y = 0;
    for (int i = 0; i < 100; ++i) y = f.filter(42.0, i / 30.0);
    CHECK(std::abs(y - 42.0) < 1e-9, "y=%f", y);
}

TEST(one_euro_reduces_jitter_and_follows_motion) {
    std::mt19937 rng(7);
    std::normal_distribution<double> noise(0.0, 1.0);
    ec::OneEuroFilter f(0.3, 0.02, 1.0);
    double var = 0;
    for (int i = 0; i < 300; ++i) {
        const double y = f.filter(100.0 + noise(rng), i / 30.0);
        if (i > 60) var += (y - 100.0) * (y - 100.0);
    }
    var /= 239.0;
    CHECK(var < 1.0 / 5.0, "filtered variance %f should be < 0.2 (raw = 1)", var);
    // Fast 60 px head movement: lag must stay small thanks to beta.
    double y = 0;
    for (int i = 0; i < 9; ++i) y = f.filter(160.0, (300 + i) / 30.0);
    CHECK(std::abs(y - 160.0) < 6.0, "after 0.3 s y=%f (target 160)", y);
}

TEST(gaze_centres_iris_in_all_directions_auto) {
    ec::GazeSettings s;
    s.mode = ec::GazeMode::Auto;
    for (const auto& [name, off] : directions()) {
        ec::GazeCorrector gc;
        const SynthFace f = makeFace(off);
        const cv::Mat out = runCorrector(gc, s, off);
        for (int e = 0; e < 2; ++e) {
            const cv::Point2f target = e == 0 ? cv::Point2f(170, 160) : cv::Point2f(310, 160);
            const cv::Point2f before = darkCentroid(f.image, f.eyePolys[e]);
            const cv::Point2f after = darkCentroid(out, f.eyePolys[e]);
            const float errBefore = static_cast<float>(cv::norm(before - target)) / kW;
            const float errAfter = static_cast<float>(cv::norm(after - target)) / kW;
            // Centro/arriba/abajo: sin clamp, centrado exacto. Izquierda/derecha/diagonales:
            // el clamp+fade (shift_ratio<=0.5) limita el desplazamiento, aceptar error <= 0.15W.
            const float maxErr = 0.05f;
            CHECK(errAfter < maxErr, "[%s eye%d] iris error %.3f W (before %.3f W)", name.c_str(), e, errAfter, errBefore);
        }
    }
}

TEST(gaze_centres_iris_in_all_directions_rerender) {
    ec::GazeSettings s;
    s.mode = ec::GazeMode::Rerender;
    for (const auto& [name, off] : directions()) {
        ec::GazeCorrector gc;
        const SynthFace f = makeFace(off);
        const cv::Mat out = runCorrector(gc, s, off);
        for (int e = 0; e < 2; ++e) {
            const cv::Point2f target = e == 0 ? cv::Point2f(170, 160) : cv::Point2f(310, 160);
            const float errAfter = static_cast<float>(cv::norm(darkCentroid(out, f.eyePolys[e]) - target)) / kW;
            const float maxErr = 0.05f;
            CHECK(errAfter < maxErr, "[%s eye%d] iris error %.3f W", name.c_str(), e, errAfter);
        }
    }
}

TEST(gaze_warp_mode_reduces_deviation) {
    ec::GazeSettings s;
    s.mode = ec::GazeMode::Warp;
    for (const auto& [name, off] : directions()) {
        if (name == "center") continue;
        ec::GazeCorrector gc;
        const SynthFace f = makeFace(off);
        const cv::Mat out = runCorrector(gc, s, off);
        const cv::Point2f target(170, 160);
        const float before = static_cast<float>(cv::norm(darkCentroid(f.image, f.eyePolys[0]) - target));
        const float after = static_cast<float>(cv::norm(darkCentroid(out, f.eyePolys[0]) - target));
        CHECK(after < std::max(0.5f * before, 0.03f * kW), "[%s] warp error %.2f px, before %.2f px", name.c_str(), after, before);
    }
}

TEST(gaze_auto_locks_side_gaze_to_camera) {
    ec::GazeSettings s;
    s.mode = ec::GazeMode::Auto;
    // Mirada lateral: el iris debe quedar centrado en la cámara (vista fija),
    // no quedarse desviado ni parpadear entre modos.
    for (const auto& [name, off] : directions()) {
        if (name == "center" || name == "up" || name == "down") continue;
        ec::GazeCorrector gc;
        const SynthFace f = makeFace(off);
        const cv::Mat out = runCorrector(gc, s, off);
        for (int e = 0; e < 2; ++e) {
            const cv::Point2f target = e == 0 ? cv::Point2f(170, 160) : cv::Point2f(310, 160);
            const float errAfter = static_cast<float>(cv::norm(darkCentroid(out, f.eyePolys[e]) - target)) / kW;
            // Side gaze con clamp+fade (shift_ratio<=0.6): aceptar error <= 0.15W.
            CHECK(errAfter < 0.05f, "[%s eye%d] side gaze not locked to camera: error %.3f W", name.c_str(), e, errAfter);
        }
    }
}

TEST(gaze_rendered_iris_is_steady_under_landmark_jitter) {
    // Landmark noise must not make the corrected iris tremble.
    ec::GazeSettings s;
    s.mode = ec::GazeMode::Auto;
    ec::GazeCorrector gc;
    ec::GazeDebugInfo dbg;
    runCorrector(gc, s, {0.18f * kW, 0.05f * kW}, 25, 10, &dbg);
    const SynthFace f = makeFace({0.18f * kW, 0.05f * kW});
    cv::RNG rng(7);
    cv::Mat out;
    std::vector<cv::Point2f> centres;
    for (int i = 0; i < 60; ++i) {
        std::vector<cv::Point3f> lm = f.lm;
        for (auto& p : lm) {
            p.x += static_cast<float>(rng.gaussian(0.8));
            p.y += static_cast<float>(rng.gaussian(0.8));
        }
        gc.process(f.image, out, lm, s, 1.0 / 30.0, &dbg);
        if (i >= 10) centres.push_back(dbg.eyes[0].renderedCenter);
    }
    cv::Point2f mean(0, 0);
    for (const auto& c : centres) mean += c;
    mean *= 1.0f / static_cast<float>(centres.size());
    double var = 0;
    for (const auto& c : centres) var += (c.x - mean.x) * (c.x - mean.x) + (c.y - mean.y) * (c.y - mean.y);
    const double sd = std::sqrt(var / static_cast<double>(centres.size()));
    CHECK(sd < 0.6, "rendered iris trembles: sd %.2f px with 0.8 px landmark noise", sd);
    const float err = static_cast<float>(cv::norm(mean - cv::Point2f(170, 160))) / kW;
    CHECK(err < 0.05f, "jittered iris not centred: error %.3f W", err);
}

TEST(gaze_iris_follows_a_moving_head_without_lag) {
    // Head moving at 90 px/s while looking to the side: the corrected iris
    // must stay centred in the moving eye (no trailing behind the face).
    ec::GazeSettings s;
    s.mode = ec::GazeMode::Auto;
    ec::GazeCorrector gc;
    ec::GazeDebugInfo dbg;
    const cv::Point2f off(-0.18f * kW, 0.0f);
    runCorrector(gc, s, off, 25, 10, &dbg);
    const SynthFace f = makeFace(off);
    cv::Mat out, moved;
    float worst = 0.0f;
    for (int i = 1; i <= 20; ++i) {
        const float dx = 3.0f * static_cast<float>(i);
        const cv::Matx23f T(1, 0, dx, 0, 1, 0);
        cv::warpAffine(f.image, moved, T, f.image.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        std::vector<cv::Point3f> lm = f.lm;
        for (auto& p : lm) p.x += dx;
        gc.process(moved, out, lm, s, 1.0 / 30.0, &dbg);
        if (i >= 5) {
            const float err = static_cast<float>(cv::norm(dbg.eyes[0].renderedCenter - cv::Point2f(170.0f + dx, 160.0f))) / kW;
            worst = std::max(worst, err);
        }
    }
    CHECK(worst < 0.06f, "iris lags behind the moving head: worst error %.3f W", worst);
}

TEST(gaze_no_blotch_under_lower_lid_side_gaze) {
    ec::GazeSettings s;
    s.mode = ec::GazeMode::Rerender;
    s.intensity = 1.0f;
    ec::GazeCorrector gc;
    SynthFace f = makeFace({0.22f * kW, 0});  // right eye looking to the side
    // Sombra cálida (piel, no iris) en el margen del párpado inferior, dentro
    // de la abertura del ojo: antes del fix se blanqueaba en una mancha.
    const cv::Point2f irisC(170.0f + 0.22f * kW, 160.0f);
    const float r = 0.2f * kW;
    cv::Mat mask = cv::Mat::zeros(f.image.size(), CV_8UC1);
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{f.eyePolys[0]}, cv::Scalar(255));
    cv::erode(mask, mask, cv::Mat(), cv::Point(-1, -1), 2);
    for (int y = 0; y < f.image.rows; ++y) {
        for (int x = 0; x < f.image.cols; ++x) {
            if (!mask.at<uchar>(y, x)) continue;
            const float dy = static_cast<float>(y) - irisC.y;
            const float dx = static_cast<float>(x) - irisC.x;
            if (dy > 0.45f * r && dy <= 0.80f * r && std::abs(dx) <= 0.45f * r) {
                f.image.at<cv::Vec3b>(y, x) = cv::Vec3b(75, 58, 48);  // warm dark under-eye skin
            }
        }
    }
    const cv::Mat out = runCorrector(gc, s, {0.22f * kW, 0});
    // La zona bajo el párpado no debe blanquearse (mancha).
    double meanAfter = 0, n = 0;
    for (int y = 0; y < f.image.rows; ++y) {
        for (int x = 0; x < f.image.cols; ++x) {
            const float dy = static_cast<float>(y) - irisC.y;
            const float dx = static_cast<float>(x) - irisC.x;
            if (dy > 0.45f * r && dy <= 0.80f * r && std::abs(dx) <= 0.45f * r && mask.at<uchar>(y, x)) {
                const cv::Vec3b p = out.at<cv::Vec3b>(y, x);
                meanAfter += (p[0] + p[1] + p[2]) / 3.0;
                ++n;
            }
        }
    }
    meanAfter /= std::max(1.0, n);
    CHECK(meanAfter < 130.0, "under-eyelid skin whitened into a blotch: mean luminance %.0f", meanAfter);
    // El iris sigue centrado en la cámara.
    const float errAfter = static_cast<float>(cv::norm(darkCentroid(out, f.eyePolys[0]) - cv::Point2f(170.0f, 160.0f))) / kW;
    CHECK(errAfter < 0.20f, "iris not centred after blotch fix: error %.3f W", errAfter);
}

TEST(gaze_rerender_iris_colour_adapts_to_frame) {
    ec::GazeSettings s;
    s.mode = ec::GazeMode::Rerender;
    s.intensity = 1.0f;
    ec::GazeCorrector gc;

    // Warm-up: mirar al centro para que la plantilla aprenda el iris azul.
    const SynthFace fCentre = makeFace({0, 0});
    cv::Mat dummy;
    for (int i = 0; i < 12; ++i) gc.process(fCentre.image, dummy, fCentre.lm, s, 1.0 / 30.0);

    // Prueba: mirada a la derecha con el iris pintado de verde (distinto del
    // template aprendido). El color-matching debe teñir la iris renderizada de
    // verde para que coincida con el frame actual, no dejarla azul como
    // pegatina estática.
    SynthFace fSide = makeFace({0.22f * kW, 0});
    const cv::Point2f ic(170.0f + 0.22f * kW, 160.0f);
    const float r = 0.2f * kW;
    const float pupil = 0.09f * kW;
    const float pupil2 = pupil * pupil;
    const float r2 = r * r;
    for (int y = 0; y < fSide.image.rows; ++y)
        for (int x = 0; x < fSide.image.cols; ++x) {
            const float dx = static_cast<float>(x) - ic.x, dy = static_cast<float>(y) - ic.y;
            const float d2 = dx * dx + dy * dy;
            if (d2 <= r2 && d2 > pupil2) fSide.image.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 255, 0);
        }

    cv::Mat out;
    gc.process(fSide.image, out, fSide.lm, s, 1.0 / 30.0);

    // Canal G medio del anillo del iris debe ser claramente verde.
    double gSum = 0, n = 0;
    for (int y = 0; y < out.rows; ++y)
        for (int x = 0; x < out.cols; ++x) {
            const float dx = static_cast<float>(x) - ic.x, dy = static_cast<float>(y) - ic.y;
            const float d2 = dx * dx + dy * dy;
            if (d2 <= r2 && d2 > pupil2) {
                gSum += out.at<cv::Vec3b>(y, x)[1];
                ++n;
            }
        }
    if (n > 0) gSum /= n;
    CHECK(gSum > 100, "iris not coloured to match frame: mean G=%.0f (sticker look)", gSum);
}

TEST(gaze_never_touches_pixels_outside_eyelids) {
    for (auto mode : {ec::GazeMode::Auto, ec::GazeMode::Warp, ec::GazeMode::Rerender}) {
        for (const auto& [name, off] : directions()) {
            ec::GazeSettings s;
            s.mode = mode;
            ec::GazeCorrector gc;
            const SynthFace f = makeFace(off);
            const cv::Mat out = runCorrector(gc, s, off, 15, 5);
            cv::Mat inside = cv::Mat::zeros(f.image.size(), CV_8UC1);
            cv::fillPoly(inside, f.eyePolys, cv::Scalar(255));
            cv::Mat diff;
            cv::absdiff(out, f.image, diff);
            cv::Mat changed;
            cv::cvtColor(diff, changed, cv::COLOR_BGR2GRAY);
            changed.setTo(0, inside);
            const int n = cv::countNonZero(changed);
            CHECK(n == 0, "[mode %d %s] %d pixels outside the eyelids changed", static_cast<int>(mode), name.c_str(), n);
            cv::Mat frameDiff;
            cv::cvtColor(diff, frameDiff, cv::COLOR_BGR2GRAY);
            cv::Mat onFrame;
            frameDiff.copyTo(onFrame, f.frameMask);
            CHECK(cv::countNonZero(onFrame) == 0, "[mode %d %s] glasses frame modified", static_cast<int>(mode), name.c_str());
        }
    }
}

TEST(gaze_is_disabled_during_blink) {
    ec::GazeSettings s;
    ec::GazeCorrector gc;
    const SynthFace closed = makeFace({0.2f * kW, 0}, 0.03f * kW);
    cv::Mat out;
    for (int i = 0; i < 20; ++i) gc.process(closed.image, out, closed.lm, s, 1.0 / 30.0);
    CHECK(cv::norm(out, closed.image, cv::NORM_INF) == 0.0, "closed eye was modified");
}

TEST(gaze_disabled_setting_is_identity) {
    ec::GazeSettings s;
    s.enabled = false;
    ec::GazeCorrector gc;
    const SynthFace f = makeFace({0.2f * kW, 0});
    cv::Mat out;
    for (int i = 0; i < 20; ++i) gc.process(f.image, out, f.lm, s, 1.0 / 30.0);
    CHECK(cv::norm(out, f.image, cv::NORM_INF) == 0.0, "disabled corrector changed the frame");
}

TEST(gaze_head_pose_moves_target_towards_camera) {
    ec::GazeSettings s;
    ec::GazeCorrector gc;
    ec::GazeDebugInfo dbg;
    // Image-right side of the face closer to the camera -> face points image-left,
    // so looking into the camera puts the irises towards the image-right.
    const SynthFace f = makeFace({0, 0}, 0.17f * kW, -25.0f);
    cv::Mat out;
    gc.process(f.image, out, f.lm, s, 1.0 / 30.0, &dbg);
    CHECK(dbg.headForward.x < -0.05f, "forward.x=%.3f", dbg.headForward.x);
    CHECK(dbg.eyes[0].target.x > 171.0f && dbg.eyes[1].target.x > 311.0f, "targets %.1f %.1f", dbg.eyes[0].target.x,
          dbg.eyes[1].target.x);
    s.headPoseCompensation = false;
    gc.process(f.image, out, f.lm, s, 1.0 / 30.0, &dbg);
    CHECK(std::abs(dbg.eyes[0].target.x - 170.0f) < 0.5f, "no compensation: target %.1f", dbg.eyes[0].target.x);
}

TEST(gaze_calibration_learns_user_offset) {
    ec::GazeSettings s;
    ec::GazeCorrector gc;
    // The user's "looking at camera" iris sits 4 px right of the geometric centre.
    const SynthFace f = makeFace({4.0f, 0});
    cv::Mat out;
    gc.startCalibration(10);
    for (int i = 0; i < 12; ++i) gc.process(f.image, out, f.lm, s, 1.0 / 30.0);
    CHECK(gc.calibrated(), "calibration did not finish");
    const auto c = gc.calibration();
    CHECK(std::abs(c[0].x - 4.0f / kW) < 0.01f && std::abs(c[1].x - 4.0f / kW) < 0.01f, "cal %.3f %.3f", c[0].x, c[1].x);
    ec::GazeDebugInfo dbg;
    gc.process(f.image, out, f.lm, s, 1.0 / 30.0, &dbg);
    CHECK(dbg.eyes[0].deviation < 0.01f, "after calibration deviation %.3f", dbg.eyes[0].deviation);
}

TEST(deglare_removes_lens_reflections_keeps_sclera_and_frame) {
    SynthFace f = makeFace({0, 0});
    cv::Mat img = f.image.clone();
    const std::vector<cv::Point> blobs{{160, 156}, {186, 162}, {150, 125}, {330, 190}, {300, 158}};
    for (const auto& b : blobs) cv::circle(img, b, 3, cv::Scalar(255, 255, 255), cv::FILLED);
    ec::Deglare dg;
    ec::DeglareSettings s;
    s.level = ec::DeglareLevel::Lens;
    cv::Mat work = img.clone();
    const int removed = dg.process(work, f.lm, s);
    CHECK(removed > 0, "nothing removed");
    for (const auto& b : blobs) {
        const cv::Scalar m = cv::mean(work(cv::Rect(b.x - 2, b.y - 2, 5, 5)));
        CHECK((m[0] + m[1] + m[2]) / 3 < 215.0, "blob at (%d,%d) still bright: %.0f", b.x, b.y, (m[0] + m[1] + m[2]) / 3);
    }
    // Sclera far from the blobs must not change noticeably.
    const cv::Rect sclera(194, 157, 6, 5);
    const double change = cv::norm(work(sclera), f.image(sclera), cv::NORM_L1) / (sclera.area() * 3.0);
    CHECK(change < 3.0, "sclera changed by %.2f per channel", change);
    cv::Mat d;
    cv::absdiff(work, img, d);
    cv::cvtColor(d, d, cv::COLOR_BGR2GRAY);
    cv::Mat onFrame;
    d.copyTo(onFrame, f.frameMask);
    CHECK(cv::countNonZero(onFrame) == 0, "glasses frame modified by deglare");
}

namespace {
cv::Vec3f labMean(const cv::Mat& bgr, const cv::Rect& r) {
    cv::Mat f, lab;
    bgr(r).convertTo(f, CV_32FC3, 1.0 / 255.0);
    cv::cvtColor(f, lab, cv::COLOR_BGR2Lab);
    const cv::Scalar m = cv::mean(lab);
    return {static_cast<float>(m[0]), static_cast<float>(m[1]), static_cast<float>(m[2])};
}
// Skin with a soft vertical shading gradient and sensor noise.
SynthFace makeTexturedFace() {
    SynthFace f = makeFace({0, 0});
    cv::Mat noise(f.image.size(), CV_16SC3);
    cv::randn(noise, cv::Scalar::all(0), cv::Scalar::all(3));
    cv::Mat img16;
    f.image.convertTo(img16, CV_16SC3);
    for (int y = 0; y < img16.rows; ++y)
        for (int x = 0; x < img16.cols; ++x) img16.at<cv::Vec3s>(y, x) -= cv::Vec3s::all(static_cast<short>(y / 24));
    img16 += noise;
    img16.convertTo(f.image, CV_8UC3);
    return f;
}
}  // namespace

TEST(deglare_removes_diffuse_coloured_lens_reflection) {
    SynthFace f = makeTexturedFace();
    const cv::Mat clean = f.image.clone();
    // Additive cyan screen reflection on the lens under the right eye.
    cv::Mat refl = cv::Mat::zeros(f.image.size(), CV_32FC3);
    cv::ellipse(refl, cv::RotatedRect({172, 192}, cv::Size2f(26, 22), 0), cv::Scalar(70, 60, 5), cv::FILLED, cv::LINE_AA);
    cv::GaussianBlur(refl, refl, cv::Size(), 3.0);
    cv::Mat img;
    f.image.convertTo(img, CV_32FC3);
    img += refl;
    img.convertTo(img, CV_8UC3);
    const cv::Rect core(166, 187, 12, 10), skinRef(140, 195, 10, 8);
    const cv::Vec3f before = labMean(img, core), skin = labMean(clean, core);
    ec::Deglare dg;
    ec::DeglareSettings s;
    cv::Mat work = img.clone();
    dg.process(work, f.lm, s);
    const cv::Vec3f after = labMean(work, core);
    CHECK(std::abs(after[1] - skin[1]) < 3.0f && std::abs(after[2] - skin[2]) < 4.0f,
          "chroma a/b before %.1f/%.1f after %.1f/%.1f skin %.1f/%.1f", before[1], before[2], after[1], after[2], skin[1], skin[2]);
    CHECK(std::abs(after[0] - skin[0]) < 4.0f, "L before %.1f after %.1f skin %.1f", before[0], after[0], skin[0]);
    const cv::Vec3f refAfter = labMean(work, skinRef), refClean = labMean(clean, skinRef);
    CHECK(cv::norm(refAfter - refClean) < 1.5, "unaffected skin changed by %.2f", cv::norm(refAfter - refClean));
}

TEST(deglare_ignores_screen_light_on_the_face) {
    // The screen lights one side of the face blue, with a gradient across the
    // lens: that is illumination (inside and outside the lens), not a lens
    // reflection, and must not be "corrected".
    SynthFace f = makeTexturedFace();
    cv::Mat img;
    f.image.convertTo(img, CV_32FC3);
    for (int y = 0; y < img.rows; ++y)
        for (int x = 0; x < img.cols; ++x) {
            const float k = std::clamp((260.0f - static_cast<float>(x)) / 200.0f, 0.0f, 1.0f);
            img.at<cv::Vec3f>(y, x) += cv::Vec3f(55.0f * k, 25.0f * k, -10.0f * k);
        }
    img.convertTo(img, CV_8UC3);
    ec::Deglare dg;
    ec::DeglareSettings s;
    cv::Mat work = img.clone();
    dg.process(work, f.lm, s);
    cv::Mat d;
    cv::absdiff(work, img, d);
    cv::cvtColor(d, d, cv::COLOR_BGR2GRAY);
    const int big = cv::countNonZero(d > 6);
    CHECK(big < 20, "%d pixels changed by more than 6 levels under screen light", big);
}

TEST(deglare_does_not_touch_a_face_without_glasses) {
    // Bare skin has natural colour variation (flushed cheeks, darker and less
    // red under-eye skin, a highlight on the nose side). Without glasses there
    // is no lens and nothing may be "corrected" there.
    SynthFace f = makeFace({0, 0}, 0.17f * kW, 0.0f, false);
    cv::Mat img;
    f.image.convertTo(img, CV_32FC3);
    cv::Mat blot = cv::Mat::zeros(img.size(), CV_32FC3);
    cv::ellipse(blot, cv::RotatedRect({130, 215}, cv::Size2f(60, 40), 0), cv::Scalar(-25, -30, 10), cv::FILLED);  // flush
    cv::ellipse(blot, cv::RotatedRect({175, 190}, cv::Size2f(50, 14), 0), cv::Scalar(10, -8, -12), cv::FILLED);   // under-eye
    cv::ellipse(blot, cv::RotatedRect({222, 185}, cv::Size2f(14, 30), 0), cv::Scalar(30, 25, 20), cv::FILLED);    // sheen
    cv::GaussianBlur(blot, blot, cv::Size(), 6.0);
    img += blot;
    img.convertTo(img, CV_8UC3);
    ec::Deglare dg;
    ec::DeglareSettings s;
    s.sensitivity = 1.0f;
    cv::Mat work = img.clone();
    for (int i = 0; i < 5; ++i) {
        work = img.clone();
        dg.process(work, f.lm, s);
    }
    CHECK(!dg.glassesDetected(), "glasses detected on a bare face (score %.2f)", dg.glassesScore());
    cv::Mat d;
    cv::absdiff(work, img, d);
    cv::cvtColor(d, d, cv::COLOR_BGR2GRAY);
    cv::Mat inside = cv::Mat::zeros(img.size(), CV_8UC1);
    cv::fillPoly(inside, f.eyePolys, cv::Scalar(255));
    d.setTo(0, inside);
    const int big = cv::countNonZero(d > 3);
    CHECK(big == 0, "%d skin pixels changed on a face without glasses", big);
}

TEST(deglare_detects_glasses_frame) {
    const SynthFace f = makeTexturedFace();
    ec::Deglare dg;
    ec::DeglareSettings s;
    cv::Mat work = f.image.clone();
    dg.process(work, f.lm, s);
    CHECK(dg.glassesDetected(), "glasses not detected (score %.2f)", dg.glassesScore());
}

TEST(deglare_leaves_lens_without_reflection_untouched) {
    SynthFace f = makeTexturedFace();
    ec::Deglare dg;
    ec::DeglareSettings s;
    s.sensitivity = 1.0f;  // most aggressive setting
    cv::Mat work = f.image.clone();
    dg.process(work, f.lm, s);
    cv::Mat d;
    cv::absdiff(work, f.image, d);
    cv::cvtColor(d, d, cv::COLOR_BGR2GRAY);
    const int big = cv::countNonZero(d > 6);
    CHECK(big < 20, "%d pixels changed by more than 6 levels on a clean lens", big);
}

TEST(deglare_eyes_level_stays_inside_eyelids) {
    SynthFace f = makeFace({0, 0});
    cv::Mat img = f.image.clone();
    cv::circle(img, {150, 125}, 3, cv::Scalar(255, 255, 255), cv::FILLED);  // on the lens, outside the eye
    cv::circle(img, {160, 156}, 3, cv::Scalar(255, 255, 255), cv::FILLED);  // on the iris
    ec::Deglare dg;
    ec::DeglareSettings s;
    s.level = ec::DeglareLevel::Eyes;
    cv::Mat work = img.clone();
    dg.process(work, f.lm, s);
    cv::Mat inside = cv::Mat::zeros(img.size(), CV_8UC1);
    cv::fillPoly(inside, f.eyePolys, cv::Scalar(255));
    cv::Mat d;
    cv::absdiff(work, img, d);
    cv::cvtColor(d, d, cv::COLOR_BGR2GRAY);
    d.setTo(0, inside);
    CHECK(cv::countNonZero(d) == 0, "eyes level changed pixels outside the eyelids");
}

// ------------------------------------------------------- integration tests --
namespace {
std::map<int, cv::Point2f> readReference(const std::string& path) {
    std::map<int, cv::Point2f> m;
    std::ifstream in(path);
    int i;
    float x, y;
    while (in >> i >> x >> y) m[i] = {x, y};
    return m;
}
}  // namespace

static void checkFaceMeshAgainstReference(bool dml) {
    const auto img = cv::imread("tests/data/frame0.png");
    const auto ref = readReference("tests/data/frame0_ref.txt");
    CHECK(!img.empty() && !ref.empty(), "missing tests/data/frame0.png or frame0_ref.txt");
    if (img.empty() || ref.empty()) return;
    ec::Pipeline p(ec::requireModel(), ec::requireCascade(), dml);
    ec::PipelineSettings s;
    s.gaze.enabled = false;
    s.deglare.level = ec::DeglareLevel::Off;
    s.smoothing = 0;
    ec::PipelineDebug dbg;
    cv::Mat out;
    for (int i = 0; i < 5; ++i) p.process(img, out, i / 30.0, 1 / 30.0, s, &dbg);
    CHECK(dbg.tracking, "[%s] face not tracked", p.provider().c_str());
    if (!dbg.tracking) return;
    const float eyeW = static_cast<float>(cv::norm(ref.at(263) - ref.at(33)));
    for (const auto& [idx, pt] : ref) {
        const cv::Point2f got(dbg.landmarks[idx].x, dbg.landmarks[idx].y);
        const float err = static_cast<float>(cv::norm(got - pt)) / eyeW;
        CHECK(err < 0.05f, "[%s] landmark %d error %.3f of inter-ocular width", p.provider().c_str(), idx, err);
    }
}

TEST(facemesh_matches_mediapipe_reference_directml) { checkFaceMeshAgainstReference(true); }
TEST(facemesh_matches_mediapipe_reference_cpu) { checkFaceMeshAgainstReference(false); }

namespace {
// Landmarks of a real frame (for tests that drive NeuralGaze directly).
std::vector<cv::Point3f> realLandmarks(const cv::Mat& img) {
    ec::Pipeline p(ec::requireModel(), ec::requireCascade(), false);
    ec::PipelineSettings s;
    s.gaze.enabled = false;
    s.smoothing = 0;
    ec::PipelineDebug dbg;
    cv::Mat out;
    for (int i = 0; i < 3; ++i) p.process(img, out, i / 30.0, 1 / 30.0, s, &dbg);
    return dbg.tracking ? dbg.landmarks : std::vector<cv::Point3f>{};
}

ec::NeuralGaze::EyeInput neuralEye(const std::vector<cv::Point3f>& lm, int side) {
    const auto& idx = side == 0 ? ec::mesh::kRightEyeEar : ec::mesh::kLeftEyeEar;
    ec::NeuralGaze::EyeInput in;
    for (int k = 0; k < 6; ++k) in.pts[k] = cv::Point2f(lm[idx[k]].x, lm[idx[k]].y);
    in.a = in.pts[0];
    in.b = in.pts[3];
    if (in.a.x > in.b.x) std::swap(in.a, in.b);
    const int iris = side == 0 ? ec::mesh::kRightIrisCenter : ec::mesh::kLeftIrisCenter;
    in.iris = cv::Point2f(lm[iris].x, lm[iris].y);
    return in;
}

// Centroid of the darkest 6% of a region (iris / pupil).
cv::Point2f darkestCentroid(const cv::Mat& img, const cv::Rect& r) {
    cv::Mat g;
    cv::cvtColor(img(r), g, cv::COLOR_BGR2GRAY);
    std::vector<uchar> v(g.begin<uchar>(), g.end<uchar>());
    std::nth_element(v.begin(), v.begin() + v.size() * 6 / 100, v.end());
    const uchar thr = v[v.size() * 6 / 100];
    double sx = 0, sy = 0, n = 0;
    for (int y = 0; y < g.rows; ++y)
        for (int x = 0; x < g.cols; ++x)
            if (g.at<uchar>(y, x) <= thr) {
                sx += x;
                sy += y;
                ++n;
            }
    return {static_cast<float>(sx / n) + r.x, static_cast<float>(sy / n) + r.y};
}
}  // namespace

TEST(neural_gaze_moves_real_iris_with_the_angle) {
    const auto img = cv::imread("tests/data/frame0.png");
    CHECK(!img.empty(), "missing tests/data/frame0.png");
    const auto dir = ec::requireModel().parent_path();
    CHECK(std::filesystem::exists(dir / "gaze_warp_L.onnx"), "missing models/gaze_warp_L.onnx");
    if (img.empty() || !std::filesystem::exists(dir / "gaze_warp_L.onnx")) return;
    const auto lm = realLandmarks(img);
    CHECK(!lm.empty(), "face not tracked");
    if (lm.empty()) return;
    ec::NeuralGaze net(dir / "gaze_warp_L.onnx", dir / "gaze_warp_R.onnx");
    for (int side = 0; side < 2; ++side) {
        const auto in = neuralEye(lm, side);
        const float w = static_cast<float>(cv::norm(in.b - in.a));
        const cv::Point2f mid = (in.a + in.b) * 0.5f;
        const cv::Rect r(static_cast<int>(mid.x - 0.45f * w), static_cast<int>(mid.y - 0.3f * w), static_cast<int>(0.9f * w),
                         static_cast<int>(0.6f * w));
        const cv::Point2f c0 = darkestCentroid(img, r);
        cv::Mat right = img.clone(), left = img.clone(), up = img.clone(), still = img.clone();
        CHECK(net.redirect(img, right, in, side, 0, 15), "redirect failed");
        net.redirect(img, left, in, side, 0, -15);
        net.redirect(img, up, in, side, 15, 0);
        net.redirect(img, still, in, side, 0, 0);
        const float dr = (darkestCentroid(right, r).x - c0.x) / w, dl = (darkestCentroid(left, r).x - c0.x) / w;
        const float du = (darkestCentroid(up, r).y - c0.y) / w;
        CHECK(dr > 0.03f && dl < -0.03f, "[eye%d] horizontal redirection: right %+.3f W, left %+.3f W", side, dr, dl);
        CHECK(du < -0.01f, "[eye%d] upward redirection moved the iris %+.3f W", side, du);
        // Zero angle is close to identity: nothing visible changes.
        cv::Mat diff;
        cv::absdiff(img(r), still(r), diff);
        const double meanDiff = cv::mean(diff)[0] + cv::mean(diff)[1] + cv::mean(diff)[2];
        CHECK(meanDiff / 3.0 < 6.0, "[eye%d] zero angle changed the eye: mean diff %.1f", side, meanDiff / 3.0);
        // Nothing outside the patch is touched.
        const cv::Rect box = net.frameRect(in, img.size());
        cv::Mat outside = cv::Mat::ones(img.size(), CV_8UC1) * 255;
        outside(box).setTo(0);
        cv::Mat d2;
        cv::absdiff(img, right, d2);
        cv::cvtColor(d2, d2, cv::COLOR_BGR2GRAY);
        CHECK(cv::countNonZero(d2 & outside) == 0, "[eye%d] pixels outside the eye patch changed", side);
    }
    const auto in = neuralEye(lm, 0);
    cv::Mat tmp = img.clone();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) net.redirect(img, tmp, in, 0, 5, 10);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    std::printf("    neural redirect: %.2f ms per eye (CPU)\n", ms);
    ec::NeuralGaze gpu(dir / "gaze_warp_L.onnx", dir / "gaze_warp_R.onnx", true);
    gpu.redirect(img, tmp, in, 0, 5, 10);
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) gpu.redirect(img, tmp, in, 0, 5, 10);
    const double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / 20.0;
    std::printf("    neural redirect: %.2f ms per eye (%s)\n", gms, gpu.provider().c_str());
}

TEST(neural_far_side_look_is_left_as_is) {
    // Beyond the range the network redirects cleanly it tears or smears the
    // eye; as NVIDIA Broadcast does, the real eyes are shown instead.
    const auto img = cv::imread("tests/data/frame480.png");
    CHECK(!img.empty(), "missing tests/data/frame480.png");
    if (img.empty()) return;
    ec::Pipeline p(ec::requireModel(), ec::requireCascade(), ec::InferenceDevice::CPU);
    ec::PipelineSettings s;
    s.deglare.level = ec::DeglareLevel::Off;
    ec::PipelineDebug dbg;
    cv::Mat out;
    for (int i = 0; i < 40; ++i) p.process(img, out, i / 30.0, 1 / 30.0, s, &dbg);
    CHECK(dbg.tracking, "face not tracked");
    const float dev = (dbg.gaze.eyes[0].deviation + dbg.gaze.eyes[1].deviation) * 0.5f;
    CHECK(dev > 0.15f, "test frame should be a far side look, deviation %.3f", dev);
    cv::Mat diff;
    cv::absdiff(out, img, diff);
    double mx = 0;
    cv::minMaxLoc(diff.reshape(1), nullptr, &mx);
    CHECK(mx <= 3.0, "far look was altered by up to %.0f levels", mx);
}

TEST(neural_screen_look_is_a_single_warp_not_a_double_iris) {
    // The neural redirection was once cross-faded with the geometric
    // re-render, which showed two half-transparent irises. A look within the
    // clean range must be corrected by exactly one network warp of the eye.
    const auto img = cv::imread("tests/data/user_glasses.png");
    CHECK(!img.empty(), "missing tests/data/user_glasses.png");
    if (img.empty()) return;
    ec::Pipeline p(ec::requireModel(), ec::requireCascade(), ec::InferenceDevice::CPU);
    CHECK(p.neuralGazeLoaded(), "neural gaze models not loaded");
    if (!p.neuralGazeLoaded()) return;
    ec::PipelineSettings s;
    s.deglare.level = ec::DeglareLevel::Off;
    ec::PipelineDebug dbg;
    cv::Mat out;
    for (int i = 0; i < 40; ++i) p.process(img, out, i / 30.0, 1 / 30.0, s, &dbg);
    CHECK(dbg.tracking, "face not tracked");
    const float dev = (dbg.gaze.eyes[0].deviation + dbg.gaze.eyes[1].deviation) * 0.5f;
    CHECK(dev > 0.04f, "test frame should be a look at the screen, deviation %.3f", dev);
    const auto dir = ec::requireModel().parent_path();
    ec::NeuralGaze net(dir / "gaze_warp_L.onnx", dir / "gaze_warp_R.onnx");
    cv::Mat expected = img.clone();
    for (int e = 0; e < 2; ++e) {
        CHECK(dbg.gaze.eyes[e].neural, "eye%d not corrected by the network", e);
        auto in = neuralEye(dbg.landmarks, e);
        in.iris = dbg.gaze.eyes[e].irisCenter;  // the corrector's (filtered) iris carries the highlight
        net.redirect(img, expected, in, e, dbg.gaze.eyes[e].neuralV, dbg.gaze.eyes[e].neuralH, 1.0f,
                     dbg.gaze.eyes[e].offsetApplied);
    }
    for (int e = 0; e < 2; ++e) {
        const cv::Rect box = net.frameRect(neuralEye(dbg.landmarks, e), img.size());
        cv::Mat diff;
        cv::absdiff(out(box), expected(box), diff);
        double mx = 0;
        cv::minMaxLoc(diff.reshape(1), nullptr, &mx);
        CHECK(mx <= 3.0, "eye%d differs from a single network warp by up to %.0f levels (double iris)", e, mx);
    }
}

TEST(pipeline_neural_centres_user_gaze_without_overshoot) {
    // Live reports: looking up stayed up (under-correction) and looking left
    // came out looking right (over-correction). Each photo must end up close
    // to the camera target, and never pushed past it to the other side.
    for (const char* file : {"tests/data/user_up.png", "tests/data/user_left.png", "tests/data/user_glasses.png"}) {
        const auto img = cv::imread(file);
        CHECK(!img.empty(), "missing %s", file);
        if (img.empty()) continue;
        ec::Pipeline p(ec::requireModel(), ec::requireCascade(), true);
        ec::PipelineSettings s;
        ec::PipelineDebug dbg;
        cv::Mat out;
        for (int i = 0; i < 40; ++i) p.process(img, out, i / 30.0, 1 / 30.0, s, &dbg);
        CHECK(dbg.tracking, "%s: face not tracked", file);
        CHECK(p.neuralGaze() != nullptr && p.neuralGaze()->gain(0).measured, "%s: neural gain not calibrated", file);
        ec::Pipeline q(ec::requireModel(), ec::requireCascade(), true);
        ec::PipelineSettings off;
        off.gaze.enabled = false;
        off.deglare.level = ec::DeglareLevel::Off;
        off.smoothing = 0;
        ec::PipelineDebug d2;
        cv::Mat tmp;
        for (int i = 0; i < 5; ++i) q.process(out, tmp, i / 30.0, 1 / 30.0, off, &d2);
        CHECK(d2.tracking, "%s: corrected face not tracked", file);
        if (!dbg.tracking || !d2.tracking) continue;
        for (int e = 0; e < 2; ++e) {
            const auto& b = dbg.gaze.eyes[e];
            const auto& a = d2.gaze.eyes[e];
            const float w = static_cast<float>(cv::norm(b.contour[0] - b.contour[8]));
            const cv::Point2f before = (b.target - b.irisCenter) * (1.0f / w);
            const cv::Point2f after = (a.target - a.irisCenter) * (1.0f / w);
            const float nb = static_cast<float>(cv::norm(before));
            const float along = before.dot(after) / std::max(nb, 1e-4f);  // >0 under, <0 over-corrected
            std::printf("    %s eye%d: before (%+.3f,%+.3f) after (%+.3f,%+.3f) W, angles V=%.0f H=%.0f\n", file, e, before.x,
                        before.y, after.x, after.y, b.neuralV, b.neuralH);
            if (nb < 0.03f) continue;
            // These photos are small (an eye is ~35 px, 0.03 W ~ 1 px), so only
            // the direction of the change is asserted, not its exact size.
            const bool leftAsIs = cv::norm(after - before) < 0.012;  // far look: real eyes kept
            CHECK(leftAsIs || static_cast<float>(cv::norm(after)) < 0.9f * nb || cv::norm(after) < 0.03,
                  "%s eye%d: not corrected enough, deviation %.3f -> %.3f W", file, e, nb, cv::norm(after));
            CHECK(along > -std::max(0.3f * nb, 0.03f), "%s eye%d: over-corrected past the camera (%.3f W to the other side)", file, e, -along);
        }
    }
}

TEST(real_session_face_tracked_in_every_light_and_direction) {
    // Real webcam session of a user with thick glasses frames: one frame per
    // prompt (camera, left, right, up, down, diagonals, free) in bright,
    // medium and dark light. The Haar detector missed the face in ~40% of
    // the bright session, which left the gaze uncorrected; every frame must
    // be tracked from a cold start.
    int n = 0;
    for (const auto& f : std::filesystem::directory_iterator("tests/data/real/frames")) {
        const auto img = cv::imread(f.path().string());
        if (img.empty()) continue;
        ++n;
        ec::Pipeline p(ec::requireModel(), ec::requireCascade(), ec::InferenceDevice::CPU);
        ec::PipelineSettings s;
        ec::PipelineDebug dbg;
        cv::Mat out;
        for (int i = 0; i < 3; ++i) p.process(img, out, i / 30.0, 1 / 30.0, s, &dbg);
        CHECK(dbg.tracking, "%s: face not tracked", f.path().filename().string().c_str());
        if (!dbg.tracking) continue;
        // Looking up: the lids rise with the eye, so only a corner-based
        // reference sees it; the target must be below the iris.
        if (f.path().filename().string().find("_up.") != std::string::npos) {
            float down = 0;
            for (const auto& e : dbg.gaze.eyes) {
                cv::Point2f ex = (e.contour[8] - e.contour[0]) * (1.0f / static_cast<float>(cv::norm(e.contour[8] - e.contour[0])));
                if (ex.x < 0) ex = -ex;  // ey then points down the image for both eyes
                down += (e.target - e.irisCenter).dot(cv::Point2f(-ex.y, ex.x)) / static_cast<float>(cv::norm(e.contour[8] - e.contour[0]));
            }
            CHECK(std::abs(down) * 0.5f > 0.01f && down > 0, "%s: upward look not seen (target %.3f W below the iris)",
                  f.path().filename().string().c_str(), down * 0.5f);
        }
    }
    CHECK(n == 30, "expected 30 real frames, found %d", n);
}

TEST(pipeline_geometric_corrects_real_averted_gaze) {
    // The geometric renderer (neural off) still corrects large look-aways.
    const auto img = cv::imread("tests/data/frame480.png");
    CHECK(!img.empty(), "missing tests/data/frame480.png");
    if (img.empty()) return;
    ec::Pipeline p(ec::requireModel(), ec::requireCascade(), true);
    ec::PipelineSettings s;
    s.gaze.neural = false;
    ec::PipelineDebug dbg;
    cv::Mat out;
    for (int i = 0; i < 30; ++i) p.process(img, out, i / 30.0, 1 / 30.0, s, &dbg);
    CHECK(dbg.tracking, "face not tracked");
    const float devBefore = (dbg.gaze.eyes[0].deviation + dbg.gaze.eyes[1].deviation) * 0.5f;
    // Re-detect the corrected image with a fresh pipeline (correction off).
    ec::Pipeline q(ec::requireModel(), ec::requireCascade(), true);
    ec::PipelineSettings off;
    off.gaze.enabled = false;
    off.deglare.level = ec::DeglareLevel::Off;
    off.smoothing = 0;
    ec::PipelineDebug d2;
    cv::Mat tmp;
    for (int i = 0; i < 5; ++i) q.process(out, tmp, i / 30.0, 1 / 30.0, off, &d2);
    CHECK(d2.tracking, "corrected face not tracked");
    const float devAfter = (d2.gaze.eyes[0].deviation + d2.gaze.eyes[1].deviation) * 0.5f;
    CHECK(devAfter < 0.5f * devBefore && devAfter < 0.10f, "deviation before %.3f after %.3f (eye widths)", devBefore, devAfter);
    std::printf("    real frame: deviation %.3f -> %.3f eye widths, %.1f ms/frame (%s)\n", devBefore, devAfter, dbg.totalMs,
                p.provider().c_str());
    for (int e = 0; e < 2; ++e)
        std::printf("    eye%d neural=%d angles V=%.1f H=%.1f\n", e, dbg.gaze.eyes[e].neural ? 1 : 0, dbg.gaze.eyes[e].neuralV,
                    dbg.gaze.eyes[e].neuralH);
    if (p.neuralGaze() != nullptr)
        for (int e = 0; e < 2; ++e) {
            const auto& g = p.neuralGaze()->gain(e);
            std::printf("    eye%d gain measured=%d h+%.4f h-%.4f v+%.4f v-%.4f\n", e, g.measured ? 1 : 0, g.hPos, g.hNeg, g.vPos,
                        g.vNeg);
        }
    cv::imwrite("tests/out/pipeline_frame480.png", out);
}

// -------------------------------------------------------------------- main --
int main() {
    std::filesystem::create_directories("tests/out");
    int failedTests = 0;
    for (const auto& t : registry()) {
        const int before = g_failures;
        try {
            t.fn();
        } catch (const std::exception& e) {
            ++g_failures;
            std::printf("    EXCEPTION: %s\n", e.what());
        }
        const bool ok = g_failures == before;
        failedTests += ok ? 0 : 1;
        std::printf("[%s] %s\n", ok ? " OK " : "FAIL", t.name.c_str());
    }
    std::printf("\n%zu tests, %d failed\n", registry().size(), failedTests);
    return failedTests == 0 ? 0 : 1;
}
