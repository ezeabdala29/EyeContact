#pragma once
// -----------------------------------------------------------------------------
//  One Euro Filter (Casiez, Roussel, Vogel - CHI 2012)
//
//  An adaptive low-pass filter: when the signal is still, the cutoff frequency
//  stays at `minCutoff` (strong smoothing, no jitter); when the signal moves
//  fast, the cutoff rises by `beta * |speed|` (little smoothing, no lag).
// -----------------------------------------------------------------------------
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

#include <opencv2/core.hpp>

namespace ec {

// First-order exponential low-pass filter.
class LowPassFilter {
public:
    double filter(double value, double alpha) noexcept {
        if (!initialized_) {
            state_ = value;
            initialized_ = true;
        } else {
            state_ = alpha * value + (1.0 - alpha) * state_;
        }
        return state_;
    }

    [[nodiscard]] double last() const noexcept { return state_; }
    [[nodiscard]] bool initialized() const noexcept { return initialized_; }
    void reset() noexcept { initialized_ = false; }

private:
    double state_ = 0.0;
    bool initialized_ = false;
};

class OneEuroFilter {
public:
    explicit OneEuroFilter(double minCutoff = 1.0, double beta = 0.0, double dCutoff = 1.0) noexcept
        : minCutoff_(minCutoff), beta_(beta), dCutoff_(dCutoff) {}

    void setParameters(double minCutoff, double beta, double dCutoff) noexcept {
        minCutoff_ = minCutoff > 1e-4 ? minCutoff : 1e-4;
        beta_ = beta > 0.0 ? beta : 0.0;
        dCutoff_ = dCutoff > 1e-4 ? dCutoff : 1e-4;
    }

    void reset() noexcept {
        x_.reset();
        dx_.reset();
        hasLastTime_ = false;
    }

    // `timestampSec` must be monotonic (seconds). A non-increasing timestamp
    // returns the previous estimate unchanged.
    double filter(double value, double timestampSec) noexcept {
        if (!hasLastTime_) {
            hasLastTime_ = true;
            lastTime_ = timestampSec;
            dx_.filter(0.0, 1.0);
            return x_.filter(value, 1.0);
        }

        const double dt = timestampSec - lastTime_;
        if (dt <= 0.0) {
            return x_.last();
        }
        lastTime_ = timestampSec;

        const double rate = 1.0 / dt;
        const double rawSpeed = (value - x_.last()) * rate;
        const double speed = dx_.filter(rawSpeed, alpha(rate, dCutoff_));
        const double cutoff = minCutoff_ + beta_ * std::abs(speed);
        return x_.filter(value, alpha(rate, cutoff));
    }

private:
    static double alpha(double rate, double cutoff) noexcept {
        const double tau = 1.0 / (2.0 * std::numbers::pi * cutoff);
        const double te = 1.0 / rate;
        return 1.0 / (1.0 + tau / te);
    }

    double minCutoff_;
    double beta_;
    double dCutoff_;
    LowPassFilter x_;
    LowPassFilter dx_;
    double lastTime_ = 0.0;
    bool hasLastTime_ = false;
};

// Applies one independent One Euro filter per coordinate of a landmark set.
// Filters are allocated once (on the first call) and reused every frame.
class LandmarkSmoother {
public:
    void setParameters(double minCutoff, double beta, double dCutoff = 1.0) noexcept {
        minCutoff_ = minCutoff;
        beta_ = beta;
        dCutoff_ = dCutoff;
        for (auto& f : fx_) f.setParameters(minCutoff_, beta_, dCutoff_);
        for (auto& f : fy_) f.setParameters(minCutoff_, beta_, dCutoff_);
        for (auto& f : fz_) f.setParameters(minCutoff_, beta_, dCutoff_);
    }

    void reset() noexcept {
        for (auto& f : fx_) f.reset();
        for (auto& f : fy_) f.reset();
        for (auto& f : fz_) f.reset();
    }

    // Filters `points` in place (pixel coordinates; z in the same pixel scale).
    void apply(std::vector<cv::Point3f>& points, double timestampSec) {
        if (fx_.size() != points.size()) {
            fx_.assign(points.size(), OneEuroFilter(minCutoff_, beta_, dCutoff_));
            fy_.assign(points.size(), OneEuroFilter(minCutoff_, beta_, dCutoff_));
            fz_.assign(points.size(), OneEuroFilter(minCutoff_, beta_, dCutoff_));
        }
        for (std::size_t i = 0; i < points.size(); ++i) {
            points[i].x = static_cast<float>(fx_[i].filter(points[i].x, timestampSec));
            points[i].y = static_cast<float>(fy_[i].filter(points[i].y, timestampSec));
            points[i].z = static_cast<float>(fz_[i].filter(points[i].z, timestampSec));
        }
    }

private:
    double minCutoff_ = 1.0;
    double beta_ = 0.0;
    double dCutoff_ = 1.0;
    std::vector<OneEuroFilter> fx_;
    std::vector<OneEuroFilter> fy_;
    std::vector<OneEuroFilter> fz_;
};

}  // namespace ec
