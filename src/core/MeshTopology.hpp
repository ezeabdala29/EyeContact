#pragma once
// Landmark indices of the MediaPipe face mesh (478 points with refined iris).
// "Right"/"Left" refer to the subject: the subject's right eye appears on the
// LEFT side of a non-mirrored camera image.
#include <array>
#include <cstddef>

namespace ec::mesh {

inline constexpr std::size_t kLandmarkCount = 478;

// Inner eyelid margin, ordered around the eye (lower lid, then upper lid).
inline constexpr std::array<int, 16> kRightEyeContour{33,  7,   163, 144, 145, 153, 154, 155,
                                                      133, 173, 157, 158, 159, 160, 161, 246};
inline constexpr std::array<int, 16> kLeftEyeContour{263, 249, 390, 373, 374, 380, 381, 382,
                                                     362, 398, 384, 385, 386, 387, 388, 466};

// Six-point EAR layout: p1 outer corner, p2/p3 upper lid, p4 inner corner, p5/p6 lower lid.
inline constexpr std::array<int, 6> kRightEyeEar{33, 160, 158, 133, 153, 144};
inline constexpr std::array<int, 6> kLeftEyeEar{263, 387, 385, 362, 380, 373};

inline constexpr int kRightIrisCenter = 468;
inline constexpr std::array<int, 4> kRightIrisRing{469, 470, 471, 472};
inline constexpr int kLeftIrisCenter = 473;
inline constexpr std::array<int, 4> kLeftIrisRing{474, 475, 476, 477};

inline constexpr int kRightUpperLid = 159;
inline constexpr int kRightLowerLid = 145;
inline constexpr int kLeftUpperLid = 386;
inline constexpr int kLeftLowerLid = 374;

inline constexpr int kRightEyeOuter = 33;
inline constexpr int kRightEyeInner = 133;
inline constexpr int kLeftEyeOuter = 263;
inline constexpr int kLeftEyeInner = 362;

inline constexpr int kNoseTip = 1;
inline constexpr int kForehead = 10;
inline constexpr int kChin = 152;
inline constexpr int kFaceSideRight = 234;
inline constexpr int kFaceSideLeft = 454;

}  // namespace ec::mesh
