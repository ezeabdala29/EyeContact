#pragma once
// Locates runtime resources next to the executable, in its parents, in the
// working directory and finally in the source tree.
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace ec {

inline std::filesystem::path executableDir() {
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (n == 0) return std::filesystem::current_path();
        if (n < buffer.size()) {
            buffer.resize(n);
            return std::filesystem::path(buffer).parent_path();
        }
        buffer.resize(buffer.size() * 2);
    }
}

inline std::optional<std::filesystem::path> findResource(const std::filesystem::path& relative) {
    const auto exe = executableDir();
    std::vector<std::filesystem::path> candidates{exe / relative, exe / ".." / relative, exe / ".." / ".." / relative,
                                                  std::filesystem::current_path() / relative};
#ifdef EYECONTACT_SOURCE_DIR
    candidates.push_back(std::filesystem::path(EYECONTACT_SOURCE_DIR) / relative);
#endif
    for (const auto& c : candidates) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(c, ec)) return c.lexically_normal();
    }
    return std::nullopt;
}

inline std::filesystem::path requireModel() {
    if (auto p = findResource("models/face_landmarker.onnx")) return *p;
    throw std::runtime_error("models/face_landmarker.onnx not found.");
}

inline std::filesystem::path requireCascade() {
    if (auto p = findResource("haarcascade_frontalface_default.xml")) return *p;
    if (auto p = findResource("libs/opencv/build/etc/haarcascades/haarcascade_frontalface_default.xml")) return *p;
    throw std::runtime_error("haarcascade_frontalface_default.xml not found.");
}

}  // namespace ec
