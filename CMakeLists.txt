# =============================================================================
#  EyeContactCPP - real-time gaze correction (Windows x64, MSVC, DirectML)
#
#  Targets:
#    EyeContactCPP    GUI app (Dear ImGui control panel + clean OBS window)
#    EyeContactCLI    offline processing of videos/images (evaluation)
#    EyeContactTests  unit + integration tests (run with ctest)
# =============================================================================
cmake_minimum_required(VERSION 3.22)
project(EyeContactCPP VERSION 2.0.0 LANGUAGES CXX)

if(NOT MSVC)
    message(FATAL_ERROR "EyeContactCPP targets MSVC only.")
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "EyeContactCPP must be built as x64.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(EC_LIBS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/libs")

# ----------------------------------------------------------------- OpenCV --
set(OPENCV_ROOT "${EC_LIBS_DIR}/opencv/build")
set(OPENCV_VC "")
foreach(_vc vc17 vc16 vc15)
    if(EXISTS "${OPENCV_ROOT}/x64/${_vc}/lib" AND EXISTS "${OPENCV_ROOT}/x64/${_vc}/bin")
        set(OPENCV_VC "${_vc}")
        break()
    endif()
endforeach()
if(OPENCV_VC STREQUAL "")
    message(FATAL_ERROR "OpenCV not found under ${OPENCV_ROOT}/x64/vc17|vc16.")
endif()
set(OPENCV_LIB_DIR "${OPENCV_ROOT}/x64/${OPENCV_VC}/lib")
set(OPENCV_BIN_DIR "${OPENCV_ROOT}/x64/${OPENCV_VC}/bin")

file(GLOB _ocv_libs "${OPENCV_LIB_DIR}/opencv_world*.lib")
file(GLOB _ocv_dlls "${OPENCV_BIN_DIR}/opencv_world*.dll")
foreach(_f IN LISTS _ocv_libs)
    get_filename_component(_n "${_f}" NAME)
    if(_n MATCHES "^opencv_world[0-9]+d\\.lib$")
        set(OPENCV_WORLD_LIB_DEBUG "${_f}")
    elseif(_n MATCHES "^opencv_world[0-9]+\\.lib$")
        set(OPENCV_WORLD_LIB_RELEASE "${_f}")
    endif()
endforeach()
foreach(_f IN LISTS _ocv_dlls)
    get_filename_component(_n "${_f}" NAME)
    if(_n MATCHES "^opencv_world[0-9]+d\\.dll$")
        set(OPENCV_WORLD_DLL_DEBUG "${_f}")
    elseif(_n MATCHES "^opencv_world[0-9]+\\.dll$")
        set(OPENCV_WORLD_DLL_RELEASE "${_f}")
    endif()
endforeach()
if(NOT OPENCV_WORLD_LIB_RELEASE OR NOT OPENCV_WORLD_DLL_RELEASE)
    message(FATAL_ERROR "opencv_world<ver>.lib/.dll not found in ${OPENCV_LIB_DIR}.")
endif()
if(NOT OPENCV_WORLD_LIB_DEBUG OR NOT OPENCV_WORLD_DLL_DEBUG)
    set(OPENCV_WORLD_LIB_DEBUG "${OPENCV_WORLD_LIB_RELEASE}")
    set(OPENCV_WORLD_DLL_DEBUG "${OPENCV_WORLD_DLL_RELEASE}")
endif()

add_library(opencv_world SHARED IMPORTED)
set_target_properties(opencv_world PROPERTIES
    IMPORTED_CONFIGURATIONS "RELEASE;DEBUG"
    IMPORTED_IMPLIB_RELEASE   "${OPENCV_WORLD_LIB_RELEASE}"
    IMPORTED_LOCATION_RELEASE "${OPENCV_WORLD_DLL_RELEASE}"
    IMPORTED_IMPLIB_DEBUG     "${OPENCV_WORLD_LIB_DEBUG}"
    IMPORTED_LOCATION_DEBUG   "${OPENCV_WORLD_DLL_DEBUG}"
    MAP_IMPORTED_CONFIG_RELWITHDEBINFO Release
    MAP_IMPORTED_CONFIG_MINSIZEREL     Release
    INTERFACE_INCLUDE_DIRECTORIES "${OPENCV_ROOT}/include")

file(GLOB OPENCV_VIDEOIO_DLLS "${OPENCV_BIN_DIR}/opencv_videoio_*_64.dll")
set(OPENCV_HAAR_XML "${OPENCV_ROOT}/etc/haarcascades/haarcascade_frontalface_default.xml")

# ----------------------------------------------------------- ONNX Runtime --
set(ORT_ROOT "${EC_LIBS_DIR}/onnxruntime-dml")
set(ORT_INCLUDE_DIR "${ORT_ROOT}/build/native/include")
set(ORT_NATIVE_DIR "${ORT_ROOT}/runtimes/win-x64/native")
foreach(_req "${ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h" "${ORT_INCLUDE_DIR}/dml_provider_factory.h"
             "${ORT_NATIVE_DIR}/onnxruntime.lib" "${ORT_NATIVE_DIR}/onnxruntime.dll")
    if(NOT EXISTS "${_req}")
        message(FATAL_ERROR "ONNX Runtime DirectML file missing: ${_req}")
    endif()
endforeach()
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
    IMPORTED_IMPLIB   "${ORT_NATIVE_DIR}/onnxruntime.lib"
    IMPORTED_LOCATION "${ORT_NATIVE_DIR}/onnxruntime.dll"
    INTERFACE_INCLUDE_DIRECTORIES "${ORT_INCLUDE_DIR}")
file(GLOB ORT_EXTRA_DLLS "${ORT_NATIVE_DIR}/onnxruntime_providers_shared.dll")

# --------------------------------------------------------------- DirectML --
# The DLL must sit next to the .exe (the System32 copy is too old for ORT).
set(DIRECTML_DLL "${EC_LIBS_DIR}/directml/bin/x64-win/DirectML.dll")
if(NOT EXISTS "${DIRECTML_DLL}")
    message(FATAL_ERROR "DirectML.dll not found: ${DIRECTML_DLL}")
endif()

# ------------------------------------------------------------------ ImGui --
set(IMGUI_DIR "${EC_LIBS_DIR}/imgui")
add_library(imgui STATIC
    "${IMGUI_DIR}/imgui.cpp" "${IMGUI_DIR}/imgui_draw.cpp" "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp" "${IMGUI_DIR}/backends/imgui_impl_win32.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_dx11.cpp")
target_include_directories(imgui SYSTEM PUBLIC "${IMGUI_DIR}" "${IMGUI_DIR}/backends")
target_compile_definitions(imgui PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)

# ------------------------------------------------------------- core (hdr) --
add_library(eyecontact_core INTERFACE)
target_include_directories(eyecontact_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(eyecontact_core INTERFACE opencv_world onnxruntime)
if(EXISTS "${EC_LIBS_DIR}/directml/include/DirectML.h")
    target_include_directories(eyecontact_core SYSTEM INTERFACE "${EC_LIBS_DIR}/directml/include")
endif()
target_compile_definitions(eyecontact_core INTERFACE
    NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS
    EYECONTACT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(eyecontact_core INTERFACE
    /W4 /permissive- /utf-8 /Zc:__cplusplus /MP
    $<$<CONFIG:Release>:/O2 /Oi /fp:fast /arch:AVX2>)

# ---------------------------------------------------------------- targets --
add_executable(EyeContactCPP WIN32 src/app/main.cpp src/app/app.rc)
target_link_libraries(EyeContactCPP PRIVATE eyecontact_core imgui d3d11 dxgi d3dcompiler dwmapi strmiids ole32 oleaut32)

add_executable(EyeContactCLI src/tools/cli.cpp)
target_link_libraries(EyeContactCLI PRIVATE eyecontact_core)

add_executable(EyeContactTests tests/unit_tests.cpp)
target_link_libraries(EyeContactTests PRIVATE eyecontact_core)

enable_testing()
add_test(NAME EyeContactTests COMMAND EyeContactTests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

# ------------------------------------------------- runtime files POST_BUILD --
set(EC_RUNTIME_FILES "${DIRECTML_DLL}" ${ORT_EXTRA_DLLS} ${OPENCV_VIDEOIO_DLLS})
if(EXISTS "${OPENCV_HAAR_XML}")
    list(APPEND EC_RUNTIME_FILES "${OPENCV_HAAR_XML}")
endif()
foreach(_t EyeContactCPP EyeContactCLI EyeContactTests)
    add_custom_command(TARGET ${_t} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:opencv_world>" "$<TARGET_FILE:onnxruntime>" ${EC_RUNTIME_FILES}
                "$<TARGET_FILE_DIR:${_t}>"
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${_t}>/models"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_CURRENT_SOURCE_DIR}/models/face_landmarker.onnx"
                "${CMAKE_CURRENT_SOURCE_DIR}/models/gaze_warp_L.onnx" "${CMAKE_CURRENT_SOURCE_DIR}/models/gaze_warp_R.onnx"
                "${CMAKE_CURRENT_SOURCE_DIR}/models/LICENSE-gaze_warp.txt"
                "${CMAKE_CURRENT_SOURCE_DIR}/models/face_detection_yunet_2023mar.onnx"
                "${CMAKE_CURRENT_SOURCE_DIR}/models/LICENSE-yunet.txt"
                "$<TARGET_FILE_DIR:${_t}>/models/"
        COMMENT "Copying runtime DLLs and model for ${_t}")
endforeach()
