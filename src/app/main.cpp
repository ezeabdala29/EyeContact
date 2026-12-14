// -----------------------------------------------------------------------------
//  EyeContactCPP - GUI application
//
//   * "Camara Limpia - OBS": the processed camera image only (GDI, 1:1 pixels)
//     to be captured by OBS (Window Capture). No HUD is ever drawn on it.
//   * "EyeContact - Panel de Control": Dear ImGui (Direct3D 11) with every
//     setting, live preview with optional debug overlay and performance data.
//
//  Threads: a worker thread owns the camera and the pipeline; the UI thread
//  renders at the monitor refresh rate and never waits for inference.
//  Global hotkey: Ctrl+Alt+E toggles the effect.
// -----------------------------------------------------------------------------
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <windows.h>
#include <d3d11.h>
#include <dshow.h>
#include <dwmapi.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"

#include "app/Config.hpp"
#include "core/Pipeline.hpp"
#include "core/Resources.hpp"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace {

constexpr wchar_t kCleanTitle[] = L"Camara Limpia - OBS";
constexpr wchar_t kPanelTitle[] = L"EyeContact - Panel de Control";
constexpr int kHotkeyToggle = 1;

std::string narrow(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<std::size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

// DirectShow device names, in the same order OpenCV's CAP_DSHOW uses.
std::vector<std::string> listCameras() {
    std::vector<std::string> names;
    ICreateDevEnum* devEnum = nullptr;
    if (FAILED(CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&devEnum)))) return names;
    IEnumMoniker* monikers = nullptr;
    if (devEnum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, &monikers, 0) == S_OK) {
        IMoniker* m = nullptr;
        while (monikers->Next(1, &m, nullptr) == S_OK) {
            IPropertyBag* bag = nullptr;
            std::string name = "Cámara " + std::to_string(names.size());
            if (SUCCEEDED(m->BindToStorage(nullptr, nullptr, IID_PPV_ARGS(&bag)))) {
                VARIANT v;
                VariantInit(&v);
                if (SUCCEEDED(bag->Read(L"FriendlyName", &v, nullptr)) && v.vt == VT_BSTR) name = narrow(v.bstrVal);
                VariantClear(&v);
                bag->Release();
            }
            names.push_back(name);
            m->Release();
        }
        monikers->Release();
    }
    devEnum->Release();
    return names;
}

// ------------------------------------------------------------------ worker --
struct WorkerStats {
    double captureFps = 0, processMs = 0;
    std::string provider, status;
    double benchGpu = 0, benchCpu = 0;
    cv::Size frameSize{0, 0};
    bool cameraOk = false, pipelineReady = false;
};

class Worker {
public:
    explicit Worker(const ec::AppConfig& cfg) : cfg_(cfg) {}
    ~Worker() { stop(); }

    void start() {
        running_ = true;
        thread_ = std::thread([this] { run(); });
    }
    void stop() {
        running_ = false;
        if (thread_.joinable()) thread_.join();
    }

    void setConfig(const ec::AppConfig& c) {
        std::lock_guard lock(cfgMutex_);
        if (c.device != cfg_.device) restartPipeline_ = true;
        if (c.cameraIndex != cfg_.cameraIndex || c.resolution != cfg_.resolution || c.fps != cfg_.fps) restartCamera_ = true;
        cfg_ = c;
    }
    void requestCalibration() { calibrate_ = true; }
    void requestClearCalibration() { clearCalibration_ = true; }
    void requestRelearnIris() { relearn_ = true; }
    void setWantInput(bool v) { wantInput_ = v; }
    void setWantGlare(bool v) { wantGlare_ = v; }

    // Copies the latest result if newer than `seq`. Returns true when copied.
    bool fetch(std::uint64_t& seq, cv::Mat& output, cv::Mat& input, ec::PipelineDebug& dbg, WorkerStats& stats) {
        std::lock_guard lock(outMutex_);
        stats = stats_;
        if (seq == seq_) return false;
        seq = seq_;
        output_.copyTo(output);
        if (wantInput_) input_.copyTo(input);
        dbg.gaze = dbg_.gaze;
        dbg.landmarks = dbg_.landmarks;
        dbg.tracking = dbg_.tracking;
        dbg.presence = dbg_.presence;
        dbg.inferMs = dbg_.inferMs;
        dbg.deglareMs = dbg_.deglareMs;
        dbg.gazeMs = dbg_.gazeMs;
        dbg.totalMs = dbg_.totalMs;
        dbg.glarePixels = dbg_.glarePixels;
        if (wantGlare_) dbg_.glareMask.copyTo(dbg.glareMask);
        return true;
    }

    bool takeCalibration(std::array<cv::Point2f, 2>& c) {
        std::lock_guard lock(outMutex_);
        if (!calibrationReady_) return false;
        calibrationReady_ = false;
        c = calibrationResult_;
        return true;
    }

private:
    void setStatus(const std::string& s) {
        std::lock_guard lock(outMutex_);
        stats_.status = s;
    }

    void run() {
        std::unique_ptr<ec::Pipeline> pipeline;
        cv::VideoCapture cap;
        cv::Mat frame, out;
        ec::PipelineDebug dbg;
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        auto last = t0;
        double fpsEma = 0;
        bool wasCalibrating = false;

        while (running_) {
            ec::AppConfig cfg;
            {
                std::lock_guard lock(cfgMutex_);
                cfg = cfg_;
            }
            if (!pipeline || restartPipeline_.exchange(false)) {
                {
                    std::lock_guard lock(outMutex_);
                    stats_.pipelineReady = false;
                    stats_.status = "Cargando modelo y midiendo GPU/CPU...";
                }
                try {
                    pipeline.reset();
                    pipeline = std::make_unique<ec::Pipeline>(ec::requireModel(), ec::requireCascade(), cfg.device);
                    if (cfg.calibrated) pipeline->corrector().setCalibration(cfg.calibration);
                    std::lock_guard lock(outMutex_);
                    stats_.provider = pipeline->provider();
                    stats_.benchGpu = pipeline->benchmarkDirectMLms();
                    stats_.benchCpu = pipeline->benchmarkCpuMs();
                    stats_.pipelineReady = true;
                    stats_.status.clear();
                } catch (const std::exception& e) {
                    setStatus(std::string("Error al cargar el modelo: ") + e.what());
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    continue;
                }
            }
            if (!cap.isOpened() || restartCamera_.exchange(false)) {
                cap.release();
                setStatus("Abriendo cámara...");
                const cv::Size want = cfg.captureSize();
                bool ok = false;
                for (const int api : {cv::CAP_DSHOW, cv::CAP_MSMF}) {
                    if (!cap.open(cfg.cameraIndex, api)) continue;
                    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
                    cap.set(cv::CAP_PROP_FRAME_WIDTH, want.width);
                    cap.set(cv::CAP_PROP_FRAME_HEIGHT, want.height);
                    cap.set(cv::CAP_PROP_FPS, cfg.fps);
                    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
                    if (cap.read(frame) && !frame.empty()) {
                        ok = true;
                        break;
                    }
                    cap.release();
                }
                {
                    std::lock_guard lock(outMutex_);
                    stats_.cameraOk = ok;
                    stats_.status = ok ? "" : "No se pudo abrir la cámara " + std::to_string(cfg.cameraIndex) + ". ¿Está en uso por otra aplicación?";
                    if (ok) stats_.frameSize = frame.size();
                }
                if (!ok) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(800));
                    continue;
                }
                pipeline->resetTracking();
            }

            if (!cap.read(frame) || frame.empty()) {
                setStatus("La cámara dejó de enviar imágenes. Reintentando...");
                cap.release();
                continue;
            }
            const auto now = Clock::now();
            const double dt = std::chrono::duration<double>(now - last).count();
            last = now;
            if (dt > 0) fpsEma = fpsEma <= 0 ? 1.0 / dt : fpsEma * 0.92 + 0.08 / dt;

            if (calibrate_.exchange(false)) pipeline->corrector().startCalibration(15);
            if (clearCalibration_.exchange(false)) pipeline->corrector().clearCalibration();
            if (relearn_.exchange(false)) pipeline->corrector().resetTemplates();

            dbg.wantGlareMask = wantGlare_;
            pipeline->process(frame, out, std::chrono::duration<double>(now - t0).count(), dt, cfg.pipeline, &dbg);

            const bool calibrating = dbg.gaze.calibrationFramesLeft > 0;
            {
                std::lock_guard lock(outMutex_);
                if (wasCalibrating && !calibrating && pipeline->corrector().calibrated()) {
                    calibrationResult_ = pipeline->corrector().calibration();
                    calibrationReady_ = true;
                }
                std::swap(output_, out);
                if (wantInput_) frame.copyTo(input_);
                std::swap(dbg_, dbg);
                stats_.captureFps = fpsEma;
                stats_.processMs = dbg_.totalMs;
                stats_.frameSize = frame.size();
                ++seq_;
            }
            wasCalibrating = calibrating;
        }
    }

    std::thread thread_;
    std::atomic<bool> running_{false}, restartPipeline_{false}, restartCamera_{false};
    std::atomic<bool> calibrate_{false}, clearCalibration_{false}, relearn_{false};
    std::atomic<bool> wantInput_{false}, wantGlare_{false};
    std::mutex cfgMutex_, outMutex_;
    ec::AppConfig cfg_;
    cv::Mat output_, input_;
    ec::PipelineDebug dbg_;
    WorkerStats stats_;
    std::uint64_t seq_ = 0;
    std::array<cv::Point2f, 2> calibrationResult_{};
    bool calibrationReady_ = false;
};

// ------------------------------------------------------------ clean window --
class CleanWindow {
public:
    bool create(HINSTANCE inst) {
        WNDCLASSEXW wc{sizeof(wc)};
        wc.lpfnWndProc = &CleanWindow::proc;
        wc.hInstance = inst;
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
        wc.lpszClassName = L"EyeContactCleanWindow";
        wc.hIcon = LoadIcon(nullptr, IDI_APPLICATION);
        RegisterClassExW(&wc);
        RECT r{0, 0, 1280, 720};
        AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
        hwnd_ = CreateWindowExW(0, wc.lpszClassName, kCleanTitle, WS_OVERLAPPEDWINDOW, 40, 40, r.right - r.left, r.bottom - r.top,
                                nullptr, nullptr, inst, this);
        return hwnd_ != nullptr;
    }
    HWND hwnd() const { return hwnd_; }
    void show(bool v) { ShowWindow(hwnd_, v ? SW_SHOWNOACTIVATE : SW_HIDE); }
    bool visible() const { return IsWindowVisible(hwnd_) != FALSE; }

    void present(const cv::Mat& bgr) {
        if (bgr.empty()) return;
        cv::cvtColor(bgr, bgra_, cv::COLOR_BGR2BGRA);
        if (bgra_.size() != lastSize_) {  // fit the client area to the camera resolution (1:1 pixels)
            lastSize_ = bgra_.size();
            RECT r{0, 0, lastSize_.width, lastSize_.height};
            AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
            SetWindowPos(hwnd_, nullptr, 0, 0, r.right - r.left, r.bottom - r.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
        }
        HDC dc = GetDC(hwnd_);
        paint(dc);
        ReleaseDC(hwnd_, dc);
    }

private:
    void paint(HDC dc) {
        if (bgra_.empty()) return;
        RECT rc;
        GetClientRect(hwnd_, &rc);
        BITMAPINFO bi{};
        bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bi.bmiHeader.biWidth = bgra_.cols;
        bi.bmiHeader.biHeight = -bgra_.rows;  // top-down
        bi.bmiHeader.biPlanes = 1;
        bi.bmiHeader.biBitCount = 32;
        bi.bmiHeader.biCompression = BI_RGB;
        const int w = rc.right - rc.left, h = rc.bottom - rc.top;
        SetStretchBltMode(dc, (w == bgra_.cols && h == bgra_.rows) ? COLORONCOLOR : HALFTONE);
        StretchDIBits(dc, 0, 0, w, h, 0, 0, bgra_.cols, bgra_.rows, bgra_.data, &bi, DIB_RGB_COLORS, SRCCOPY);
    }

    static LRESULT CALLBACK proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        CleanWindow* self = reinterpret_cast<CleanWindow*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        switch (msg) {
            case WM_NCCREATE: {
                auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
                break;
            }
            case WM_ERASEBKGND: return 1;
            case WM_PAINT: {
                PAINTSTRUCT ps;
                HDC dc = BeginPaint(hwnd, &ps);
                if (self != nullptr) self->paint(dc);
                EndPaint(hwnd, &ps);
                return 0;
            }
            case WM_CLOSE: ShowWindow(hwnd, SW_HIDE); return 0;  // hidden, re-open from the panel
            default: break;
        }
        return DefWindowProcW(hwnd, msg, wp, lp);
    }

    HWND hwnd_ = nullptr;
    cv::Mat bgra_;
    cv::Size lastSize_{0, 0};
};

// ------------------------------------------------------------- D3D panel --
struct D3D {
    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* ctx = nullptr;
    IDXGISwapChain* swap = nullptr;
    ID3D11RenderTargetView* rtv = nullptr;
    ID3D11Texture2D* previewTex = nullptr;
    ID3D11ShaderResourceView* previewSrv = nullptr;
    cv::Size previewSize{0, 0};
    UINT resizeW = 0, resizeH = 0;

    bool create(HWND hwnd) {
        DXGI_SWAP_CHAIN_DESC sd{};
        sd.BufferCount = 2;
        sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        sd.OutputWindow = hwnd;
        sd.SampleDesc.Count = 1;
        sd.Windowed = TRUE;
        sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
        const D3D_FEATURE_LEVEL levels[2] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
        D3D_FEATURE_LEVEL got;
        HRESULT hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 2, D3D11_SDK_VERSION, &sd,
                                                   &swap, &device, &got, &ctx);
        if (hr == DXGI_ERROR_UNSUPPORTED)
            hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, levels, 2, D3D11_SDK_VERSION, &sd, &swap,
                                               &device, &got, &ctx);
        if (FAILED(hr)) return false;
        createRtv();
        return true;
    }
    void createRtv() {
        ID3D11Texture2D* back = nullptr;
        swap->GetBuffer(0, IID_PPV_ARGS(&back));
        device->CreateRenderTargetView(back, nullptr, &rtv);
        back->Release();
    }
    void releaseRtv() {
        if (rtv) rtv->Release();
        rtv = nullptr;
    }
    void releasePreview() {
        if (previewSrv) previewSrv->Release();
        if (previewTex) previewTex->Release();
        previewSrv = nullptr;
        previewTex = nullptr;
    }
    void destroy() {
        releasePreview();
        releaseRtv();
        if (swap) swap->Release();
        if (ctx) ctx->Release();
        if (device) device->Release();
    }
    // Uploads an RGBA image into the (re)created dynamic preview texture.
    void uploadPreview(const cv::Mat& rgba) {
        if (rgba.size() != previewSize || !previewTex) {
            releasePreview();
            D3D11_TEXTURE2D_DESC td{};
            td.Width = static_cast<UINT>(rgba.cols);
            td.Height = static_cast<UINT>(rgba.rows);
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DYNAMIC;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            if (FAILED(device->CreateTexture2D(&td, nullptr, &previewTex))) return;
            device->CreateShaderResourceView(previewTex, nullptr, &previewSrv);
            previewSize = rgba.size();
        }
        D3D11_MAPPED_SUBRESOURCE m;
        if (SUCCEEDED(ctx->Map(previewTex, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
            for (int y = 0; y < rgba.rows; ++y)
                std::memcpy(static_cast<uchar*>(m.pData) + static_cast<std::size_t>(y) * m.RowPitch, rgba.ptr(y),
                            static_cast<std::size_t>(rgba.cols) * 4);
            ctx->Unmap(previewTex, 0);
        }
    }
};

D3D g_d3d;
ec::AppConfig* g_cfgForHotkey = nullptr;
bool g_cfgDirty = false;

LRESULT CALLBACK panelProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) return 1;
    switch (msg) {
        case WM_SIZE:
            if (wp != SIZE_MINIMIZED) {
                g_d3d.resizeW = LOWORD(lp);
                g_d3d.resizeH = HIWORD(lp);
            }
            return 0;
        case WM_HOTKEY:
            if (wp == kHotkeyToggle && g_cfgForHotkey != nullptr) {
                g_cfgForHotkey->pipeline.gaze.enabled = !g_cfgForHotkey->pipeline.gaze.enabled;
                g_cfgDirty = true;
            }
            return 0;
        case WM_SYSCOMMAND:
            if ((wp & 0xfff0) == SC_KEYMENU) return 0;
            break;
        case WM_DESTROY: PostQuitMessage(0); return 0;
        default: break;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

// ------------------------------------------------------------------- style --
void applyStyle(float scale) {
    ImGuiStyle& s = ImGui::GetStyle();
    ImGui::StyleColorsDark();
    s.WindowRounding = 0;
    s.ChildRounding = 8;
    s.FrameRounding = 6;
    s.GrabRounding = 6;
    s.PopupRounding = 6;
    s.TabRounding = 6;
    s.ScrollbarRounding = 8;
    s.FramePadding = ImVec2(10, 6);
    s.ItemSpacing = ImVec2(10, 8);
    s.WindowPadding = ImVec2(14, 12);
    s.GrabMinSize = 12;
    ImVec4* c = s.Colors;
    const ImVec4 bg(0.075f, 0.082f, 0.098f, 1.0f), panel(0.11f, 0.12f, 0.145f, 1.0f), frame(0.16f, 0.175f, 0.21f, 1.0f);
    const ImVec4 accent(0.20f, 0.72f, 0.62f, 1.0f), accentHi(0.30f, 0.82f, 0.72f, 1.0f);
    c[ImGuiCol_WindowBg] = bg;
    c[ImGuiCol_ChildBg] = panel;
    c[ImGuiCol_PopupBg] = panel;
    c[ImGuiCol_Border] = ImVec4(0.22f, 0.24f, 0.28f, 1.0f);
    c[ImGuiCol_FrameBg] = frame;
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.20f, 0.22f, 0.27f, 1.0f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.23f, 0.26f, 0.31f, 1.0f);
    c[ImGuiCol_Header] = ImVec4(0.16f, 0.18f, 0.22f, 1.0f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.20f, 0.23f, 0.28f, 1.0f);
    c[ImGuiCol_HeaderActive] = ImVec4(0.22f, 0.26f, 0.31f, 1.0f);
    c[ImGuiCol_Button] = ImVec4(0.18f, 0.20f, 0.25f, 1.0f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.23f, 0.26f, 0.32f, 1.0f);
    c[ImGuiCol_ButtonActive] = accent;
    c[ImGuiCol_CheckMark] = accentHi;
    c[ImGuiCol_SliderGrab] = accent;
    c[ImGuiCol_SliderGrabActive] = accentHi;
    c[ImGuiCol_PlotLines] = accent;
    c[ImGuiCol_PlotHistogram] = accent;
    c[ImGuiCol_Separator] = ImVec4(0.22f, 0.24f, 0.28f, 1.0f);
    c[ImGuiCol_Text] = ImVec4(0.92f, 0.93f, 0.95f, 1.0f);
    c[ImGuiCol_TextDisabled] = ImVec4(0.55f, 0.58f, 0.63f, 1.0f);
    s.ScaleAllSizes(scale);
    s.FontScaleDpi = scale;
}

// Pill-shaped status label.
void chip(const char* text, ImU32 color) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 pad(10, 3);
    const ImVec2 ts = ImGui::CalcTextSize(text);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const ImVec2 size(ts.x + pad.x * 2, ts.y + pad.y * 2);
    dl->AddRectFilled(p, ImVec2(p.x + size.x, p.y + size.y), color, size.y * 0.5f);
    dl->AddText(ImVec2(p.x + pad.x, p.y + pad.y), IM_COL32(15, 18, 22, 255), text);
    ImGui::Dummy(size);
}

// iOS-like toggle switch.
bool toggle(const char* label, bool* v) {
    ImGui::PushID(label);
    const float h = ImGui::GetFrameHeight() * 0.8f, w = h * 1.9f;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton("##t", ImVec2(w, h));
    if (clicked) *v = !*v;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), *v ? IM_COL32(51, 184, 158, 255) : IM_COL32(70, 76, 88, 255), h * 0.5f);
    const float r = h * 0.5f - 2.0f;
    dl->AddCircleFilled(ImVec2(*v ? p.x + w - r - 2 : p.x + r + 2, p.y + h * 0.5f), r, IM_COL32(245, 247, 250, 255));
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    ImGui::PopID();
    return clicked;
}

void helpMarker(const char* text) {
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    if (ImGui::BeginItemTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28.0f);
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

bool section(const char* title, bool open = true) {
    ImGui::Spacing();
    return ImGui::CollapsingHeader(title, open ? ImGuiTreeNodeFlags_DefaultOpen : 0);
}

}  // namespace

// --------------------------------------------------------------------- main --
int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const auto exeDir = ec::executableDir();
    _wfreopen((exeDir / L"eyecontact.log").c_str(), L"w", stderr);

    try {
        (void)ec::requireModel();
        (void)ec::requireCascade();
    } catch (const std::exception& e) {
        MessageBoxA(nullptr, e.what(), "EyeContactCPP", MB_ICONERROR);
        return 1;
    }

    const auto configPath = exeDir / L"settings.ini";
    ec::AppConfig cfg;
    cfg.load(configPath);
    g_cfgForHotkey = &cfg;
    const std::vector<std::string> cameras = listCameras();

    // Windows.
    CleanWindow clean;
    clean.create(inst);
    WNDCLASSEXW wc{sizeof(wc)};
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = panelProc;
    wc.hInstance = inst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hIcon = LoadIcon(nullptr, IDI_APPLICATION);
    wc.lpszClassName = L"EyeContactPanel";
    RegisterClassExW(&wc);
    const float scale = ImGui_ImplWin32_GetDpiScaleForMonitor(MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY));
    HWND panel = CreateWindowExW(0, wc.lpszClassName, kPanelTitle, WS_OVERLAPPEDWINDOW, 120, 80, static_cast<int>(1240 * scale),
                                 static_cast<int>(800 * scale), nullptr, nullptr, inst, nullptr);
    const BOOL dark = TRUE;
    DwmSetWindowAttribute(panel, 20 /*DWMWA_USE_IMMERSIVE_DARK_MODE*/, &dark, sizeof(dark));
    if (!g_d3d.create(panel)) {
        MessageBoxA(nullptr, "No se pudo inicializar Direct3D 11.", "EyeContactCPP", MB_ICONERROR);
        return 1;
    }
    ShowWindow(panel, SW_SHOWDEFAULT);
    UpdateWindow(panel);
    clean.show(cfg.showCleanWindow);
    RegisterHotKey(panel, kHotkeyToggle, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'E');

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr;
    ImFont* fontBody = nullptr;
    ImFont* fontBold = nullptr;
    if (GetFileAttributesW(L"C:\\Windows\\Fonts\\segoeui.ttf") != INVALID_FILE_ATTRIBUTES)
        fontBody = io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\segoeui.ttf", 17.0f);
    if (GetFileAttributesW(L"C:\\Windows\\Fonts\\segoeuib.ttf") != INVALID_FILE_ATTRIBUTES)
        fontBold = io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\segoeuib.ttf", 17.0f);
    if (fontBody == nullptr) fontBody = io.Fonts->AddFontDefault();
    if (fontBold == nullptr) fontBold = fontBody;
    applyStyle(scale);
    ImGui_ImplWin32_Init(panel);
    ImGui_ImplDX11_Init(g_d3d.device, g_d3d.ctx);

    Worker worker(cfg);
    worker.start();

    cv::Mat output, input, preview, rgba;
    ec::PipelineDebug dbg;
    WorkerStats stats;
    std::uint64_t seq = 0;
    std::deque<float> msHistory, fpsHistory;
    bool showOriginal = false;
    ec::AppConfig lastSent = cfg;
    auto lastSave = std::chrono::steady_clock::now();
    bool done = false;

    while (!done) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) done = true;
        }
        if (done) break;

        // ---- results from the worker ----
        worker.setWantInput(showOriginal);
        worker.setWantGlare(cfg.debugOverlay && cfg.overlay.glare);
        if (worker.fetch(seq, output, input, dbg, stats)) {
            if (clean.visible()) clean.present(output);
            const cv::Mat& src = (showOriginal && !input.empty()) ? input : output;
            const int pw = 960, ph = std::max(1, pw * src.rows / std::max(1, src.cols));
            cv::resize(src, preview, cv::Size(pw, ph), 0, 0, cv::INTER_AREA);
            if (cfg.debugOverlay && cfg.overlay.glare && !dbg.glareMask.empty()) {
                cv::Mat m;
                cv::resize(dbg.glareMask, m, preview.size(), 0, 0, cv::INTER_NEAREST);
                preview.setTo(cv::Scalar(60, 60, 255), m);
            }
            cv::cvtColor(preview, rgba, cv::COLOR_BGR2RGBA);
            g_d3d.uploadPreview(rgba);
            msHistory.push_back(static_cast<float>(stats.processMs));
            fpsHistory.push_back(static_cast<float>(stats.captureFps));
            while (msHistory.size() > 180) msHistory.pop_front();
            while (fpsHistory.size() > 180) fpsHistory.pop_front();
        }
        std::array<cv::Point2f, 2> newCal;
        if (worker.takeCalibration(newCal)) {
            cfg.calibration = newCal;
            cfg.calibrated = true;
            g_cfgDirty = true;
        }

        if (IsIconic(panel)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }
        if (g_d3d.resizeW != 0 && g_d3d.resizeH != 0) {
            g_d3d.releaseRtv();
            g_d3d.swap->ResizeBuffers(0, g_d3d.resizeW, g_d3d.resizeH, DXGI_FORMAT_UNKNOWN, 0);
            g_d3d.resizeW = g_d3d.resizeH = 0;
            g_d3d.createRtv();
        }

        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();

        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->WorkPos);
        ImGui::SetNextWindowSize(vp->WorkSize);
        ImGui::Begin("##root", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoBringToFrontOnFocus);
        auto& g = cfg.pipeline.gaze;
        auto& dg = cfg.pipeline.deglare;

        // ---- header ----
        ImGui::PushFont(fontBold, 22.0f);
        ImGui::TextUnformatted("EyeContact");
        ImGui::PopFont();
        ImGui::SameLine();
        ImGui::TextDisabled("corrección de mirada en tiempo real");
        ImGui::SameLine(ImGui::GetContentRegionMax().x - 520.0f * scale);
        {
            char buf[96];
            chip(g.enabled ? "EFECTO ACTIVO" : "EFECTO APAGADO", g.enabled ? IM_COL32(51, 184, 158, 255) : IM_COL32(200, 120, 80, 255));
            ImGui::SameLine();
            chip(dbg.tracking ? "ROSTRO DETECTADO" : "SIN ROSTRO", dbg.tracking ? IM_COL32(120, 190, 250, 255) : IM_COL32(230, 180, 80, 255));
            ImGui::SameLine();
            std::snprintf(buf, sizeof(buf), "%.0f FPS", stats.captureFps);
            chip(buf, IM_COL32(200, 205, 215, 255));
            ImGui::SameLine();
            std::snprintf(buf, sizeof(buf), "%s", stats.provider.empty() ? "..." : stats.provider.c_str());
            chip(buf, IM_COL32(190, 160, 240, 255));
        }
        if (!stats.status.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.75f, 0.35f, 1.0f));
            ImGui::TextWrapped("%s", stats.status.c_str());
            ImGui::PopStyleColor();
        }
        ImGui::Spacing();

        // ---- left: controls ----
        const float leftW = 400.0f * scale;
        ImGui::BeginChild("controls", ImVec2(leftW, 0), ImGuiChildFlags_Borders);
        if (section("Efecto")) {
            if (toggle("Contacto visual  (Ctrl+Alt+E)", &g.enabled)) g_cfgDirty = true;
            const char* modes[] = {"Automático (recomendado)", "Natural: solo deformar", "Fijo: re-dibujar el iris"};
            int mode = static_cast<int>(g.mode);
            ImGui::SetNextItemWidth(-1);
            if (ImGui::Combo("##mode", &mode, modes, 3)) g.mode = static_cast<ec::GazeMode>(mode);
            helpMarker("Automático: deforma el ojo cuando la desviación es pequeña (más natural) y redibuja su propio iris centrado "
                       "cuando mira lejos (izquierda, derecha, arriba o abajo).");
            float pct = g.intensity * 100.0f;
            ImGui::SetNextItemWidth(-1);
            if (ImGui::SliderFloat("##int", &pct, 0, 100, "Intensidad %.0f%%")) g.intensity = pct / 100.0f;
        }
        if (section("Mirada")) {
            const bool calibrating = dbg.gaze.calibrationFramesLeft > 0;
            if (calibrating) {
                ImGui::ProgressBar(1.0f - dbg.gaze.calibrationFramesLeft / 15.0f, ImVec2(-1, 0), "Mire a la cámara...");
            } else if (ImGui::Button("Calibrar (mire a la cámara y haga clic)", ImVec2(-1, 0))) {
                worker.requestCalibration();
            }
            ImGui::TextDisabled(cfg.calibrated ? "Calibrado para su rostro y su cámara." : "Sin calibrar (funciona igual; calibrar mejora la precisión).");
            if (cfg.calibrated) {
                ImGui::SameLine();
                if (ImGui::SmallButton("Borrar")) {
                    worker.requestClearCalibration();
                    cfg.calibrated = false;
                    cfg.calibration = {cv::Point2f(0, 0), cv::Point2f(0, 0)};
                    g_cfgDirty = true;
                }
            }
            ImGui::Checkbox("Red neuronal (más natural)", &g.neural);
            helpMarker("Usa una red neuronal que mueve su ojo real (iris, párpados y pestañas) hacia la cámara. "
                       "Si se desactiva, se usa el redibujado geométrico.");
            ImGui::Checkbox("Compensar giro de cabeza", &g.headPoseCompensation);
            helpMarker("Usa la orientación 3D de la cabeza para calcular dónde debe estar el iris para mirar a la cámara aunque "
                       "tenga el rostro girado.");
            float ox = g.userOffset.x * 100.0f, oy = g.userOffset.y * 100.0f;
            ImGui::SetNextItemWidth(-1);
            if (ImGui::SliderFloat("##ox", &ox, -15, 15, "Ajuste horizontal %.1f")) g.userOffset.x = ox / 100.0f;
            ImGui::SetNextItemWidth(-1);
            if (ImGui::SliderFloat("##oy", &oy, -15, 15, "Ajuste vertical %.1f")) g.userOffset.y = oy / 100.0f;
            ImGui::Checkbox("Brillo natural en el iris", &g.catchlight);
            ImGui::SameLine();
            if (ImGui::SmallButton("Reaprender iris")) worker.requestRelearnIris();
            helpMarker("La aplicación aprende cómo es su iris mientras mira de frente. Si la luz cambia mucho, vuelva a aprenderlo.");
        }
        if (section("Gafas y reflejos")) {
            const char* levels[] = {"Desactivado", "Solo dentro del ojo", "Toda la lente (recomendado)"};
            int level = static_cast<int>(dg.level);
            ImGui::SetNextItemWidth(-1);
            if (ImGui::Combo("##dg", &level, levels, 3)) dg.level = static_cast<ec::DeglareLevel>(level);
            float st = dg.strength * 100.0f, se = dg.sensitivity * 100.0f;
            ImGui::SetNextItemWidth(-1);
            if (ImGui::SliderFloat("##dgs", &st, 0, 100, "Fuerza %.0f%%")) dg.strength = st / 100.0f;
            ImGui::SetNextItemWidth(-1);
            if (ImGui::SliderFloat("##dgse", &se, 0, 100, "Sensibilidad %.0f%%")) dg.sensitivity = se / 100.0f;
            ImGui::BeginDisabled(dg.level != ec::DeglareLevel::Lens);
            ImGui::Checkbox("Quitar reflejos de color (pantalla)", &dg.tint);
            ImGui::EndDisabled();
            helpMarker("Elimina el reflejo azulado o verdoso que la pantalla deja en el antirreflejo de las lentes.");
            ImGui::TextDisabled("Píxeles de reflejo corregidos: %d", dbg.glarePixels);
            helpMarker("Quita los brillos puntuales de las lentes (lámparas, ventanas, pantalla). Un reflejo blanco que cubre toda "
                       "la lente no se puede recuperar: baje el brillo de la pantalla o incline un poco las gafas.");
        }
        if (section("Estabilidad y parpadeo")) {
            ImGui::SetNextItemWidth(-1);
            ImGui::SliderInt("##sm", &cfg.pipeline.smoothing, 0, 100, "Suavizado %d (estable <-> rápido)");
            float ear = g.earThreshold;
            ImGui::SetNextItemWidth(-1);
            if (ImGui::SliderFloat("##ear", &ear, 0.10f, 0.30f, "Umbral de parpadeo %.2f")) g.earThreshold = ear;
            char eb[64];
            std::snprintf(eb, sizeof(eb), "Apertura actual %.2f", dbg.gaze.minEar);
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, dbg.gaze.minEar < g.earThreshold ? ImVec4(0.9f, 0.5f, 0.3f, 1) : ImVec4(0.2f, 0.72f, 0.62f, 1));
            ImGui::ProgressBar(std::clamp(dbg.gaze.minEar / 0.45f, 0.0f, 1.0f), ImVec2(-1, 0), eb);
            ImGui::PopStyleColor();
        }
        if (section("Cámara y rendimiento", false)) {
            int cam = cfg.cameraIndex;
            const std::string camLabel = cam < static_cast<int>(cameras.size()) ? cameras[cam] : "Cámara " + std::to_string(cam);
            ImGui::SetNextItemWidth(-1);
            if (ImGui::BeginCombo("##cam", camLabel.c_str())) {
                const int n = std::max<int>(1, static_cast<int>(cameras.size()));
                for (int i = 0; i < n; ++i) {
                    const std::string name = i < static_cast<int>(cameras.size()) ? cameras[i] : "Cámara 0";
                    if (ImGui::Selectable(name.c_str(), i == cam)) cfg.cameraIndex = i;
                }
                ImGui::EndCombo();
            }
            const char* res[] = {"1280 x 720 (recomendado)", "1920 x 1080", "640 x 480"};
            ImGui::SetNextItemWidth(-1);
            ImGui::Combo("##res", &cfg.resolution, res, 3);
            const char* devs[] = {"Motor: automático", "Motor: GPU (DirectML)", "Motor: CPU"};
            int dev = static_cast<int>(cfg.device);
            ImGui::SetNextItemWidth(-1);
            if (ImGui::Combo("##dev", &dev, devs, 3)) cfg.device = static_cast<ec::InferenceDevice>(dev);
            if (stats.benchCpu > 0)
                ImGui::TextDisabled("Medido al iniciar: GPU %.1f ms, CPU %.1f ms", stats.benchGpu, stats.benchCpu);
            bool showClean = clean.visible();
            if (ImGui::Checkbox("Mostrar ventana para OBS", &showClean)) {
                clean.show(showClean);
                cfg.showCleanWindow = showClean;
            }
        }
        if (section("Depuración", false)) {
            ImGui::Checkbox("Mostrar superposición en la vista previa", &cfg.debugOverlay);
            ImGui::BeginDisabled(!cfg.debugOverlay);
            ImGui::Checkbox("Iris", &cfg.overlay.iris);
            ImGui::SameLine();
            ImGui::Checkbox("Párpados", &cfg.overlay.eyelids);
            ImGui::SameLine();
            ImGui::Checkbox("Objetivo", &cfg.overlay.target);
            ImGui::Checkbox("Reflejos", &cfg.overlay.glare);
            ImGui::SameLine();
            ImGui::Checkbox("Malla completa", &cfg.overlay.mesh);
            ImGui::EndDisabled();
            ImGui::TextDisabled("La ventana de OBS nunca muestra superposiciones.");
        }
        if (section("Diagnóstico de mirada", false)) {
            const auto& e0 = dbg.gaze.eyes[0];
            const auto& e1 = dbg.gaze.eyes[1];
            const bool anyCorr = e0.correctionApplied || e1.correctionApplied;
            ImGui::Text("Ojo derecho:  det=(%.1f,%.1f) tgt=(%.1f,%.1f) off_apl=(%.1f,%.1f)",
                        e0.irisCenterDetected.x, e0.irisCenterDetected.y,
                        e0.irisCenterTarget.x, e0.irisCenterTarget.y,
                        e0.offsetApplied.x, e0.offsetApplied.y);
            ImGui::Text("Ojo izquierdo: det=(%.1f,%.1f) tgt=(%.1f,%.1f) off_apl=(%.1f,%.1f)",
                        e1.irisCenterDetected.x, e1.irisCenterDetected.y,
                        e1.irisCenterTarget.x, e1.irisCenterTarget.y,
                        e1.offsetApplied.x, e1.offsetApplied.y);
            ImGui::Text("intensity=%.2f  earGate=%.2f  yaw=%.2f  pitch=%.2f  corr_aplicada=%s",
                        dbg.gaze.strength, dbg.gaze.blinkFactor,
                        dbg.gaze.headPoseYaw, dbg.gaze.headPosePitch,
                        anyCorr ? "SÍ" : "no");
            ImGui::TextDisabled("Solo se muestra en el panel. La ventana limpia para OBS no lleva HUD.");
        }
        ImGui::EndChild();

        // ---- right: preview + metrics ----
        ImGui::SameLine();
        ImGui::BeginChild("right", ImVec2(0, 0), ImGuiChildFlags_None);
        const float metricsH = 150.0f * scale;
        ImGui::BeginChild("preview", ImVec2(0, -metricsH), ImGuiChildFlags_Borders);
        if (g_d3d.previewSrv != nullptr && g_d3d.previewSize.width > 0) {
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const float aspect = static_cast<float>(g_d3d.previewSize.width) / static_cast<float>(g_d3d.previewSize.height);
            ImVec2 size(avail.x, avail.x / aspect);
            if (size.y > avail.y - 34.0f * scale) size = ImVec2((avail.y - 34.0f * scale) * aspect, avail.y - 34.0f * scale);
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (avail.x - size.x) * 0.5f);
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            ImGui::Image(static_cast<ImTextureID>(reinterpret_cast<intptr_t>(g_d3d.previewSrv)), size);
            if (cfg.debugOverlay && dbg.tracking && !output.empty()) {
                ImDrawList* dl = ImGui::GetWindowDrawList();
                const float sx = size.x / static_cast<float>(output.cols), sy = size.y / static_cast<float>(output.rows);
                auto P = [&](cv::Point2f p) { return ImVec2(origin.x + p.x * sx, origin.y + p.y * sy); };
                if (cfg.overlay.mesh)
                    for (const auto& p : dbg.landmarks) dl->AddCircleFilled(P({p.x, p.y}), 1.2f, IM_COL32(255, 255, 255, 110));
                for (const auto& e : dbg.gaze.eyes) {
                    if (!e.valid) continue;
                    if (cfg.overlay.eyelids && e.contour.size() >= 3) {
                        std::vector<ImVec2> pts;
                        for (const auto& p : e.contour) pts.push_back(P(p));
                        dl->AddPolyline(pts.data(), static_cast<int>(pts.size()), IM_COL32(255, 200, 60, 230), ImDrawFlags_Closed, 1.5f);
                    }
                    if (cfg.overlay.iris)
                        dl->AddCircle(P(e.irisCenter), e.irisRadius * sx, IM_COL32(80, 255, 120, 230), 0, 1.5f);
                    if (cfg.overlay.target) {
                        dl->AddCircleFilled(P(e.target), 3.0f, IM_COL32(255, 70, 70, 255));
                        dl->AddLine(P(e.irisCenter), P(e.renderedCenter), IM_COL32(80, 220, 255, 255), 2.0f);
                    }
                }
            }
            ImGui::Spacing();
            ImGui::Button(showOriginal ? "Mostrando ORIGINAL (soltar)" : "Mantener para ver el original", ImVec2(-1, 0));
            showOriginal = ImGui::IsItemActive();
        } else {
            ImGui::TextDisabled("Esperando la cámara...");
        }
        ImGui::EndChild();

        ImGui::BeginChild("metrics", ImVec2(0, 0), ImGuiChildFlags_Borders);
        if (ImGui::BeginTable("m", 2, ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableNextColumn();
            std::vector<float> ms(msHistory.begin(), msHistory.end());
            char overlay[96];
            std::snprintf(overlay, sizeof(overlay), "proceso %.1f ms (modelo %.1f / reflejos %.1f / mirada %.1f)", stats.processMs,
                          dbg.inferMs, dbg.deglareMs, dbg.gazeMs);
            ImGui::PlotLines("##ms", ms.empty() ? nullptr : ms.data(), static_cast<int>(ms.size()), 0, overlay, 0.0f, 50.0f,
                             ImVec2(-1, 90.0f * scale));
            ImGui::TableNextColumn();
            const auto& eL = dbg.gaze.eyes[0];
            const auto& eR = dbg.gaze.eyes[1];
            ImGui::Text("Cámara: %d x %d a %.0f FPS", stats.frameSize.width, stats.frameSize.height, stats.captureFps);
            ImGui::Text("Desvío de la mirada: %.0f%% / %.0f%%", eL.deviation * 100.0f, eR.deviation * 100.0f);
            ImGui::Text("Modo: %s   Fuerza %.0f%%", dbg.gaze.rerenderBlend > 0.5f ? "redibujo del iris" : "deformación",
                        dbg.gaze.strength * 100.0f);
            ImGui::Text("Plantilla del iris: %.0f%% / %.0f%%", eL.templateCoverage * 100.0f, eR.templateCoverage * 100.0f);
            ImGui::TextDisabled("En OBS: Fuente > Captura de ventana > \"Camara Limpia - OBS\"");
            ImGui::EndTable();
        }
        ImGui::EndChild();
        ImGui::EndChild();
        ImGui::End();

        // Push changed settings to the worker.
        if (cfg.uiSettingsDiffer(lastSent) && !cfg.workerSettingsDiffer(lastSent) && !g_cfgDirty) {
            lastSent = cfg;  // panel-only change: just schedule a save
            lastSave = std::chrono::steady_clock::now() - std::chrono::seconds(10);
        } else if (cfg.workerSettingsDiffer(lastSent) || g_cfgDirty) {
            worker.setConfig(cfg);
            lastSent = cfg;
            g_cfgDirty = false;
            lastSave = std::chrono::steady_clock::now() - std::chrono::seconds(10);
        }
        if (std::chrono::steady_clock::now() - lastSave > std::chrono::seconds(3) &&
            std::chrono::steady_clock::now() - lastSave < std::chrono::seconds(30)) {
            cfg.save(configPath);
            lastSave = std::chrono::steady_clock::now() - std::chrono::seconds(60);
        }

        ImGui::Render();
        const float clearColor[4] = {0.075f, 0.082f, 0.098f, 1.0f};
        g_d3d.ctx->OMSetRenderTargets(1, &g_d3d.rtv, nullptr);
        g_d3d.ctx->ClearRenderTargetView(g_d3d.rtv, clearColor);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
        g_d3d.swap->Present(1, 0);
    }

    cfg.showCleanWindow = clean.visible();
    cfg.save(configPath);
    worker.stop();
    UnregisterHotKey(panel, kHotkeyToggle);
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    g_d3d.destroy();
    DestroyWindow(clean.hwnd());
    CoUninitialize();
    return 0;
}
