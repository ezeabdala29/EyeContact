// -----------------------------------------------------------------------------
//  EyeContactCLI - offline processing for evaluation and regression tests.
//
//  EyeContactCLI --input in.avi --output out.avi [options]
//  EyeContactCLI --input face.png --output out.png [--repeat 30] [options]
//
//  Options:
//    --device gpu|cpu|auto     inference device (default gpu = DirectML)
//    --cpu                     same as --device cpu
//    --mode auto|warp|rerender gaze renderer (default auto)
//    --intensity <0..1>        correction strength (default 1)
//    --deglare off|eyes|lens   glasses reflection removal (default lens)
//    --no-headpose             disable head-pose target compensation
//    --no-neural               geometric correction only (no neural redirection)
//    --csv <file>              per-frame metrics
//    --max-frames <n>          stop after n frames
//    --repeat <n>              image input: frames to run before saving (default 30)
//    --side-by-side            write input | output side by side
//    --disable                 run the pipeline with correction disabled
//    --settings <ini>          use the app's settings.ini (all options and the
//                              saved calibration), exactly as in live use
//
//  EyeContactCLI --record-camera <index> --seconds <s> --output raw.avi
//    records unprocessed camera frames (lossless FFV1 when available) for
//    offline diagnosis; a countdown and prompts are printed to the console.
//
//  EyeContactCLI --record-guided <index> --output session.avi
//    guided real-world session: a window shows the camera and tells the user
//    where to look (camera, left, right, up, down, diagonals, free) for each
//    of three light levels (bright, medium, dark); SPACE starts each level.
//    Writes session_bright.avi, session_medium.avi, session_dark.avi.
// -----------------------------------------------------------------------------
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "app/Config.hpp"
#include "core/Pipeline.hpp"
#include "core/Resources.hpp"

namespace {

struct Args {
    std::string input, output, csv;
    ec::InferenceDevice device = ec::InferenceDevice::DirectML;
    bool sideBySide = false;
    int maxFrames = -1, repeat = 30;
    ec::PipelineSettings settings;
    bool calibrated = false;
    std::array<cv::Point2f, 2> calibration{};
};

[[noreturn]] void usage() {
    std::cerr << "usage: EyeContactCLI --input <video|image> --output <file> [--device gpu|cpu|auto] [--mode auto|warp|rerender]\n"
                 "       [--intensity f] [--deglare off|eyes|lens] [--no-headpose] [--no-neural] [--csv file] [--max-frames n]\n"
                 "       [--repeat n] [--side-by-side] [--disable] [--settings settings.ini]\n";
    std::exit(2);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) usage();
            return argv[++i];
        };
        if (k == "--input") a.input = next();
        else if (k == "--output") a.output = next();
        else if (k == "--csv") a.csv = next();
        else if (k == "--cpu") a.device = ec::InferenceDevice::CPU;
        else if (k == "--device") {
            const std::string d = next();
            a.device = d == "cpu" ? ec::InferenceDevice::CPU : d == "auto" ? ec::InferenceDevice::Auto : ec::InferenceDevice::DirectML;
        }
        else if (k == "--side-by-side") a.sideBySide = true;
        else if (k == "--disable") a.settings.gaze.enabled = false;
        else if (k == "--settings") {
            ec::AppConfig cfg;
            cfg.load(next());
            a.settings = cfg.pipeline;
            a.calibrated = cfg.calibrated;
            a.calibration = cfg.calibration;
        }
        else if (k == "--no-headpose") a.settings.gaze.headPoseCompensation = false;
        else if (k == "--no-neural") a.settings.gaze.neural = false;
        else if (k == "--max-frames") a.maxFrames = std::stoi(next());
        else if (k == "--repeat") a.repeat = std::max(1, std::stoi(next()));
        else if (k == "--intensity") a.settings.gaze.intensity = std::stof(next());
        else if (k == "--mode") {
            const std::string m = next();
            a.settings.gaze.mode = m == "warp" ? ec::GazeMode::Warp : m == "rerender" ? ec::GazeMode::Rerender : ec::GazeMode::Auto;
        } else if (k == "--deglare") {
            const std::string m = next();
            a.settings.deglare.level = m == "off" ? ec::DeglareLevel::Off : m == "eyes" ? ec::DeglareLevel::Eyes : ec::DeglareLevel::Lens;
        } else usage();
    }
    if (a.input.empty() || a.output.empty()) usage();
    return a;
}

bool isImage(const std::string& path) {
    std::string ext = std::filesystem::path(path).extension().string();
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp";
}

void writeCsvRow(std::ofstream& csv, int frame, const ec::PipelineDebug& d) {
    if (!csv) return;
    csv << frame << ',' << (d.tracking ? 1 : 0) << ',' << d.inferMs << ',' << d.deglareMs << ',' << d.gazeMs << ','
        << d.totalMs << ',' << d.gaze.minEar << ',' << d.gaze.strength << ',' << d.gaze.rerenderBlend << ',' << d.glarePixels;
    for (const auto& e : d.gaze.eyes)
        csv << ',' << e.deviation << ',' << e.irisCenter.x << ',' << e.irisCenter.y << ',' << e.target.x << ',' << e.target.y << ','
            << e.renderedCenter.x << ',' << e.renderedCenter.y << ',' << e.irisRadius << ',' << e.templateCoverage;
    csv << '\n';
}

}  // namespace

int recordCamera(int index, double seconds, const std::string& output) {
    cv::VideoCapture cap;
    for (const int api : {cv::CAP_DSHOW, cv::CAP_MSMF}) {
        if (!cap.open(index, api)) continue;
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
        cap.set(cv::CAP_PROP_FPS, 30);
        cv::Mat probe;
        if (cap.read(probe) && !probe.empty()) break;
        cap.release();
    }
    if (!cap.isOpened()) {
        std::cerr << "[ERROR] cannot open camera " << index << " (is another application using it?)\n";
        return 1;
    }
    cv::Mat frame;
    for (int i = 0; i < 15; ++i) cap.read(frame);  // let exposure settle
    const cv::Size size = frame.size();
    cv::VideoWriter writer(output, cv::CAP_FFMPEG, cv::VideoWriter::fourcc('F', 'F', 'V', '1'), 30.0, size);
    if (!writer.isOpened()) {
        writer.open(output, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0, size);
        writer.set(cv::VIDEOWRITER_PROP_QUALITY, 100);
    }
    if (!writer.isOpened()) {
        std::cerr << "[ERROR] cannot create " << output << "\n";
        return 1;
    }
    const char* prompts[] = {"look at the CAMERA", "look at the SCREEN (centre)", "look LEFT", "look RIGHT",
                             "look UP",          "look DOWN (keyboard)",        "read some text on the screen", "free movement"};
    const int nPrompts = static_cast<int>(sizeof(prompts) / sizeof(prompts[0]));
    const auto t0 = std::chrono::steady_clock::now();
    int frames = 0, lastPrompt = -1;
    for (;;) {
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (t >= seconds) break;
        const int prompt = std::min(nPrompts - 1, static_cast<int>(t / (seconds / nPrompts)));
        if (prompt != lastPrompt) {
            std::cerr << "[REC " << static_cast<int>(t) << "s] " << prompts[prompt] << "\n";
            lastPrompt = prompt;
        }
        if (!cap.read(frame) || frame.empty()) break;
        writer.write(frame);
        ++frames;
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "[INFO] recorded " << frames << " frames " << size.width << "x" << size.height << " at "
              << frames / std::max(elapsed, 1e-3) << " fps -> " << output << "\n";
    return 0;
}

bool openCamera(cv::VideoCapture& cap, int index) {
    for (const int api : {cv::CAP_DSHOW, cv::CAP_MSMF}) {
        if (!cap.open(index, api)) continue;
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
        cap.set(cv::CAP_PROP_FPS, 30);
        cv::Mat probe;
        if (cap.read(probe) && !probe.empty()) return true;
        cap.release();
    }
    return false;
}

// Big centred banner over a (mirrored, display-only) preview.
void banner(cv::Mat& img, const std::string& top, const std::string& bottom, const cv::Scalar& colour) {
    const int font = cv::FONT_HERSHEY_DUPLEX;
    auto line = [&](const std::string& text, double scale, int y) {
        int base = 0;
        const cv::Size sz = cv::getTextSize(text, font, scale, 3, &base);
        const cv::Point org((img.cols - sz.width) / 2, y);
        cv::rectangle(img, org + cv::Point(-12, -sz.height - 12), org + cv::Point(sz.width + 12, base + 12), cv::Scalar::all(0), cv::FILLED);
        cv::putText(img, text, org, font, scale, colour, 3, cv::LINE_AA);
    };
    line(top, 1.6, img.rows / 2);
    if (!bottom.empty()) line(bottom, 0.9, img.rows / 2 + 80);
}

int recordGuided(int index, const std::string& output) {
    cv::VideoCapture cap;
    if (!openCamera(cap, index)) {
        std::cerr << "[ERROR] cannot open camera " << index << " (close EyeContactCPP or any app using it)\n";
        return 1;
    }
    const std::filesystem::path out(output);
    const std::string window = "Grabacion guiada - EyeContactCPP";
    cv::namedWindow(window, cv::WINDOW_AUTOSIZE);
    struct Level { const char* tag; const char* title; const char* hint; };
    const Level levels[] = {{"bright", "LUZ NORMAL", "Encienda todas las luces"},
                            {"medium", "LUZ MEDIA", "Apague la luz principal, deje una lampara o la pantalla"},
                            {"dark", "POCA LUZ", "Deje solo la luz de la pantalla"}};
    // Arrow direction is the user's own (preview is mirrored like a mirror).
    const char* prompts[] = {"Mire la CAMARA", "Mire a la IZQUIERDA", "Mire a la DERECHA", "Mire ARRIBA", "Mire ABAJO",
                             "Mire ARRIBA a la izquierda", "Mire ABAJO a la derecha", "Mire la CAMARA",
                             "Mire a la izquierda, derecha, arriba y abajo", "Mueva la cabeza y mire libremente"};
    constexpr double kPerPrompt = 3.5;
    const int nPrompts = static_cast<int>(sizeof(prompts) / sizeof(prompts[0]));
    cv::Mat frame, view;
    for (const Level& lv : levels) {
        // Wait for SPACE (ESC aborts) with a live preview.
        for (;;) {
            if (!cap.read(frame) || frame.empty()) return 1;
            cv::flip(frame, view, 1);
            banner(view, lv.title, std::string(lv.hint) + " y presione ESPACIO", cv::Scalar(0, 220, 255));
            cv::imshow(window, view);
            const int k = cv::waitKey(1);
            if (k == 27) return 2;
            if (k == ' ') break;
        }
        const auto file = out.parent_path() / (out.stem().string() + "_" + lv.tag + out.extension().string());
        cv::VideoWriter writer(file.string(), cv::CAP_FFMPEG, cv::VideoWriter::fourcc('F', 'F', 'V', '1'), 30.0, frame.size());
        if (!writer.isOpened()) writer.open(file.string(), cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0, frame.size());
        if (!writer.isOpened()) {
            std::cerr << "[ERROR] cannot create " << file.string() << "\n";
            return 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        int frames = 0;
        for (;;) {
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (t >= kPerPrompt * nPrompts) break;
            if (!cap.read(frame) || frame.empty()) break;
            writer.write(frame);
            ++frames;
            const int pi = std::min(nPrompts - 1, static_cast<int>(t / kPerPrompt));
            cv::flip(frame, view, 1);
            const int left = static_cast<int>(kPerPrompt * (pi + 1) - t) + 1;
            banner(view, prompts[pi], std::string(lv.title) + "  -  " + std::to_string(pi + 1) + "/" + std::to_string(nPrompts) +
                                          "  (" + std::to_string(left) + " s)", cv::Scalar(80, 255, 80));
            cv::imshow(window, view);
            if (cv::waitKey(1) == 27) return 2;
        }
        std::cerr << "[INFO] " << lv.tag << ": " << frames << " frames -> " << file.string() << "\n";
    }
    cv::destroyAllWindows();
    return 0;
}

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) != "--record-guided") continue;
        std::string output = "session.avi";
        for (int j = 1; j + 1 < argc; ++j)
            if (std::string(argv[j]) == "--output") output = argv[j + 1];
        return recordGuided(std::stoi(argv[i + 1]), output);
    }
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) != "--record-camera") continue;
        double seconds = 40.0;
        std::string output = "raw.avi";
        for (int j = 1; j + 1 < argc; ++j) {
            if (std::string(argv[j]) == "--seconds") seconds = std::stod(argv[j + 1]);
            if (std::string(argv[j]) == "--output") output = argv[j + 1];
        }
        return recordCamera(std::stoi(argv[i + 1]), seconds, output);
    }
    try {
        const Args args = parse(argc, argv);
        ec::Pipeline pipeline(ec::requireModel(), ec::requireCascade(), args.device);
        if (args.calibrated) pipeline.corrector().setCalibration(args.calibration);
        std::cerr << "[INFO] provider: " << pipeline.provider();
        if (pipeline.benchmarkCpuMs() > 0) std::cerr << " (benchmark gpu " << pipeline.benchmarkDirectMLms() << " ms, cpu " << pipeline.benchmarkCpuMs() << " ms)";
        std::cerr << "\n";

        std::ofstream csv;
        if (!args.csv.empty()) {
            csv.open(args.csv);
            csv << "frame,tracking,infer_ms,deglare_ms,gaze_ms,total_ms,min_ear,strength,rerender_blend,glare_px";
            for (const char* side : {"r", "l"})
                csv << ",dev_" << side << ",iris_x_" << side << ",iris_y_" << side << ",target_x_" << side << ",target_y_" << side
                    << ",rend_x_" << side << ",rend_y_" << side << ",iris_r_" << side << ",tmpl_cov_" << side;
            csv << '\n';
        }

        ec::PipelineDebug dbg;
        cv::Mat frame, out, canvas;
        const double dt = 1.0 / 30.0;

        if (isImage(args.input)) {
            frame = cv::imread(args.input, cv::IMREAD_COLOR);
            if (frame.empty()) throw std::runtime_error("cannot read " + args.input);
            for (int i = 0; i < args.repeat; ++i) {
                pipeline.process(frame, out, i * dt, dt, args.settings, &dbg);
                writeCsvRow(csv, i, dbg);
            }
            if (args.sideBySide) cv::hconcat(frame, out, canvas);
            else canvas = out;
            if (!cv::imwrite(args.output, canvas)) throw std::runtime_error("cannot write " + args.output);
            std::cerr << "[INFO] tracking=" << dbg.tracking << " total=" << dbg.totalMs << " ms glasses=" << dbg.glasses
                      << " score=" << dbg.glassesScore << "\n";
            return dbg.tracking ? 0 : 3;
        }

        cv::VideoCapture cap(args.input);
        if (!cap.isOpened()) throw std::runtime_error("cannot open " + args.input);
        const double fps = cap.get(cv::CAP_PROP_FPS) > 1.0 ? cap.get(cv::CAP_PROP_FPS) : 30.0;
        cv::VideoWriter writer;
        int n = 0, tracked = 0;
        double sumMs = 0;
        while (cap.read(frame) && !frame.empty()) {
            if (args.maxFrames >= 0 && n >= args.maxFrames) break;
            pipeline.process(frame, out, n / fps, 1.0 / fps, args.settings, &dbg);
            writeCsvRow(csv, n, dbg);
            if (args.sideBySide) cv::hconcat(frame, out, canvas);
            else canvas = out;
            if (!writer.isOpened()) {
                writer.open(args.output, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, canvas.size());
                if (!writer.isOpened()) throw std::runtime_error("cannot write " + args.output);
            }
            writer.write(canvas);
            sumMs += dbg.totalMs;
            tracked += dbg.tracking ? 1 : 0;
            ++n;
        }
        std::cerr << "[INFO] frames=" << n << " tracked=" << tracked << " avg_ms=" << (n > 0 ? sumMs / n : 0.0) << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}
