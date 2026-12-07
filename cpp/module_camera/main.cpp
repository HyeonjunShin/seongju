#include <atomic>
#include <csignal>
#include <iostream>
#include <memory>
#include <string>
#include "system_shm.hpp"
#include "camera.hpp"
#include "constant.hpp"

std::atomic<bool> g_running{true};

void signalHandler(int) {
    g_running = false;
}

int main(int argc, char* argv[]) try {
    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);

    // 실행 인자로 shm_name과 preset_path 수신 (기본값 제공)
    std::string shm_name = (argc > 1) ? argv[1] : "system_shm";
    std::string preset_path = (argc > 2) ? argv[2] : "";

    // 1. Supervisor가 만든 공유 메모리에 Client(false)로 접속
    SystemShm shm(shm_name, false, "CameraDaemon");
    auto cameraBuffer = shm.camera();

    // 2. Orbbec 카메라 초기화 및 시작
    Camera camera(
        CameraConfigs::WIDTH,
        CameraConfigs::HEIGHT,
        CameraConfigs::FPS,
        preset_path,
        true
    );
    camera.start();

    auto frame = std::make_unique<CameraData>();
    std::cout << "[CameraDaemon] Streaming started..." << std::endl;

    while (g_running) {
        bool ret = camera.read(
            &frame->timestamp_color,
            frame->color,
            &frame->timestamp_depth,
            frame->depth,
            1000
        );

        if (ret) {
            cameraBuffer.write(*frame);
        }
    }

    std::cout << "[CameraDaemon] Stopping camera..." << std::endl;
    camera.stop();
    return 0;

} catch (const std::exception& e) {
    std::cerr << "[CameraDaemon] Error: " << e.what() << std::endl;
    return 1;
}



// #include "camera.hpp"
// #include "constant.hpp"
// #include <opencv2/opencv.hpp>
// #include <cstdlib>
// #include <iostream>
// #include "system_shm.hpp"
// #include "buffer_camera.hpp"

// int main() try {
//     SystemShm shm("system_shm", false, "Camera Module", 5000);



//     Camera camera(CameraConfigs::WIDTH, CameraConfigs::HEIGHT, CameraConfigs::FPS, "../../gemini355_settings.json", true);
//     camera.start();
//     camera.checkIntrinsicParams();
//     camera.checkParameters();

//     // auto frame = std::make_unique<CameraData>();

//     // while (true) {
//     //     bool ret = camera.read(
//     //         &frame->timestamp_color,
//     //         frame->color,
//     //         &frame->timestamp_depth,
//     //         frame->depth,
//     //         1000
//     //     );

//     //     if (ret) {
//     //         cameraBuffer.write(*frame);
//     //     }
//     // }




//     const std::string window = "Color + Depth";
//     cv::namedWindow(window, cv::WINDOW_NORMAL);
//     cv::Mat colorImage(CameraConfigs::HEIGHT, CameraConfigs::WIDTH, CV_8UC3);
//     cv::Mat depthImage(CameraConfigs::HEIGHT, CameraConfigs::WIDTH, CV_16UC1);
//     uint64_t timestamp_color;
//     uint64_t timestamp_depth;

//     while (true) {
//         bool ret = camera.read(&timestamp_color, colorImage.ptr<uint8_t>(),
//                                &timestamp_depth, depthImage.ptr<uint16_t>());
//         if (ret) {
//             cv::Mat bgr, depth8, depthColor, blended;
//             cv::cvtColor(colorImage, bgr, cv::COLOR_RGB2BGR);
//             // Fixed raw-depth range keeps colors consistent across frames.
//             // Camera::read returns raw Y16 values, without a metric scale.
//             depthImage.convertTo(depth8, CV_8U, 255.0 / 5000.0);
//             cv::applyColorMap(depth8, depthColor, cv::COLORMAP_TURBO);
//             cv::addWeighted(bgr, 0.6, depthColor, 0.4, 0.0, blended);
//             blended.copyTo(bgr, depthImage > 0);

//             // Subtract before converting to milliseconds, without unsigned wrap.
//             const double deltaMs = timestamp_depth >= timestamp_color
//                 ? static_cast<double>(timestamp_depth - timestamp_color) / 1000.0
//                 : -static_cast<double>(timestamp_color - timestamp_depth) / 1000.0;
//             const std::string lines[] = {
//                 "Color: " + std::to_string(timestamp_color) + " us",
//                 "Depth: " + std::to_string(timestamp_depth) + " us",
//                 cv::format("Depth - Color: %+.3f ms", deltaMs),
//                 "Depth overlay: 40%, range: 0-5000 raw (blue -> red)"
//             };
//             for (int i = 0; i < 4; ++i) {
//                 const cv::Point origin(12, 26 + i * 25);
//                 cv::putText(bgr, lines[i], origin, cv::FONT_HERSHEY_SIMPLEX,
//                             0.55, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
//                 cv::putText(bgr, lines[i], origin, cv::FONT_HERSHEY_SIMPLEX,
//                             0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
//             }
//             cv::imshow(window, bgr);
//         }

//         // Pump GUI events even when a frame is missing.
//         const int key = cv::waitKey(1);
//         if (key == 27 || key == 'q') {
//             break;
//         }
//         if (cv::getWindowProperty(window, cv::WND_PROP_VISIBLE) < 1) {
//             break;
//         }
//     }

//     // Stop the Pipeline, no frame data will be generated
//     camera.stop();
//     cv::destroyAllWindows();

//     return 0;
// }
// catch (const std::exception& e) {
//     std::cerr << "Camera error: " << e.what() << '\n';
//     cv::destroyAllWindows();
//     return EXIT_FAILURE;
// }
