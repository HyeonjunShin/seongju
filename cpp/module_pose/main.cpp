#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <iostream>
#include <string>
#include <thread>
#include "system_shm.hpp"
#include "robot.hpp"

// Lock-free stores are safe in the signal handler.
std::atomic<bool> g_running{true};
static_assert(std::atomic<bool>::is_always_lock_free);

void signalHandler(int) {
    g_running.store(false, std::memory_order_relaxed);
}

int main(int argc, char* argv[]) try {
    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);

    const std::string shm_name = (argc > 1) ? argv[1] : "system_shm";

    // Supervisor owns the shared memory. This process only publishes robot data.
    SystemShm shm(shm_name, false, "RobotDaemon");
    auto poseBuffer = shm.pose();
    auto stateBuffer = shm.state();
    RobotUdpReceiver receiver(9000);
    std::cout << "[RobotDaemon] Listening on UDP 0.0.0.0:9000..." << std::endl;

    std::exception_ptr worker_error;
    std::jthread worker([&](std::stop_token stop) {
        try {
            captureRobot(stop, poseBuffer, receiver);
        } catch (...) {
            worker_error = std::current_exception();
        }
        g_running.store(false, std::memory_order_relaxed);
    });

    while (g_running.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    worker.request_stop();
    worker.join();
    if (worker_error) std::rethrow_exception(worker_error);

    std::cout << "[RobotDaemon] Stopped." << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "[RobotDaemon] Error: " << e.what() << std::endl;
    return 1;
}
