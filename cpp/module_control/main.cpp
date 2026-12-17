#include <cerrno>
#include <csignal>
#include <cstring>
#include <iostream>
#include <poll.h>
#include <unistd.h>

#include "hanwah_core.hpp"

volatile std::sig_atomic_t stop_requested = 0;

void request_stop(int) {
    stop_requested = 1;
}

int main() {
    Robot robot;
    robot.servoOn();

    struct sigaction action{};
    action.sa_handler = request_stop;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, nullptr) < 0 || sigaction(SIGTERM, &action, nullptr) < 0) {
        std::cerr << "시그널 핸들러 설정 오류: " << std::strerror(errno) << '\n';
        robot.servoOff();
        return 1;
    }

    std::cout << "RTSS 수신 중. Enter 또는 Ctrl+C를 누르면 종료합니다.\n";

    pollfd input{STDIN_FILENO, POLLIN, 0};
    while (!stop_requested) {
        const int ready = ::poll(&input, 1, 100);
        if (ready < 0) {
            if (errno == EINTR) continue;
            std::cerr << "입력 대기 오류: " << std::strerror(errno) << '\n';
            return 1;
        }
        if (ready > 0 && (input.revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) break;

        const auto packet = robot.getRtssPacket();
        if (!packet) continue;

        std::cout << "seq=" << packet->seq << " timestamp_ns=" << packet->timestamp_ns
                  << " joint_act_angle=";
        for (double angle : packet->joint_act_angle) std::cout << angle << ' ';
        std::cout << "tcp_act_pos=";
        for (double position : packet->tcp_act_pos) std::cout << position << ' ';
        std::cout << "tcp_act_ort=";
        for (double orientation : packet->tcp_act_ort) std::cout << orientation << ' ';
        std::cout << std::endl;
    }
    robot.test();

    return 0;
}
