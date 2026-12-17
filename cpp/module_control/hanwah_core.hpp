#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <limits>
#include <cmath>
#include <cstdint>
#include <csignal>
#include <cstring>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <cerrno>
#include <boost/crc.hpp>
#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include "joint_trajectory.hpp"
#include "clink_api_rpc.h"
#include "clink_api_rpc_system.h"


#include <iostream>
#include <cstdlib>
#include <string>


struct alignas(8) RtssPacket {
    std::uint32_t magic;
    std::uint32_t robot_id;
    std::uint32_t payload_bytes;
    std::uint32_t reserved;

    std::uint64_t seq;
    std::uint64_t timestamp_ns;

    double joint_cmd_angle[6];
    double joint_cmd_vel[6];
    double joint_cmd_acc[6];

    double joint_act_angle[6];
    double joint_act_vel[6];
    double joint_act_torque[6];

    double tcp_cmd_pos[3];
    double tcp_cmd_ort[3];

    double tcp_act_pos[3];
    double tcp_act_ort[3];

    std::uint32_t crc32;
};

class Robot {
private:
    uint32_t cbox_id = 0;
    uint32_t robot_id = 0;
    const std::string config = std::string(PROJECT_ROOT_DIR) + "/third_party/HanwahSDK/config_rpc.ini";
   
    CLINK_API_RESULT result = CLINK_API_RESULT_OK;
    bool connected = false;
    bool system_owned = false;
    bool control_taken = false;
    bool robot_created = false;
    bool rtss_started = false;

    bool rtss_received = false;
    RtssPacket rtssPacket{};
    mutable std::mutex rtss_mutex;
    std::atomic<bool> receiving{false};
    std::thread receiver;




    void cleanup() noexcept {
        std::cout << "[Info] 로봇 리소스 정리를 시작합니다... (cbox_id=" << cbox_id << ", robot_id=" << robot_id << ")" << std::endl;

        bool rtss_stopped = !rtss_started;
        if (rtss_started) {
            CLINK_API_RESULT stop_res = clink_rpc_cbox_ext_robot_rtss_stop(cbox_id, robot_id);
            if (stop_res != CLINK_API_RESULT_OK) {
                std::cerr << "[Error] RTSS 종료 실패: " << stop_res << std::endl;
            } else {
                std::cout << "[Info] 1/5 RTSS 종료 완료" << std::endl;
                rtss_stopped = true;
            }
            rtss_started = false;
        }

        if (robot_created) {
            if (rtss_stopped) {
                CLINK_API_RESULT destroy_res = clink_rpc_robot_destroy(cbox_id, robot_id);
                if (destroy_res != CLINK_API_RESULT_OK) {
                    std::cerr << "[Warning] 로봇 해제 실패 (이미 해제되었거나 유효하지 않은 ID): " << destroy_res << std::endl;
                } else {
                    std::cout << "[Info] 2/5 로봇 해제 완료" << std::endl;
                }
            } else {
                std::cerr << "[Warning] RTSS가 종료되지 않아 로봇 해제를 건너뜁니다." << std::endl;
            }
            robot_created = false;
        }

        if (control_taken) {
            CLINK_API_RESULT release_res = clink_rpc_system_control_release(cbox_id);
            if (release_res != CLINK_API_RESULT_OK) {
                std::cerr << "[Error] 제어권 반납 실패: " << release_res << std::endl;
            } else {
                std::cout << "[Info] 3/5 제어권 반납 완료" << std::endl;
            }
            control_taken = false;
        }

        // robot_destroy 실패 여부와 무관하게 system_owned라면 반드시 정리해야 disconnect 시 크래시 방지
        if (system_owned) {
            CLINK_API_RESULT sys_destroy_res = clink_rpc_system_destroy(cbox_id);
            if (sys_destroy_res != CLINK_API_RESULT_OK) {
                std::cerr << "[Error] 시스템 종료 실패: " << sys_destroy_res << std::endl;
            } else {
                std::cout << "[Info] 4/5 시스템 종료 완료" << std::endl;
            }
            system_owned = false;
        }

        if (connected) {
            CLINK_API_RESULT disc_res = clink_rpc_system_cbox_disconnect(cbox_id);
            if (disc_res != CLINK_API_RESULT_OK) {
                std::cerr << "[Error] 컨트롤 박스 연결 해제 실패: " << disc_res << std::endl;
            } else {
                std::cout << "[Info] 5/5 컨트롤 박스 연결 해제 완료" << std::endl;
            }
            connected = false;
        }

        std::cout << "[Info] 리소스 정리 절차가 완료되었습니다." << std::endl;
    }

    [[noreturn]] void abortWithError(const std::string& msg, CLINK_API_RESULT err_code) {
        std::cerr << msg << ": " << err_code << std::endl;
        cleanup();
        std::exit(EXIT_FAILURE);
    }

    void receiveRtss() {
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "RTSS packet decoding requires a little-endian host"
#endif
        static_assert(offsetof(RtssPacket, joint_act_angle) == 176);
        static_assert(offsetof(RtssPacket, tcp_act_pos) == 368);
        static_assert(offsetof(RtssPacket, crc32) == 416);
        static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
        const int fd = ::socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
        if (fd < 0) {
            std::cerr << "[Error] RTSS socket: " << std::strerror(errno) << std::endl;
            return;
        }
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_ANY);
        address.sin_port = htons(9000);
        if (::bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
            std::cerr << "[Error] RTSS bind: " << std::strerror(errno) << std::endl;
            ::close(fd);
            return;
        }
        std::array<std::uint8_t, 420> bytes{};
        pollfd socket{fd, POLLIN, 0};
        while (receiving.load()) {
            const int ready = ::poll(&socket, 1, 100);
            if (ready < 0) {
                if (errno == EINTR) continue;
                std::cerr << "[Error] RTSS poll: " << std::strerror(errno) << std::endl;
                break;
            }
            if (ready == 0) continue;
            if (socket.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                std::cerr << "[Error] RTSS socket error" << std::endl;
                break;
            }
            const ssize_t length = ::recv(fd, bytes.data(), bytes.size(), MSG_TRUNC | MSG_DONTWAIT);
            if (length < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                std::cerr << "[Error] RTSS recv: " << std::strerror(errno) << std::endl;
                break;
            }
            if (length != static_cast<ssize_t>(bytes.size())) continue;
            RtssPacket packet{};
            // The RTSS wire format is little-endian; copy only its 420 bytes.
            std::memcpy(&packet, bytes.data(), bytes.size());
            boost::crc_32_type crc;
            crc.process_bytes(bytes.data(), 416);
            if (packet.magic != 0xC0B0711Cu || packet.payload_bytes != 384 ||
                packet.crc32 != crc.checksum()) continue;
            std::lock_guard<std::mutex> lock(rtss_mutex);
            rtssPacket = packet;
            rtss_received = true;
        }
        ::close(fd);
    }

public:
    std::optional<RtssPacket> getRtssPacket() const {
        std::lock_guard<std::mutex> lock(rtss_mutex);
        if (!rtss_received) return std::nullopt;
        return rtssPacket;
    }

    Robot() {
        result = clink_rpc_system_cbox_connect(config.c_str(), "192.168.100.200", &cbox_id);
        if (result != CLINK_API_RESULT_OK) {
            abortWithError("[Error] 컨트롤 박스 연결 실패", result);
        }
        connected = true;

        result = clink_rpc_gen_system_create(cbox_id, "", CLINK_CBOX_MODEL_3GEN);
        if (result == CLINK_API_RESULT_OK) {
            system_owned = true;
        } else if (result != CLINK_API_RESULT_WARNING_SYSTEM_ALREADY_CREATED) {
            abortWithError("[Error] 시스템 초기화 실패", result);
        }

        result = clink_rpc_system_control_take(cbox_id);
        if (result != CLINK_API_RESULT_OK && result != CLINK_API_RESULT_WARNING_YOU_DONT_HAVE_THE_CONTROL) {
            abortWithError("[Error] 제어권 이관 실패", result);
        }
        control_taken = true;

        result = clink_rpc_robot_create(cbox_id, CLINK_ROBOT_MODEL_HCR14, "", 0U, &robot_id);
        if (result != CLINK_API_RESULT_OK) {
            abortWithError("[Error] 로봇 생성 실패", result);
        }
        robot_created = true;

        CLINK_SWITCH existing_rtss = CLINK_SWITCH_OFF;
        result = clink_rpc_cbox_ext_robot_rtss_running_state_get(cbox_id, robot_id, &existing_rtss);
        if (result != CLINK_API_RESULT_OK) {
            abortWithError("[Error] RTSS 상태 조회 실패", result);
        }
        if (existing_rtss == CLINK_SWITCH_ON) {
            std::cout << "[Info] 기존 RTSS 서비스를 종료합니다." << std::endl;
            result = clink_rpc_cbox_ext_robot_rtss_stop(cbox_id, robot_id);
            if (result != CLINK_API_RESULT_OK) {
                abortWithError("[Error] 기존 RTSS 종료 실패", result);
            }
        }

        result = clink_rpc_cbox_ext_robot_rtss_start(cbox_id, robot_id, "192.168.100.2", 9000, 500);
        if (result == CLINK_API_RESULT_ROBOT_IS_MOVING_STATE) {
            CLINK_MOVING_STATE state = CLINK_MOVING_STATE_INVALID;
            const CLINK_API_RESULT state_result = clink_rpc_robot_state_moving_get(cbox_id, robot_id, &state);
            if (state_result == CLINK_API_RESULT_OK) {
                const char* name = "INVALID";
                switch (state) {
                    case CLINK_MOVING_STATE_IDLE: name = "IDLE"; break;
                    case CLINK_MOVING_STATE_MOVING: name = "MOVING"; break;
                    case CLINK_MOVING_STATE_PAUSING: name = "PAUSING"; break;
                    case CLINK_MOVING_STATE_PAUSED: name = "PAUSED"; break;
                    case CLINK_MOVING_STATE_STOPPING: name = "STOPPING"; break;
                    case CLINK_MOVING_STATE_STOPPED: name = "STOPPED"; break;
                    case CLINK_MOVING_STATE_EMG_STOPPING: name = "EMG_STOPPING"; break;
                    case CLINK_MOVING_STATE_EMG_STOPPED: name = "EMG_STOPPED"; break;
                    default: break;
                }
                std::cerr << "[Error] SDK 로봇 이동 상태: " << name << " (" << state << ")" << std::endl;
            } else {
                std::cerr << "[Error] 로봇 이동 상태 조회 실패: " << state_result << std::endl;
            }
            CLINK_SWITCH streaming = CLINK_SWITCH_OFF;
            const CLINK_API_RESULT stream_result = clink_rpc_cbox_ext_robot_rtss_running_state_get(cbox_id, robot_id, &streaming);
            if (stream_result == CLINK_API_RESULT_OK)
                std::cerr << "[Info] RTSS 실행 상태: " << streaming << std::endl;
            else
                std::cerr << "[Error] RTSS 상태 조회 실패: " << stream_result << std::endl;
        }
        if (result != CLINK_API_RESULT_OK) {
            abortWithError("[Error] RTSS 시작 실패", result);
        }
        rtss_started = true;
        receiving = true;
        try {
            receiver = std::thread(&Robot::receiveRtss, this);
        } catch (...) {
            receiving = false;
            cleanup();
            throw;
        }
    
        
        result = clink_rpc_robot_joint_chaser_ip_set(cbox_id, robot_id, "192.168.100.200");
        if (result != CLINK_API_RESULT_OK) {
            abortWithError("[Error] Chaser IP 설정 실패", result);
        }

    }

    ~Robot() {
        receiving = false;
        if (receiver.joinable()) receiver.join();
        cleanup();
    }

    Robot(const Robot&) = delete;
    Robot& operator=(const Robot&) = delete;

    void servoOn(){
        clink_rpc_robot_servo_switch_set(cbox_id, robot_id, CLINK_SWITCH_ON);
    }

    void servoOff(){
        clink_rpc_robot_servo_switch_set(cbox_id, robot_id, CLINK_SWITCH_OFF);
    }

    void test() {
        constexpr int joint_count = 6;
        constexpr int steps = 1000;  // 편도 10초, 10ms 간격
        constexpr double pi = 3.14159265358979323846;

        // RTSS에서 현재 관절각을 가져옵니다.
        const auto packet = getRtssPacket();
        if (!packet) {
            std::cerr << "[Error] 아직 RTSS 패킷을 받지 못했습니다."
                    << std::endl;
            return;
        }

        clink_float_t start[joint_count] = {};
        clink_float_t target[joint_count] = {};

        for (int i = 0; i < joint_count; ++i) {
            start[i] = static_cast<clink_float_t>(packet->joint_act_angle[i]);
            target[i] = start[i];
        }

        std::cout << "[Info] 1번 관절 시작 각도: " << start[0]
                << ", 목표 각도: " << start[0] + 30.0 << std::endl;

        CLINK_API_RESULT res = clink_rpc_robot_joint_chaser_switch_set(
            cbox_id,
            robot_id,
            CLINK_SWITCH_ON
        );

        if (res != CLINK_API_RESULT_OK) {
            std::cerr << "[Error] Chaser 켜기 실패: " << res << std::endl;
            return;
        }

        // 시작점 → +30도 → 시작점
        for (int i = 1; i <= 2 * steps; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));

            // 양 끝에서 속도가 0이 되는 코사인 궤적
            const double phase = pi * i / steps;
            target[0] = static_cast<clink_float_t>(
                start[0] + 15.0 * (1.0 - std::cos(phase))
            );

            res = clink_rpc_robot_joint_chaser_move(
                cbox_id,
                robot_id,
                joint_count,
                target
            );

            if (res != CLINK_API_RESULT_OK) {
                std::cerr << "[Error] Chaser 명령 실패: " << res << std::endl;
                break;
            }
        }

        res = clink_rpc_robot_joint_chaser_switch_set(
            cbox_id,
            robot_id,
            CLINK_SWITCH_OFF
        );

        if (res != CLINK_API_RESULT_OK) {
            std::cerr << "[Error] Chaser 끄기 실패: " << res << std::endl;
        }
    }
};
