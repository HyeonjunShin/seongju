#pragma once
#include "buffer_robot_pose.hpp"
#include <boost/crc.hpp>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <poll.h>
#include <unistd.h>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <system_error>
#include <thread>

// The RTSS wire protocol is little-endian IEEE-754 binary64, 420 bytes.
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

inline uint64_t pc_timestamp_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

inline std::optional<PoseData> parse_rtss_packet(std::span<const uint8_t> bytes) {
    if (bytes.size() != 420) return std::nullopt;
    // memcpy avoids unaligned pointer dereferences and strict-aliasing violations.
    auto u32 = [&](size_t offset) {
        uint32_t value;
        std::memcpy(&value, bytes.data()+offset, sizeof(value));
        return value;
    };
    if (u32(0) != 0xC0B0711Cu || u32(8) != 384) return std::nullopt;
    boost::crc_32_type crc;
    crc.process_bytes(bytes.data(), 416);
    if (crc.checksum() != u32(416)) return std::nullopt;
    PoseData result{};
    std::memcpy(&result.sequence_id, bytes.data()+16, 8);
    std::memcpy(&result.source_timestamp_ns, bytes.data()+24, 8);
    std::array<double, 6> joints;
    std::array<double, 3> position, orientation;
    std::memcpy(joints.data(), bytes.data()+176, 48);
    std::memcpy(position.data(), bytes.data()+368, 24);
    std::memcpy(orientation.data(), bytes.data()+392, 24);
    for (double value : joints) if (!std::isfinite(value)) return std::nullopt;
    for (double value : position) if (!std::isfinite(value)) return std::nullopt;
    for (double value : orientation) if (!std::isfinite(value)) return std::nullopt;
    result.joint = {joints[0], joints[1], joints[2], joints[3], joints[4], joints[5]};
    // Keep mm and degrees; a/b/c mean roll/pitch/yaw.
    result.pose = {position[0], position[1], position[2], orientation[0], orientation[1], orientation[2]};
    return result;
}

// Construct synchronously before launching the worker so bind errors reach the owner.
// One robot stream per socket; robot_id is not used to merge multiple robots.
class RobotUdpReceiver {
    int fd_ = -1;
    uint16_t port_ = 0;
public:
    explicit RobotUdpReceiver(uint16_t port = 9000) {
        fd_ = ::socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
        if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "RTSS socket");
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_ANY);
        address.sin_port = htons(port);
        if (::bind(fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
            const int error = errno;
            ::close(fd_);
            throw std::system_error(error, std::generic_category(), "RTSS UDP bind");
        }
        socklen_t length = sizeof(address);
        if (::getsockname(fd_, reinterpret_cast<sockaddr*>(&address), &length) < 0) {
            const int error = errno;
            ::close(fd_);
            throw std::system_error(error, std::generic_category(), "RTSS getsockname");
        }
        port_ = ntohs(address.sin_port);
    }
    ~RobotUdpReceiver() { if (fd_ >= 0) ::close(fd_); }
    RobotUdpReceiver(const RobotUdpReceiver&) = delete;
    RobotUdpReceiver& operator=(const RobotUdpReceiver&) = delete;
    int fd() const { return fd_; }
    uint16_t port() const { return port_; }
};

inline void captureRobot(std::stop_token stop, PoseBuffer buffer, RobotUdpReceiver &receiver) {
    std::array<uint8_t, 420> bytes;
    pollfd socket{receiver.fd(), POLLIN, 0};
    while (!stop.stop_requested()) {
        const int ready = ::poll(&socket, 1, 100);
        if (ready < 0) {
            if (errno == EINTR) continue;
            std::cerr << "RTSS poll: " << std::strerror(errno) << '\n';
            return;
        }
        if (ready == 0) continue;
        if (socket.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            std::cerr << "RTSS UDP socket error\n";
            return;
        }
        // MSG_TRUNC reports the original datagram length, rejecting oversize packets.
        const ssize_t length = ::recv(receiver.fd(), bytes.data(), bytes.size(), MSG_TRUNC | MSG_DONTWAIT);
        if (length < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
            std::cerr << "RTSS recv: " << std::strerror(errno) << '\n';
            return;
        }
        if (length != ssize_t(bytes.size())) continue;
        auto sample = parse_rtss_packet(bytes);
        if (!sample || stop.stop_requested()) continue;
        sample->timestamp_us = pc_timestamp_us(); // PC record time; source time stays separate.
        buffer.write(*sample);
    }
}
