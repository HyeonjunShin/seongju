#pragma once
#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>
#include <cstdint>
#include <array>
#include <cstddef>
#include <optional>
#include <algorithm>
#include <cmath>
#include <numbers>

namespace bip = boost::interprocess;

// TCP position: mm; orientation: degrees, Rz(c) * Ry(b) * Rx(a) (roll, pitch, yaw).
struct TCP{
    double x = 0;
    double y = 0;
    double z = 0;
    double a = 0;
    double b = 0;
    double c = 0;
};

// Actual joint angles: continuous degrees, not normalized to +/-180.
struct Joint{
    double angle_1 = 0;
    double angle_2 = 0;
    double angle_3 = 0;
    double angle_4 = 0;
    double angle_5 = 0;
    double angle_6 = 0;
};

struct RobotData{
    uint64_t sequence_id = 0;
    uint64_t source_timestamp_ns = 0;
    uint64_t timestamp_us  = 0;
    TCP pose;
    Joint joint;
};

struct RobotSlot {
    RobotData data;
};

struct SharedRobotSlot {
    static constexpr size_t NUM_SLOT = 100;
    bip::interprocess_mutex mutex;
    RobotSlot slot[NUM_SLOT];
    int latest_slot = -1;
    size_t count = 0;
};


class RobotBuffer{
private:
    SharedRobotSlot* data_;

    struct Quaternion { double w, x, y, z; };

    static Quaternion from_rpy(const TCP &pose) {
        constexpr double half_rad = std::numbers::pi / 360.0;
        const double cr = std::cos(pose.a * half_rad), sr = std::sin(pose.a * half_rad);
        const double cp = std::cos(pose.b * half_rad), sp = std::sin(pose.b * half_rad);
        const double cy = std::cos(pose.c * half_rad), sy = std::sin(pose.c * half_rad);
        return {cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy};
    }

    static void interpolate_orientation(TCP &out, const TCP &first, const TCP &last, double t) {
        const Quaternion p = from_rpy(first);
        Quaternion q = from_rpy(last);
        double dot = p.w*q.w + p.x*q.x + p.y*q.y + p.z*q.z;
        // q and -q describe the same rotation. Choose the shortest rotation arc.
        if (dot < 0) {
            q = {-q.w, -q.x, -q.y, -q.z};
            dot = -dot;
        }
        dot = std::clamp(dot, 0.0, 1.0);
        double s0 = 1-t, s1 = t;
        if (dot < 0.9995) {
            const double theta = std::acos(dot);
            s0 = std::sin((1-t)*theta) / std::sin(theta);
            s1 = std::sin(t*theta) / std::sin(theta);
        }
        Quaternion r{s0*p.w+s1*q.w, s0*p.x+s1*q.x, s0*p.y+s1*q.y, s0*p.z+s1*q.z};
        const double norm = std::sqrt(r.w*r.w + r.x*r.x + r.y*r.y + r.z*r.z);
        r = {r.w/norm, r.x/norm, r.y/norm, r.z/norm};

        // Extract RPY for Rz(yaw)*Ry(pitch)*Rx(roll).
        const double r00 = 1 - 2*(r.y*r.y + r.z*r.z);
        const double r10 = 2*(r.x*r.y + r.w*r.z);
        const double r20 = 2*(r.x*r.z - r.w*r.y);
        const double r21 = 2*(r.y*r.z + r.w*r.x);
        const double r22 = 1 - 2*(r.x*r.x + r.y*r.y);
        const double cos_pitch = std::hypot(r00, r10);
        constexpr double deg = 180.0 / std::numbers::pi;
        out.b = std::atan2(-r20, cos_pitch) * deg;
        if (cos_pitch > 1e-12) {
            out.a = std::atan2(r21, r22) * deg;
            out.c = std::atan2(r10, r00) * deg;
        } else {
            // At +/-90 pitch, roll and yaw are coupled: choose roll=0.
            const double r01 = 2*(r.x*r.y - r.w*r.z);
            const double r11 = 1 - 2*(r.x*r.x + r.z*r.z);
            out.a = 0;
            out.c = std::atan2(-r01, r11) * deg;
        }
    }

public:
    explicit RobotBuffer(SharedRobotSlot* data):data_(data){}

    // The owner must construct SharedRobotSlot once in shared memory before use.
    std::optional<RobotData> read() const{
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        if (data_->latest_slot < 0) {
            return std::nullopt;
        }
        return data_->slot[data_->latest_slot].data;
    }

    // Copy samples in arrival order, oldest to newest (not necessarily timestamp order).
    // Interpolate only after validating/reordering timestamps outside this lock.
    size_t read(std::array<RobotData, SharedRobotSlot::NUM_SLOT> &history) const{
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        if (data_->count == 0) {
            return 0;
        }
        size_t index = (data_->latest_slot + SharedRobotSlot::NUM_SLOT
                        - data_->count + 1) % SharedRobotSlot::NUM_SLOT;
        for (size_t i = 0; i < data_->count; ++i) {
            history[i] = data_->slot[index].data;
            index = (index + 1) % SharedRobotSlot::NUM_SLOT;
        }
        return data_->count;
    }

    // Return the original sample nearest to a PC timestamp in us, without interpolation.
    // Outside the range, return the nearest endpoint; empty history returns nullopt.
    // Equal distances prefer the later timestamp; duplicate times prefer the latest write.
    std::optional<RobotData> read_nearest(uint64_t timestamp_us) const {
        std::array<RobotData, SharedRobotSlot::NUM_SLOT> history;
        const size_t count = read(history);
        const RobotData* nearest = nullptr;
        uint64_t best_distance = 0;
        for (size_t i = count; i > 0; --i) {
            const auto &sample = history[i-1];
            const uint64_t distance = sample.timestamp_us >= timestamp_us
                ? sample.timestamp_us - timestamp_us : timestamp_us - sample.timestamp_us;
            if (!nearest || distance < best_distance ||
                (distance == best_distance && sample.timestamp_us > nearest->timestamp_us)) {
                nearest = &sample;
                best_distance = distance;
            }
        }
        if (!nearest) return std::nullopt;
        return *nearest;
    }

    // Estimate state at a PC timestamp (us, same clock as the receiving thread).
    // No extrapolation: missing brackets return nullopt. Duplicate timestamps use
    // the latest write. Exact matches return the original sample unchanged.
    // Input joints must be continuous; wrapped angles must be unwrapped by the caller.
    // Interpolated sequence_id/source_timestamp_ns identify the lower endpoint.
    // Returned RPY angles are canonical and may jump while the rotation stays smooth.
    std::optional<RobotData> read_at(uint64_t timestamp_us) const {
        std::array<RobotData, SharedRobotSlot::NUM_SLOT> history;
        const size_t count = read(history); // Snapshot under lock; math outside the lock.
        const RobotData *before = nullptr, *after = nullptr;
        for (size_t i = count; i > 0; --i) {
            const auto &sample = history[i-1];
            if (sample.timestamp_us == timestamp_us) return sample;
            if (sample.timestamp_us < timestamp_us &&
                (!before || sample.timestamp_us > before->timestamp_us)) before = &sample;
            if (sample.timestamp_us > timestamp_us &&
                (!after || sample.timestamp_us < after->timestamp_us)) after = &sample;
        }
        if (!before || !after) return std::nullopt;
        const double t = double(timestamp_us - before->timestamp_us) /
                         double(after->timestamp_us - before->timestamp_us);
        RobotData result = *before;
        result.timestamp_us = timestamp_us;
        result.pose.x = std::lerp(before->pose.x, after->pose.x, t);
        result.pose.y = std::lerp(before->pose.y, after->pose.y, t);
        result.pose.z = std::lerp(before->pose.z, after->pose.z, t);
        interpolate_orientation(result.pose, before->pose, after->pose, t);
        // Member pointers avoid assuming that struct members form an array.
        constexpr double Joint::* angles[] = {
            &Joint::angle_1, &Joint::angle_2, &Joint::angle_3,
            &Joint::angle_4, &Joint::angle_5, &Joint::angle_6
        };
        for (auto angle : angles) {
            result.joint.*angle = std::lerp(before->joint.*angle, after->joint.*angle, t);
        }
        return result;
    }

    // Store one complete sample from a validated UDP packet for one robot.
    // The caller validates length, magic, robot_id, payload size, CRC and byte order.
    // Duplicate/out-of-order packets are retained; the caller decides how to handle them.
    void write(const RobotData &robot_data){
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        int index = (data_->latest_slot + 1) % SharedRobotSlot::NUM_SLOT;

        data_->slot[index].data = robot_data;
        data_->latest_slot = index;
        if (data_->count < SharedRobotSlot::NUM_SLOT) {
            ++data_->count;
        }
    }
};
