#pragma once

#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>
#include <cstdint>
#include <optional>

namespace bip = boost::interprocess;

struct ObjectPose {
    uint64_t sequence_id = 0;
    uint64_t timestamp_image = 0;
    uint64_t timestamp_detected = 0;
    int64_t tracker_id = -1;
    bool valid = false;
    double pose[4][4]{};
};

struct SharedObjectSlot {
    bip::interprocess_mutex mutex;
    ObjectPose object_pose{};
};

class ObjectBuffer {
private:
    SharedObjectSlot* data_;

public:
    explicit ObjectBuffer(SharedObjectSlot* data) : data_(data) {}

    std::optional<ObjectPose> read() const {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        return data_->object_pose;
    }

    void write(const ObjectPose& object_pose) {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        data_->object_pose = object_pose;
    }
};