#pragma once

#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>
#include <cstdint>

namespace bip = boost::interprocess;

#include "constant.hpp"
#include <cstring>
#include <stdexcept>

struct Segmentation {
    uint64_t sequence_id = 0;
    uint64_t timestamp_image = 0;
    uint32_t count = 0;
    int64_t tracker_ids[ShmConfigs::MAX_OBJECTS]{};
    float scores[ShmConfigs::MAX_OBJECTS]{};
    float bboxes[ShmConfigs::MAX_OBJECTS][4]{};
    uint8_t occluded[ShmConfigs::MAX_OBJECTS]{};
    uint8_t masks[ShmConfigs::MAX_OBJECTS][CameraConfigs::HEIGHT][CameraConfigs::WIDTH]{};
};

struct ObjectPose {
    uint64_t sequence_id = 0;
    uint64_t timestamp_image = 0;
    uint64_t timestamp_detected = 0;
    int64_t tracker_id = -1;
    bool valid = false;
    double pose[4][4]{};
};

struct SharedTrackSlot {
    bip::interprocess_mutex mutex;
    ObjectPose object_pose{};
    Segmentation segmentation{};
};

class TrackerBuffer {
private:
    SharedTrackSlot* data_;

public:
    explicit TrackerBuffer(SharedTrackSlot* data) : data_(data) {}

    ObjectPose read() const {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        return data_->object_pose;
    }

    void read_segmentation(Segmentation& result) const {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        result = data_->segmentation;
    }

    void write_segmentation(uint64_t sequence, uint64_t timestamp, size_t count,
                            const int64_t* ids, const float* scores,
                            const float* bboxes, const uint8_t* masks, const uint8_t* occluded) {
        if (count > ShmConfigs::MAX_OBJECTS) throw std::invalid_argument("too many objects");
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        auto& result = data_->segmentation;
        result.sequence_id = sequence;
        result.timestamp_image = timestamp;
        result.count = count;
        if (count) {
            std::memcpy(result.tracker_ids, ids, count * sizeof(int64_t));
            std::memcpy(result.scores, scores, count * sizeof(float));
            std::memcpy(result.bboxes, bboxes, count * sizeof(result.bboxes[0]));
            std::memcpy(result.masks, masks, count * sizeof(result.masks[0]));
            std::memcpy(result.occluded, occluded, count);
        }
    }

    void write(const ObjectPose& object_pose) {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        data_->object_pose = object_pose;
    }
};