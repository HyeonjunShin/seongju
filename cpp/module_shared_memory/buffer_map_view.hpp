#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>
#include "constant.hpp"

namespace bip = boost::interprocess;

namespace MapViewConfigs {
inline constexpr size_t MAX_POINTS = MapConfigs::SIZE_X * MapConfigs::SIZE_Y * MapConfigs::SIZE_Z + MapConfigs::MAX_NUM_OBJECTS * MapConfigs::MAX_NUM_OBJECT_VOXELS;
inline constexpr size_t POINT_BYTES = 15;
inline constexpr size_t MAX_SUMMARY_BYTES = 262144;
}

struct MapViewSlot {
    bip::interprocess_mutex mutex;
    uint64_t sequence_id = 0;
    uint64_t timestamp_us = 0;
    bool pose_valid = false;
    double pose[4][4]{};
    uint32_t point_bytes = 0;
    uint32_t summary_bytes = 0;
    uint8_t points[MapViewConfigs::MAX_POINTS * MapViewConfigs::POINT_BYTES]{};
    char summary[MapViewConfigs::MAX_SUMMARY_BYTES]{};
};

class MapViewBuffer {
    MapViewSlot* slot_;
public:
    explicit MapViewBuffer(MapViewSlot* slot) : slot_(slot) {}
    void write(uint64_t seq, uint64_t timestamp, const double* pose, bool pose_valid,
               const char* points, size_t point_bytes, const char* summary, size_t summary_bytes) {
        if (point_bytes > sizeof(slot_->points) || point_bytes % MapViewConfigs::POINT_BYTES || summary_bytes > sizeof(slot_->summary))
            throw std::invalid_argument("Map view exceeds buffer capacity");
        bip::scoped_lock<bip::interprocess_mutex> lock(slot_->mutex);
        slot_->sequence_id = seq; slot_->timestamp_us = timestamp; slot_->pose_valid = pose_valid;
        if (pose_valid) std::memcpy(slot_->pose, pose, sizeof(slot_->pose));
        slot_->point_bytes = point_bytes; slot_->summary_bytes = summary_bytes;
        std::memcpy(slot_->points, points, point_bytes);
        std::memcpy(slot_->summary, summary, summary_bytes);
    }
    template <typename F> auto read(F f) const {
        bip::scoped_lock<bip::interprocess_mutex> lock(slot_->mutex);
        return f(*slot_);
    }
};
