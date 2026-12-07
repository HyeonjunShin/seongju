#pragma once
#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/interprocess_condition.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>
#include <cstdint>
#include "constant.hpp"

namespace bip = boost::interprocess;

struct PointCloud{
    float x;
    float y;
    float z;
};

struct DetectData{
    uint64_t sequence_id = 0;
    uint64_t timestamp_image  = 0;
    uint64_t timestamp_detected = 0;

    PointCloud pcd[20]; // number of max object.
};

struct Slot {
    DetectData data;
    uint32_t readers = 0;
    bool writing = false;
};

struct SharedSlot {
    static constexpr size_t NUM_SLOT = 4;
    bip::interprocess_mutex mutex;
    bip::interprocess_condition changed;
    Slot slot[NUM_SLOT];
    int latest_slot = -1;
};


class DetectBuffer{
private:
    SharedSlot* data_;

public:
    explicit DetectBuffer(SharedSlot* data):data_(data){}

    DetectData read() const{
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        if (data_->latest_slot < 0) {
            return DetectData{};
        }
        return data_->slot[data_->latest_slot].data;
    }

    // A single producer calls write() sequentially.
    void write(const DetectData &camera_data){
        int index;
        {
            bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
            index = (data_->latest_slot + 1) % SharedSlot::NUM_SLOT;
        }

        data_->slot[index].data = camera_data;

        {
            bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
            data_->slot[index].data.sequence_id =
                data_->latest_slot < 0 ? 1 : data_->slot[data_->latest_slot].data.sequence_id + 1;
            data_->latest_slot = index;
        }
    }
};
