#pragma once
#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/interprocess_condition.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>
#include <cstdint>
#include <memory>
#include <boost/date_time/posix_time/posix_time.hpp>
#include <optional>
#include "constant.hpp"

namespace bip = boost::interprocess;

struct CameraData{
    uint64_t sequence_id = 0;
    uint64_t timestamp_color  = 0;
    uint64_t timestamp_depth = 0;

    uint8_t color[CameraConfigs::WIDTH * CameraConfigs::HEIGHT * 3];
    uint16_t depth[CameraConfigs::WIDTH * CameraConfigs::HEIGHT];
};

struct FrameSlot {
    CameraData data;
    uint32_t readers = 0;
    bool writing = false;
};

struct SharedFrameSlot {
    static constexpr size_t NUM_SLOT = 4;
    bip::interprocess_mutex mutex;
    bip::interprocess_condition changed;
    FrameSlot slot[NUM_SLOT];
    int latest_slot = -1;
};


class FrameBuffer{
private:
    SharedFrameSlot* data_;

public:
    explicit FrameBuffer(SharedFrameSlot* data):data_(data){}

    CameraData read() const{
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        if (data_->latest_slot < 0) {
            return CameraData{};
        }
        return data_->slot[data_->latest_slot].data;
    }

    std::optional<CameraData> read_sequence(uint64_t sequence_id) const {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);

        if (sequence_id == 0 || data_->latest_slot < 0) {
            return std::nullopt;
        }

        for (const auto& slot : data_->slot) {
            if (slot.data.sequence_id == sequence_id) {
                return slot.data;  
            }
        }

        return std::nullopt;
    }

    // Returns the latest newer frame, or nullptr on timeout. Zero timeout polls.
    // Keep the owning shared-memory mapping alive throughout this call.
    std::unique_ptr<CameraData> wait_next(uint64_t last_sequence, uint32_t timeout_ms = 1000) const {
        const auto deadline = boost::posix_time::microsec_clock::universal_time()
            + boost::posix_time::milliseconds(timeout_ms);
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        const bool ready = data_->changed.timed_wait(lock, deadline, [&] {
            return data_->latest_slot >= 0
                && data_->slot[data_->latest_slot].data.sequence_id > last_sequence;
        });
        if (!ready) {
            return nullptr;
        }
        return std::make_unique<CameraData>(data_->slot[data_->latest_slot].data);
    }


    // A single producer calls write() sequentially.
    // void write(const CameraData &camera_data){
    //     int index;
    //     {
    //         bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
    //         index = (data_->latest_slot + 1) % SharedFrameSlot::NUM_SLOT;
    //     }

    //     data_->slot[index].data = camera_data;

    //     {
    //         bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
    //         data_->slot[index].data.sequence_id =
    //             data_->latest_slot < 0 ? 1 : data_->slot[data_->latest_slot].data.sequence_id + 1;
    //         data_->latest_slot = index;
    //     }
    //     data_->changed.notify_all();
    // }
    void write(const CameraData& camera_data) {
        {
            bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);

            const int index = (data_->latest_slot + 1) % SharedFrameSlot::NUM_SLOT;
            const uint64_t next_sequence = data_->latest_slot < 0
                ? 1
                : data_->slot[data_->latest_slot].data.sequence_id + 1;

            data_->slot[index].data = camera_data;
            data_->slot[index].data.sequence_id = next_sequence;
            data_->latest_slot = index;
        }

        data_->changed.notify_all();
    }

};
