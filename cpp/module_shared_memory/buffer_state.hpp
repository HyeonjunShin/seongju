#pragma once
#include <cstdint>
#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>

namespace bip = boost::interprocess;

struct StateData {
    uint8_t state = 0; // 0: idle, 2: servoing, 3: picking, 4: placing, 5: error
};

struct SharedStateSlot{
    bip::interprocess_mutex mutex;
    StateData data;
};

class StateBuffer {
private:
    SharedStateSlot* data_;

public:
    explicit StateBuffer(SharedStateSlot* data) : data_(data) {}

    uint8_t read() const {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        return data_->data.state;
    }

    void write(uint8_t state) {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        data_->data.state = state;
    }
};