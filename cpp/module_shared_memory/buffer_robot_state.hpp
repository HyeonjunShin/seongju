#pragma once
#include <cstdint>
#include <stdexcept>
#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>

namespace bip = boost::interprocess;

enum class RobotState : uint8_t {
    Idle = 0,
    Servoing = 2,
    Picking = 3,
    Placing = 4,
    Error = 5,
    Scanning = 6,
};

struct StateData {
    RobotState state = RobotState::Idle;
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

    RobotState read() const {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        return data_->data.state;
    }

    void write(RobotState state) {
        if (state != RobotState::Idle && state != RobotState::Servoing &&
            state != RobotState::Picking && state != RobotState::Placing &&
            state != RobotState::Error && state != RobotState::Scanning)
            throw std::invalid_argument("Invalid robot state");
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        data_->data.state = state;
    }
};
