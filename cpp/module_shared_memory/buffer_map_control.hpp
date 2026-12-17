#pragma once

#include <cstdint>
#include <stdexcept>
#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>

namespace bip = boost::interprocess;

enum class MappingMode : uint8_t { Static = 0, Dynamic = 1, Idle = 2 };

struct MappingControlData {
    MappingMode mode = MappingMode::Static;
    uint8_t commands[16]{};
    uint8_t command_head = 0;
    uint8_t command_count = 0;
    uint64_t picked_objects[100]{};
    uint8_t picked_head = 0;
    uint8_t picked_count = 0;
};

struct MappingControlSlot {
    bip::interprocess_mutex mutex;
    MappingControlData data{};
};

class MappingControlBuffer {
    MappingControlSlot* slot_;
public:
    explicit MappingControlBuffer(MappingControlSlot* slot) : slot_(slot) {}
    MappingMode read() const {
        bip::scoped_lock<bip::interprocess_mutex> lock(slot_->mutex);
        return slot_->data.mode;
    }
    void write(MappingMode mode) {
        if (mode != MappingMode::Static && mode != MappingMode::Dynamic && mode != MappingMode::Idle)
            throw std::invalid_argument("Invalid mapping mode");
        bip::scoped_lock<bip::interprocess_mutex> lock(slot_->mutex);
        if (slot_->data.mode != mode) {
            slot_->data.picked_head = 0;
            slot_->data.picked_count = 0;
        }
        slot_->data.mode = mode;
    }
    void push_command(uint8_t command) {
        if (command < 1 || command > 3) throw std::invalid_argument("Invalid mapping command");
        bip::scoped_lock<bip::interprocess_mutex> lock(slot_->mutex);
        if (slot_->data.mode == MappingMode::Idle) throw std::logic_error("Mapping is idle");
        if (slot_->data.command_count == 16) throw std::runtime_error("Mapping command queue full");
        auto index = (slot_->data.command_head + slot_->data.command_count) % 16;
        slot_->data.commands[index] = command;
        ++slot_->data.command_count;
    }
    uint8_t pop_command() {
        bip::scoped_lock<bip::interprocess_mutex> lock(slot_->mutex);
        if (!slot_->data.command_count) return 0;
        auto command = slot_->data.commands[slot_->data.command_head];
        slot_->data.command_head = (slot_->data.command_head + 1) % 16;
        --slot_->data.command_count;
        return command;
    }

    void push_picked_object(uint64_t object_id) {
        if (!object_id) throw std::invalid_argument("Object ID must be positive");
        bip::scoped_lock<bip::interprocess_mutex> lock(slot_->mutex);
        if (slot_->data.mode != MappingMode::Dynamic) throw std::logic_error("Mapping is not dynamic");
        if (slot_->data.picked_count == 100) throw std::runtime_error("Picked object queue full");
        auto index = (slot_->data.picked_head + slot_->data.picked_count) % 100;
        slot_->data.picked_objects[index] = object_id;
        ++slot_->data.picked_count;
    }
    uint64_t pop_picked_object() {
        bip::scoped_lock<bip::interprocess_mutex> lock(slot_->mutex);
        if (!slot_->data.picked_count) return 0;
        auto object_id = slot_->data.picked_objects[slot_->data.picked_head];
        slot_->data.picked_head = (slot_->data.picked_head + 1) % 100;
        --slot_->data.picked_count;
        return object_id;
    }

};
