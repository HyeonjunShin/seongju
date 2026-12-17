#pragma once

#include <cstdint>

#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>

#include "constant.hpp"

namespace bip = boost::interprocess;

enum class VoxelState : uint8_t {
    Unknown = 0,
    Free = 1,
    Occupied = 2,
};

struct MapData {
    uint64_t sequence_id = 0;
    uint64_t timestamp_image = 0; 
    uint8_t voxels[MapConfigs::SIZE_Z]
                  [MapConfigs::SIZE_Y]
                  [MapConfigs::SIZE_X]{};
};

struct SharedMapSlot {
    bip::interprocess_mutex mutex;
    MapData data{};
};

class MapBuffer {
private:
    SharedMapSlot* data_;

public:
    explicit MapBuffer(SharedMapSlot* data) : data_(data) {}

    void read(MapData& result) const {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        result = data_->data;
    }

    void write(const MapData& map) {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        data_->data = map;
    }
};
