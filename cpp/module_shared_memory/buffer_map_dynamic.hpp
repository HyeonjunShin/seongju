#pragma once

#include <cstdint>
#include <stdexcept>

#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>

#include "constant.hpp"

namespace bip = boost::interprocess;

struct VoxelIndex {
    int32_t x = 0, y = 0, z = 0;
};

struct ObjectData {
    uint64_t object_id = 0;
    uint32_t picking_cell_id = 0;
    bool picking_cell_valid = false;
    double object_tf[4][4]{};
    bool rotation_valid = false;
    bool observed = false;
    uint64_t last_seen_timestamp_image = 0; // microseconds
    double confidence = 0.0;
    uint32_t voxel_count = 0;
    VoxelIndex voxels[MapConfigs::MAX_NUM_OBJECT_VOXELS]{};
    uint8_t voxel_colors[MapConfigs::MAX_NUM_OBJECT_VOXELS][3]{};
    bool in_view = false;
    bool pose_updated = false;
};

struct ObjectsData {
    uint64_t sequence_id = 0;
    uint64_t timestamp_image = 0; // microseconds
    uint32_t object_count = 0;
    ObjectData objects[MapConfigs::MAX_NUM_OBJECTS]{};
};

struct ObjectSlot {
    bip::interprocess_mutex mutex;
    ObjectsData data{};
};

class ObjectBuffer {
    ObjectSlot* data_;
public:
    explicit ObjectBuffer(ObjectSlot* data) : data_(data) {}
    void read(ObjectsData& result) const {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        result = data_->data;
    }
    void write(const ObjectsData& objects) {
        if (objects.object_count > MapConfigs::MAX_NUM_OBJECTS)
            throw std::invalid_argument("Too many objects");
        for (size_t i = 0; i < objects.object_count; ++i)
            if (objects.objects[i].voxel_count > MapConfigs::MAX_NUM_OBJECT_VOXELS)
                throw std::invalid_argument("Too many object voxels");
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        data_->data = objects;
    }
};

