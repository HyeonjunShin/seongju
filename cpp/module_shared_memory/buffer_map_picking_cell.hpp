#pragma once

#include <cstdint>
#include <stdexcept>

#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>

#include "constant.hpp"

namespace bip = boost::interprocess;

struct PickingCellPoint {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct PickingCell {
    uint32_t id = 0;
    uint8_t point_count = 0;
    PickingCellPoint points[MapConfigs::MAX_NUM_PICKING_CELL_POINTS]{};
};

struct PickingCellData {
    uint64_t revision = 0;
    uint32_t picking_cell_count = 0;
    PickingCell picking_cells[MapConfigs::MAX_NUM_PICKING_CELLS]{};
};

struct PickingCellSlot {
    bip::interprocess_mutex mutex;
    PickingCellData data{};
};

class PickingCellBuffer {
    PickingCellSlot* data_;
public:
    explicit PickingCellBuffer(PickingCellSlot* data) : data_(data) {}
    PickingCellData read() const {
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        return data_->data;
    }
    void write(PickingCellData cells) {
        if (cells.picking_cell_count > MapConfigs::MAX_NUM_PICKING_CELLS)
            throw std::invalid_argument("Too many cells");
        for (size_t i = 0; i < cells.picking_cell_count; ++i)
            if (cells.picking_cells[i].point_count > MapConfigs::MAX_NUM_PICKING_CELL_POINTS)
                throw std::invalid_argument("Too many cell points");
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        cells.revision = data_->data.revision + 1;
        data_->data = cells;
    }
};

