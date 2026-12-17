#pragma once
#include <boost/interprocess/shared_memory_object.hpp>
#include <boost/interprocess/mapped_region.hpp>
#include <memory>
#include <thread>

#include "buffer_test.hpp"
#include "buffer_frame.hpp"
#include "buffer_robot_pose.hpp"
#include "buffer_robot_state.hpp"
#include "buffer_object.hpp"
#include "buffer_map_static.hpp"
#include "buffer_map_picking_cell.hpp"
#include "buffer_map_dynamic.hpp"
#include "buffer_map_control.hpp"
#include "buffer_map_view.hpp"

namespace bip = boost::interprocess;


struct SystemData{
    TestData testData;
    SharedFrameSlot cameraData;
    SharedPoseSlot poseData;
    SharedStateSlot stateData;
    SharedTrackSlot objectData;
    SharedMapSlot mapData;
    PickingCellSlot pickingCellData;
    ObjectSlot mappedObjectData;
    MappingControlSlot mappingControl;
    MapViewSlot mapView;
};

class SystemShm{
private:
    std::string shm_name;
    bool is_owner;

    std::unique_ptr<bip::shared_memory_object> shm_obj_;
    std::unique_ptr<bip::mapped_region> region_;
    SystemData* data_ = nullptr;

public:
    SystemShm(std::string shm_name, bool is_owner, std::string client_name = "Client", int timeout_ms = 5000)
        : shm_name(shm_name), is_owner(is_owner) {
        if (is_owner) {
            bip::shared_memory_object::remove(shm_name.c_str());

            shm_obj_ = std::make_unique<bip::shared_memory_object>(
                bip::create_only, shm_name.c_str(), bip::read_write);
            try {
                shm_obj_->truncate(sizeof(SystemData));
                region_ = std::make_unique<bip::mapped_region>(*shm_obj_, bip::read_write);
                data_ = new (region_->get_address()) SystemData();
                std::cout << "[" << client_name << "] Created shared memory '" << shm_name << "'." << std::endl;
            } catch (...) {
                bip::shared_memory_object::remove(shm_name.c_str());
                throw;
            }
        } else {
            auto start = std::chrono::steady_clock::now();
            bool logged_waiting = false;

            while (true) {
                try {
                    shm_obj_ = std::make_unique<bip::shared_memory_object>(
                        bip::open_only, shm_name.c_str(), bip::read_write);
                    region_ = std::make_unique<bip::mapped_region>(*shm_obj_, bip::read_write);

                    if (region_->get_size() != sizeof(SystemData)) {
                        throw std::runtime_error("Shared memory size mismatch (not ready yet)");
                    }

                    data_ = static_cast<SystemData*>(region_->get_address());
                    std::cout << "[" << client_name << "] Connected to shared memory '" << shm_name << "'." << std::endl;
                    break;

                } catch (const std::exception& e) {
                    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - start).count();

                    // timeout_ms가 음수(-1)면 무한 대기, 양수면 해당 시간 초과 시 예외 발생
                    if (timeout_ms >= 0 && elapsed >= timeout_ms) {
                        throw std::runtime_error(
                            "[" + client_name + "] Timeout waiting for '" + shm_name + "': " + e.what());
                    }

                    if (!logged_waiting) {
                        std::cout << "[" << client_name << "] Waiting for shared memory '" << shm_name << "'..." << std::endl;
                        logged_waiting = true;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
        }
    }


    TestBuffer test() {
        return TestBuffer(&data_->testData);
    }

    FrameBuffer camera(){
        return FrameBuffer(&data_->cameraData);
    }

    PoseBuffer pose(){
        return PoseBuffer(&data_->poseData);
    }

    StateBuffer state() {
        return StateBuffer(&data_->stateData);
    }

    TrackerBuffer track(){
        return TrackerBuffer(&data_->objectData);
    }

    MapBuffer map(){
        return MapBuffer(&data_->mapData);
    }

    PickingCellBuffer picking_cells(){ return PickingCellBuffer(&data_->pickingCellData); }
    ObjectBuffer objects(){ return ObjectBuffer(&data_->mappedObjectData); }
    MappingControlBuffer mapping_control(){ return MappingControlBuffer(&data_->mappingControl); }
    MapViewBuffer map_view(){ return MapViewBuffer(&data_->mapView); }

    ~SystemShm() {
    }
};

