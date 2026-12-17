
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cmath>
#include <set>

#include "system_shm.hpp"
#include "buffer_test.hpp"
#include "buffer_frame.hpp"

namespace py = pybind11;

PYBIND11_MODULE(system_shm_py, m) {
    m.doc() = "Robot shared memory module";

    // ------------------------------------
    // TestBuffer
    // ------------------------------------
    py::class_<TestBuffer>(m, "TestBuffer")
        .def("read", &TestBuffer::read)
        .def("write", &TestBuffer::write,
             py::arg("timestamp"));

    // ------------------------------------
    // CameraData
    // ------------------------------------
    py::class_<CameraData>(m, "CameraData")
        .def(py::init<>())
        .def_readonly("sequence_id", &CameraData::sequence_id)
        .def_readwrite(
            "timestamp_color",
            &CameraData::timestamp_color
        )
        .def_readwrite(
            "timestamp_depth",
            &CameraData::timestamp_depth
        )
        .def_property_readonly("color", [](const CameraData& frame) {
            py::array_t<uint8_t> image({
                static_cast<py::ssize_t>(CameraConfigs::HEIGHT),
                static_cast<py::ssize_t>(CameraConfigs::WIDTH),
                py::ssize_t{3}
            });
            std::memcpy(image.mutable_data(), frame.color, sizeof(frame.color));
            return image;
        })
        .def_property_readonly("depth", [](const CameraData& frame) {
            py::array_t<uint16_t> image({
                static_cast<py::ssize_t>(CameraConfigs::HEIGHT),
                static_cast<py::ssize_t>(CameraConfigs::WIDTH)
            });
            std::memcpy(image.mutable_data(), frame.depth, sizeof(frame.depth));
            return image;
        });

    // ------------------------------------
    // FrameBuffer
    // ------------------------------------
    py::class_<FrameBuffer>(m, "FrameBuffer")
        .def("read", &FrameBuffer::read)
        .def("read_sequence", &FrameBuffer::read_sequence, py::arg("sequence_id"))
        .def("wait_next", &FrameBuffer::wait_next,
             py::arg("last_sequence"), py::arg("timeout_ms") = 1000,
             py::call_guard<py::gil_scoped_release>(),
             "Wait for a newer frame; return the latest frame or None on timeout.");


    // ------------------------------------
    // PoseData
    // ------------------------------------
    py::class_<TCP>(m, "TCP")
        .def_readonly("x", &TCP::x)
        .def_readonly("y", &TCP::y)
        .def_readonly("z", &TCP::z)
        .def_readonly("a", &TCP::a)
        .def_readonly("b", &TCP::b)
        .def_readonly("c", &TCP::c);

    py::class_<Joint>(m, "Joint")
        .def_readonly("angle_1", &Joint::angle_1)
        .def_readonly("angle_2", &Joint::angle_2)
        .def_readonly("angle_3", &Joint::angle_3)
        .def_readonly("angle_4", &Joint::angle_4)
        .def_readonly("angle_5", &Joint::angle_5)
        .def_readonly("angle_6", &Joint::angle_6);

    py::class_<PoseData>(m, "PoseData")
        .def_readonly("sequence_id", &PoseData::sequence_id)
        .def_readonly("source_timestamp_ns", &PoseData::source_timestamp_ns)
        .def_readonly("timestamp_us", &PoseData::timestamp_us)
        .def_readonly("pose", &PoseData::pose)
        .def_readonly("joint", &PoseData::joint);

    py::class_<PoseBuffer>(m, "PoseBuffer")
        .def("read", py::overload_cast<>(&PoseBuffer::read, py::const_))
        .def("read_history", [](const PoseBuffer &buffer) {
            std::array<PoseData, SharedPoseSlot::NUM_SLOT> history;
            const auto count = buffer.read(history);
            return std::vector<PoseData>(history.begin(), history.begin()+count);
        })
        .def("read_nearest", &PoseBuffer::read_nearest, py::arg("timestamp_us"))
        .def("read_at", &PoseBuffer::read_at, py::arg("timestamp_us"));

    // ------------------------------------
    // StateBuffer
    // ------------------------------------ 
    py::enum_<RobotState>(m, "RobotState")
        .value("Idle", RobotState::Idle)
        .value("Servoing", RobotState::Servoing)
        .value("Picking", RobotState::Picking)
        .value("Placing", RobotState::Placing)
        .value("Error", RobotState::Error)
        .value("Scanning", RobotState::Scanning);

    py::class_<StateBuffer>(m, "StateBuffer")
        .def("read", [](const StateBuffer& buffer) { return static_cast<uint8_t>(buffer.read()); })
        .def("read_enum", &StateBuffer::read)
        .def("write", &StateBuffer::write, py::arg("state"))
        .def("write", [](StateBuffer& buffer, int state) {
            if (state != 0 && (state < 2 || state > 6)) throw py::value_error("Invalid robot state");
            buffer.write(static_cast<RobotState>(state));
        }, py::arg("state"));


    py::class_<ObjectPose>(m, "ObjectPose")
        .def(py::init<>())
        .def_readwrite("sequence_id", &ObjectPose::sequence_id)
        .def_readwrite("timestamp_image", &ObjectPose::timestamp_image)
        .def_readwrite("timestamp_detected", &ObjectPose::timestamp_detected)
        .def_readwrite("tracker_id", &ObjectPose::tracker_id)
        .def_readwrite("valid", &ObjectPose::valid)
        .def_property("pose", [](const ObjectPose& object) {
            py::array_t<double> result({4, 4});
            std::memcpy(result.mutable_data(), object.pose, sizeof(object.pose));
            return result;
        },
        [](ObjectPose& object, py::array_t<double, py::array::c_style | py::array::forcecast> value) {
            if (value.ndim() != 2 || value.shape(0) != 4 || value.shape(1) != 4) {
                throw py::value_error("pose must have shape (4, 4)");
            }
            std::memcpy(object.pose, value.data(), sizeof(object.pose));
        }
    );
    py::class_<TrackerBuffer>(m, "TrackBuffer")
        .def("read", &TrackerBuffer::read)
        .def("write", &TrackerBuffer::write, py::arg("object_pose"))
        .def("write_segmentation", [](TrackerBuffer& buffer, uint64_t sequence, uint64_t timestamp,
              py::array_t<int64_t, py::array::c_style | py::array::forcecast> ids,
              py::array_t<float, py::array::c_style | py::array::forcecast> scores,
              py::array_t<float, py::array::c_style | py::array::forcecast> boxes,
              py::array_t<uint8_t, py::array::c_style | py::array::forcecast> masks,
              py::array_t<uint8_t, py::array::c_style | py::array::forcecast> occluded) {
            if (ids.ndim() != 1 || scores.ndim() != 1 || boxes.ndim() != 2 || masks.ndim() != 3 ||
                scores.shape(0) != ids.shape(0) || boxes.shape(0) != ids.shape(0) || boxes.shape(1) != 4 ||
                masks.shape(0) != ids.shape(0) || masks.shape(1) != CameraConfigs::HEIGHT || masks.shape(2) != CameraConfigs::WIDTH ||
                occluded.ndim() != 1 || occluded.shape(0) != ids.shape(0))
                throw py::value_error("Expected ids[N], scores[N], bboxes[N,4], masks[N,530,848]");
            buffer.write_segmentation(sequence, timestamp, ids.shape(0), ids.data(), scores.data(), boxes.data(), masks.data(), occluded.data());
        })
        .def("read_segmentation", [](const TrackerBuffer& buffer) {
            auto data = std::make_unique<Segmentation>();
            buffer.read_segmentation(*data);
            py::ssize_t n = data->count;
            py::array_t<int64_t> ids({n});
            py::array_t<float> scores({n});
            py::array_t<uint8_t> occluded({n});
            py::array_t<float> boxes({n, py::ssize_t{4}});
            py::array_t<uint8_t> masks({n, py::ssize_t{530}, py::ssize_t{848}});
            std::memcpy(ids.mutable_data(), data->tracker_ids, n * sizeof(int64_t));
            std::memcpy(scores.mutable_data(), data->scores, n * sizeof(float));
            std::memcpy(occluded.mutable_data(), data->occluded, n);
            std::memcpy(boxes.mutable_data(), data->bboxes, n * sizeof(data->bboxes[0]));
            std::memcpy(masks.mutable_data(), data->masks, n * sizeof(data->masks[0]));
            py::dict result;
            result["sequence_id"] = data->sequence_id;
            result["timestamp_image"] = data->timestamp_image;
            result["tracker_ids"] = ids;
            result["scores"] = scores;
            result["occluded"] = occluded;
            result["bboxes"] = boxes;
            result["masks"] = masks;
            return result;
        });


    // ------------------------------------
    // MapBuffer
    // ------------------------------------
    py::enum_<VoxelState>(m, "VoxelState")
        .value("Unknown", VoxelState::Unknown)
        .value("Free", VoxelState::Free)
        .value("Occupied", VoxelState::Occupied);

    py::class_<MapData>(m, "MapData")
        .def(py::init<>())
        .def_readwrite("sequence_id", &MapData::sequence_id)
        .def_readwrite("timestamp_image", &MapData::timestamp_image)
        .def_property("voxels", [](const MapData& data) {
            py::array_t<uint8_t> voxels({
                py::ssize_t{MapConfigs::SIZE_Z}, py::ssize_t{MapConfigs::SIZE_Y},
                py::ssize_t{MapConfigs::SIZE_X}});
            std::memcpy(voxels.mutable_data(), data.voxels, sizeof(data.voxels));
            return voxels;
        }, [](MapData& data, py::array_t<uint8_t, py::array::c_style | py::array::forcecast> voxels) {
            if (voxels.ndim() != 3 || voxels.shape(0) != MapConfigs::SIZE_Z ||
                voxels.shape(1) != MapConfigs::SIZE_Y || voxels.shape(2) != MapConfigs::SIZE_X) {
                throw py::value_error("voxels must have shape (SIZE_Z, SIZE_Y, SIZE_X)");
            }
            std::memcpy(data.voxels, voxels.data(), sizeof(data.voxels));
        });

    py::class_<MapBuffer>(m, "MapBuffer")
        .def("read", [](const MapBuffer& buffer) {
            auto data = std::make_unique<MapData>();
            buffer.read(*data);
            return data;
        })
        .def("write", &MapBuffer::write, py::arg("map"));

    py::class_<PickingCellBuffer>(m, "PickingCellBuffer")
        .def("read", [](const PickingCellBuffer& buffer) {
            auto data = buffer.read();
            py::list regions;
            for (size_t i = 0; i < data.picking_cell_count; ++i) {
                const auto& cell = data.picking_cells[i];
                py::list points;
                for (size_t j = 0; j < cell.point_count; ++j)
                    points.append(py::make_tuple(cell.points[j].x, cell.points[j].y, cell.points[j].z));
                py::dict region; region["id"] = cell.id; region["polygon_xyz_m"] = points;
                regions.append(region);
            }
            py::dict result; result["revision"] = data.revision; result["regions"] = regions;
            return result;
        })
        .def("write", [](PickingCellBuffer& buffer, py::list regions) {
            if (regions.size() > MapConfigs::MAX_NUM_PICKING_CELLS) throw py::value_error("Too many cells");
            PickingCellData data{}; data.picking_cell_count = regions.size(); std::set<uint32_t> ids;
            for (size_t i = 0; i < regions.size(); ++i) {
                auto region = py::cast<py::dict>(regions[i]); auto& cell = data.picking_cells[i];
                cell.id = py::cast<uint32_t>(region["id"]);
                if (!cell.id || !ids.insert(cell.id).second) throw py::value_error("Cell IDs must be positive and unique");
                auto points = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(region["polygon_xyz_m"]);
                if (!points || points.ndim() != 2 || points.shape(1) != 3 || points.shape(0) < 3 || points.shape(0) > MapConfigs::MAX_NUM_PICKING_CELL_POINTS)
                    throw py::value_error("Cell points must have shape [3..MAX_NUM_PICKING_CELL_POINTS, 3]");
                cell.point_count = points.shape(0); auto values = points.unchecked<2>();
                for (size_t j = 0; j < cell.point_count; ++j) {
                    double x = values(j, 0), y = values(j, 1), z = values(j, 2);
                    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) throw py::value_error("Cell coordinates must be finite");
                    cell.points[j] = {x, y, z};
                }
            }
            buffer.write(data);
        });

    py::class_<ObjectBuffer>(m, "ObjectBuffer")
        .def("read", [](const ObjectBuffer& buffer) {
            auto data = std::make_unique<ObjectsData>(); buffer.read(*data);
            py::list objects;
            for (size_t i = 0; i < data->object_count; ++i) {
                const auto& obj = data->objects[i]; py::dict result;
                result["object_id"] = obj.object_id;
                result["picking_cell_id"] = obj.picking_cell_valid ? py::cast(obj.picking_cell_id) : py::none();
                py::array_t<double> pose({4, 4}); std::memcpy(pose.mutable_data(), obj.object_tf, sizeof(obj.object_tf));
                result["pose"] = pose; result["rotation_valid"] = obj.rotation_valid; result["confidence"] = obj.confidence;
                result["observed"] = obj.observed; result["in_view"] = obj.in_view; result["pose_updated"] = obj.pose_updated; result["last_seen_timestamp_image"] = obj.last_seen_timestamp_image;
                py::list voxels, colors;
                for (size_t j = 0; j < obj.voxel_count; ++j) {
                    voxels.append(py::make_tuple(obj.voxels[j].x, obj.voxels[j].y, obj.voxels[j].z));
                    colors.append(py::make_tuple(obj.voxel_colors[j][0], obj.voxel_colors[j][1], obj.voxel_colors[j][2]));
                }
                result["voxel_colors_rgb"] = colors; result["voxel_coordinates"] = voxels; objects.append(result);
            }
            py::dict result; result["sequence_id"] = data->sequence_id; result["timestamp_image"] = data->timestamp_image; result["objects"] = objects;
            return result;
        })
        .def("write", [](ObjectBuffer& buffer, uint64_t sequence, uint64_t timestamp, py::list objects) {
            if (objects.size() > MapConfigs::MAX_NUM_OBJECTS) throw py::value_error("Too many objects");
            auto data = std::make_unique<ObjectsData>(); data->sequence_id = sequence; data->timestamp_image = timestamp; data->object_count = objects.size();
            std::set<uint64_t> ids;
            for (size_t i = 0; i < objects.size(); ++i) {
                auto value = py::cast<py::dict>(objects[i]); auto& obj = data->objects[i];
                obj.object_id = py::cast<uint64_t>(value["object_id"]);
                if (!obj.object_id || !ids.insert(obj.object_id).second) throw py::value_error("Object IDs must be positive and unique");
                if (!value["picking_cell_id"].is_none()) { obj.picking_cell_id = py::cast<uint32_t>(value["picking_cell_id"]); obj.picking_cell_valid = true; }
                auto pose = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(value["pose"]);
                if (!pose || pose.ndim() != 2 || pose.shape(0) != 4 || pose.shape(1) != 4) throw py::value_error("pose must have shape [4, 4]");
                for (size_t j = 0; j < 16; ++j) if (!std::isfinite(pose.data()[j])) throw py::value_error("pose must be finite");
                std::memcpy(obj.object_tf, pose.data(), sizeof(obj.object_tf));
                obj.rotation_valid = py::cast<bool>(value["rotation_valid"]);
                obj.observed = value.contains("observed") ? py::cast<bool>(value["observed"]) : true;
                obj.in_view = value.contains("in_view") ? py::cast<bool>(value["in_view"]) : false;
                obj.pose_updated = value.contains("pose_updated") ? py::cast<bool>(value["pose_updated"]) : false;
                obj.last_seen_timestamp_image = value.contains("last_seen_timestamp_image") ? py::cast<uint64_t>(value["last_seen_timestamp_image"]) : timestamp;
                obj.confidence = py::cast<double>(value["confidence"]);
                if (!std::isfinite(obj.confidence) || obj.confidence < 0 || obj.confidence > 1) throw py::value_error("confidence must be in [0, 1]");
                py::sequence voxels = py::cast<py::sequence>(value["voxel_coordinates"]);
                if (voxels.size() > MapConfigs::MAX_NUM_OBJECT_VOXELS) throw py::value_error("Too many object voxels");
                obj.voxel_count = voxels.size();
                py::sequence colors = value.contains("voxel_colors_rgb") ? py::cast<py::sequence>(value["voxel_colors_rgb"]) : py::sequence();
                if (colors && colors.size() != voxels.size()) throw py::value_error("Voxel colors count mismatch");
                for (size_t j = 0; j < obj.voxel_count; ++j) {
                    auto xyz = py::cast<std::array<int32_t, 3>>(voxels[j]);
                    if (xyz[0] < 0 || xyz[0] >= MapConfigs::SIZE_X || xyz[1] < 0 || xyz[1] >= MapConfigs::SIZE_Y || xyz[2] < 0 || xyz[2] >= MapConfigs::SIZE_Z)
                        throw py::value_error("Object voxel outside map");
                    obj.voxels[j] = {xyz[0], xyz[1], xyz[2]};
                    if (colors) { auto rgb = py::cast<std::array<uint8_t, 3>>(colors[j]); std::memcpy(obj.voxel_colors[j], rgb.data(), 3); }
                }
            }
            buffer.write(*data);
        });

    py::enum_<MappingMode>(m, "MappingMode")
        .value("Static", MappingMode::Static)
        .value("Dynamic", MappingMode::Dynamic)
        .value("Idle", MappingMode::Idle);

    py::class_<MappingControlBuffer>(m, "MappingControlBuffer")
        .def("read", [](const MappingControlBuffer& buffer) { return static_cast<uint8_t>(buffer.read()); })
        .def("read_enum", &MappingControlBuffer::read)
        .def("push_command", &MappingControlBuffer::push_command)
        .def("pop_command", &MappingControlBuffer::pop_command)
        .def("push_picked_object", &MappingControlBuffer::push_picked_object)
        .def("pop_picked_object", &MappingControlBuffer::pop_picked_object)
        .def("write", &MappingControlBuffer::write, py::arg("mode"))
        .def("write", [](MappingControlBuffer& buffer, int mode) {
            if (mode != 0 && mode != 1 && mode != 2) throw py::value_error("Mapping mode must be 0 (static), 1 (dynamic), or 2 (idle)");
            buffer.write(static_cast<MappingMode>(mode));
        });

    py::class_<MapViewBuffer>(m, "MapViewBuffer")
        .def("write", [](MapViewBuffer& buffer, uint64_t seq, uint64_t timestamp,
                         py::object transform, py::bytes points_data, py::bytes summary_data) {
            auto points = static_cast<std::string>(points_data);
            auto summary = static_cast<std::string>(summary_data);
            py::array_t<double, py::array::c_style | py::array::forcecast> pose;
            bool valid = !transform.is_none();
            if (valid) {
                pose = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(transform);
                if (!pose || pose.ndim() != 2 || pose.shape(0) != 4 || pose.shape(1) != 4)
                    throw py::value_error("pose must have shape [4, 4]");
            }
            buffer.write(seq, timestamp, valid ? pose.data() : nullptr, valid,
                         points.data(), points.size(), summary.data(), summary.size());
        })
        .def("read_points", [](const MapViewBuffer& buffer) {
            return buffer.read([](const MapViewSlot& slot) { return py::bytes(reinterpret_cast<const char*>(slot.points), slot.point_bytes); });
        })
        .def("read_summary", [](const MapViewBuffer& buffer) {
            return buffer.read([](const MapViewSlot& slot) { return py::bytes(slot.summary, slot.summary_bytes); });
        })
        .def("read_pose", [](const MapViewBuffer& buffer) {
            return buffer.read([](const MapViewSlot& slot) -> py::object {
                if (!slot.pose_valid) return py::none();
                py::array_t<double> pose({4, 4});
                std::memcpy(pose.mutable_data(), slot.pose, sizeof(slot.pose));
                py::dict result; result["transform"] = pose; result["sequence_id"] = slot.sequence_id; result["timestamp_us"] = slot.timestamp_us;
                return result;
            });
        });

    // ------------------------------------
    // SystemShm
    // ------------------------------------
    py::class_<SystemShm>(m, "SystemShm")
        .def(
            py::init<std::string, bool, std::string, int>(),
            py::arg("shm_name"),
            py::arg("is_owner") = false,
            py::arg("client_name") = "PythonClient",
            py::arg("timeout_ms") = 5000
        )
        .def("pose", &SystemShm::pose, py::keep_alive<0, 1>())
        .def("state", &SystemShm::state, py::keep_alive<0, 1>())
        .def("track", &SystemShm::track, py::keep_alive<0, 1>())
        .def("camera", &SystemShm::camera, py::keep_alive<0, 1>())
        .def("map", &SystemShm::map, py::keep_alive<0, 1>())
        .def("picking_cells", &SystemShm::picking_cells, py::keep_alive<0, 1>())
        .def("objects", &SystemShm::objects, py::keep_alive<0, 1>())
        .def("mapping_control", &SystemShm::mapping_control, py::keep_alive<0, 1>())
        .def("map_view", &SystemShm::map_view, py::keep_alive<0, 1>());
}
