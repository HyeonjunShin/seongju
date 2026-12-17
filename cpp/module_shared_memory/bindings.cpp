
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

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
    py::class_<StateBuffer>(m, "StateBuffer")
        .def("read", &StateBuffer::read)
        .def("write", &StateBuffer::write, py::arg("state"));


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
              py::array_t<uint8_t, py::array::c_style | py::array::forcecast> masks) {
            if (ids.ndim() != 1 || scores.ndim() != 1 || boxes.ndim() != 2 || masks.ndim() != 3 ||
                scores.shape(0) != ids.shape(0) || boxes.shape(0) != ids.shape(0) || boxes.shape(1) != 4 ||
                masks.shape(0) != ids.shape(0) || masks.shape(1) != CameraConfigs::HEIGHT || masks.shape(2) != CameraConfigs::WIDTH)
                throw py::value_error("Expected ids[N], scores[N], bboxes[N,4], masks[N,530,848]");
            buffer.write_segmentation(sequence, timestamp, ids.shape(0), ids.data(), scores.data(), boxes.data(), masks.data());
        })
        .def("read_segmentation", [](const TrackerBuffer& buffer) {
            auto data = std::make_unique<Segmentation>();
            buffer.read_segmentation(*data);
            py::ssize_t n = data->count;
            py::array_t<int64_t> ids({n});
            py::array_t<float> scores({n});
            py::array_t<float> boxes({n, py::ssize_t{4}});
            py::array_t<uint8_t> masks({n, py::ssize_t{530}, py::ssize_t{848}});
            std::memcpy(ids.mutable_data(), data->tracker_ids, n * sizeof(int64_t));
            std::memcpy(scores.mutable_data(), data->scores, n * sizeof(float));
            std::memcpy(boxes.mutable_data(), data->bboxes, n * sizeof(data->bboxes[0]));
            std::memcpy(masks.mutable_data(), data->masks, n * sizeof(data->masks[0]));
            py::dict result;
            result["sequence_id"] = data->sequence_id;
            result["timestamp_image"] = data->timestamp_image;
            result["tracker_ids"] = ids;
            result["scores"] = scores;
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
        .def("map", &SystemShm::map, py::keep_alive<0, 1>());
}
