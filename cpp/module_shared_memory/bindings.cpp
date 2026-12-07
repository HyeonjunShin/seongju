
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "system_shm.hpp"
#include "buffer_test.hpp"
#include "buffer_camera.hpp"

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
    // CameraBuffer
    // ------------------------------------
    py::class_<CameraBuffer>(m, "CameraBuffer")
        .def("read", &CameraBuffer::read)
        .def("wait_next", &CameraBuffer::wait_next,
             py::arg("last_sequence"), py::arg("timeout_ms") = 1000,
             py::call_guard<py::gil_scoped_release>(),
             "Wait for a newer frame; return the latest frame or None on timeout.");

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

    py::class_<RobotData>(m, "RobotData")
        .def_readonly("sequence_id", &RobotData::sequence_id)
        .def_readonly("source_timestamp_ns", &RobotData::source_timestamp_ns)
        .def_readonly("timestamp_us", &RobotData::timestamp_us)
        .def_readonly("pose", &RobotData::pose)
        .def_readonly("joint", &RobotData::joint);

    py::class_<RobotBuffer>(m, "RobotBuffer")
        .def("read", py::overload_cast<>(&RobotBuffer::read, py::const_))
        .def("read_history", [](const RobotBuffer &buffer) {
            std::array<RobotData, SharedRobotSlot::NUM_SLOT> history;
            const auto count = buffer.read(history);
            return std::vector<RobotData>(history.begin(), history.begin()+count);
        })
        .def("read_nearest", &RobotBuffer::read_nearest, py::arg("timestamp_us"))
        .def("read_at", &RobotBuffer::read_at, py::arg("timestamp_us"));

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
        .def("robot", &SystemShm::robot, py::keep_alive<0, 1>())
        .def(
            "camera",
            &SystemShm::camera,
            py::keep_alive<0, 1>()
        );
}
