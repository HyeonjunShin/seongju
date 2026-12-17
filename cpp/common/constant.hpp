#pragma once
#include <cstddef>

namespace CameraConfigs{
    inline constexpr size_t WIDTH = 848;
    inline constexpr size_t HEIGHT = 530;
    inline constexpr size_t FPS = 60;
}

namespace MapConfigs {
    inline constexpr double MIN[] = {0.0, -1.5, -0.6};
    inline constexpr double MAX[] = {1.5,  1.5,  0.4};
    inline constexpr double RESOLUTION = 0.01;  // m

    constexpr size_t cells(size_t axis) {
        return static_cast<size_t>(
            (MAX[axis] - MIN[axis]) / RESOLUTION + 0.5
        );
    }

    inline constexpr size_t SIZE_X = cells(0);
    inline constexpr size_t SIZE_Y = cells(1);
    inline constexpr size_t SIZE_Z = cells(2);
}

namespace ShmConfigs {
    inline constexpr const char* SHM_NAME = "SystemShm";
    inline constexpr size_t COLOR_SIZE = CameraConfigs::WIDTH * CameraConfigs::HEIGHT * 3;
    inline constexpr size_t DEPTH_SIZE = CameraConfigs::WIDTH * CameraConfigs::HEIGHT;
    inline constexpr size_t SLOT_COUNT = 4;
    inline constexpr size_t MAX_OBJECTS = 20;
    inline constexpr size_t POSE_COUNT = 100;
    inline constexpr size_t MAX_TRACKED_OBJECTS = 20;


    struct alignas(8) FrameData {
        uint64_t timestamp_color;              // based on pc time [us]
        uint64_t timestamp_depth;              // based on pc time [us]
        uint8_t color_data[COLOR_SIZE];        // color image [RGB]
        float depth_data[DEPTH_SIZE];          // depth image [m]
    };

    struct alignas(8) PoseData {
        uint64_t timestamp;                    // based on pc time [us]
        double position[3];                    // position of the flange [x,y,z/m]
        double orientation[3];                 // rotation of the flange [ZYZ/degree], Rz(a) * Ry(b) * Rz(c)
    };

    struct alignas(8) DetectData {
        uint64_t timestamp;                    // based on pc time [us]
        uint32_t object_count;                 // number of detected objects
        struct Object {
            double TF[4][4];                   // transformation matrix, translation based on the robot coordinates [m]
        } objects[MAX_OBJECTS];                // maximum 20 objects
    };

    struct alignas(8) TrackedObject {
        uint32_t track_id;                     // tracking ID
        uint64_t timestamp_observed;           // time of the captured frame [us]
        uint64_t timestamp_state;              // time of the prediction [us]
        uint32_t n_observations;               // number of observations 
        double velocity[3];                    // velocity in the robot coordinates [m/s]
        double position[3];                    // position in the robot coordinates [m]
        double orientation[3];                 // orientation in the robot coordinates [ZYZ/degree], Rz(a) * Ry(b) * Rz(c)
    };

    struct MappingData {
        uint64_t timestamp;   
        uint32_t object_count;
        TrackedObject objects[MAX_TRACKED_OBJECTS];
    };


}