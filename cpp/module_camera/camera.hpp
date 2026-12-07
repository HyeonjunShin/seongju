#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include "ObSensor.hpp"

class Camera {
public:
    // presetPath is relative to the process working directory; empty skips loading.
    Camera(int width, int height, int fps, const std::string& presetPath, bool alignMode = false);
    ~Camera();

    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;

    void start();
    void stop();
    // May return nullptr on timeout, or a FrameSet missing a stream.
    // Retain the returned frames while using their raw data buffers.
    bool read(uint64_t *timestamp_color, uint8_t *color, uint64_t *timestamp_depth, uint16_t *depth, uint32_t timeoutMs = 1000);
    void checkIntrinsicParams();
    void checkParameters();

private:
    size_t mWidth;
    size_t mHeight;
    ob::Pipeline pipe_;
    std::shared_ptr<ob::Device> device_;
    std::shared_ptr<ob::Config> config_;
    bool started_ = false;
};
