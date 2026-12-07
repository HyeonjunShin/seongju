#include "camera.hpp"
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <opencv2/opencv.hpp>
#include "constant.hpp"

Camera::Camera(int width, int height, int fps, const std::string& presetPath, bool alignMode)
    : mWidth(width), mHeight(height), device_(pipe_.getDevice()), config_(std::make_shared<ob::Config>()) {
    auto colorProfiles = pipe_.getStreamProfileList(OB_SENSOR_COLOR);
    auto depthProfiles = pipe_.getStreamProfileList(OB_SENSOR_DEPTH);
    config_->enableStream(colorProfiles->getVideoStreamProfile(width, height, OB_FORMAT_MJPG, fps));
    config_->enableStream(depthProfiles->getVideoStreamProfile(width, height, OB_FORMAT_Y16, fps));
    config_->setAlignMode(alignMode ? ALIGN_D2C_HW_MODE : ALIGN_D2C_SW_MODE);
    if (!presetPath.empty()) {
        device_->loadPresetFromJsonFile(presetPath.c_str());
    }
    
    pipe_.enableFrameSync();

}

Camera::~Camera() {
    try {
        stop();
    } catch (const std::exception& e) {
        std::cerr << "Camera stop failed: " << e.what() << '\n';
    }
}

void Camera::start() {
    if (!started_) {
        pipe_.start(config_);
        checkParameters();
        checkIntrinsicParams();

        started_ = true;
    }
}

void Camera::stop() {
    if (started_) {
        pipe_.stop();
        started_ = false;
    }
}

bool Camera::read(
        uint64_t *timestamp_color, 
        uint8_t *color, 
        uint64_t* timestamp_depth, 
        uint16_t *depth, 
        uint32_t timeoutMs) {
    if (!started_) {
        throw std::logic_error("Call Camera::start() before read()");
    }
    auto frameSet = pipe_.waitForFrameset(timeoutMs);
    if (!frameSet) {
        return false;
    }
    auto colorFrame = frameSet->getColorFrame();
    auto depthFrame = frameSet->getDepthFrame();
    if (!colorFrame || !depthFrame){
        return false;
    }
    
    // MJPEG compressed data
    cv::Mat encoded(1, colorFrame->getDataSize(), CV_8UC1, colorFrame->getData());
    // MJPEG -> BGR
    cv::Mat decoded = cv::imdecode(encoded, cv::IMREAD_COLOR);

    if (decoded.empty()) {
        return false;
    }
    if (decoded.cols != mWidth ||
        decoded.rows != mHeight) {
        return false;
    }
    if (!decoded.isContinuous()) {
        return false;
    }
    cv::Mat rgb( mHeight, mWidth, CV_8UC3, color);
    cv::cvtColor(decoded, rgb, cv::COLOR_BGR2RGB);
    // std::memcpy(color, decoded.data, mWidth * mHeight * 3);

    const size_t depthSize = depthFrame->getDataSize();

    std::memcpy( depth, depthFrame->getData(), depthSize);

    *timestamp_color = colorFrame->getGlobalTimeStampUs();
    *timestamp_depth = depthFrame->getGlobalTimeStampUs();

    return true;
}

void Camera::checkIntrinsicParams() {
    OBCameraParam cameraParam = pipe_.getCameraParam();
    std::cout << "RGB Intrinsic Parameters: " << std::endl;
    std::cout << "fx: " << cameraParam.rgbIntrinsic.fx << std::endl;
    std::cout << "fy: " << cameraParam.rgbIntrinsic.fy << std::endl;
    std::cout << "cx: " << cameraParam.rgbIntrinsic.cx << std::endl;
    std::cout << "cy: " << cameraParam.rgbIntrinsic.cy << std::endl;
    
    const auto& colorDist = cameraParam.rgbDistortion;
    std::cout << "distortion model: " << colorDist.model << '\n';
    std::cout << "k1: " << colorDist.k1 << '\n';
    std::cout << "k2: " << colorDist.k2 << '\n';
    std::cout << "k3: " << colorDist.k3 << '\n';
    std::cout << "k4: " << colorDist.k4 << '\n';
    std::cout << "k5: " << colorDist.k5 << '\n';
    std::cout << "k6: " << colorDist.k6 << '\n';
    std::cout << "p1: " << colorDist.p1 << '\n';
    std::cout << "p2: " << colorDist.p2 << '\n';
    std::cout << std::endl;

    std::cout << "Depth Intrinsic Parameters: " << std::endl;
    std::cout << "fx: " << cameraParam.depthIntrinsic.fx << std::endl;
    std::cout << "fy: " << cameraParam.depthIntrinsic.fy << std::endl;
    std::cout << "cx: " << cameraParam.depthIntrinsic.cx << std::endl;
    std::cout << "cy: " << cameraParam.depthIntrinsic.cy << std::endl;
    std::cout << std::endl;

    const auto& depthDist = cameraParam.depthDistortion;
    std::cout << "distortion model: " << depthDist.model << '\n';
    std::cout << "k1: " << depthDist.k1 << '\n';
    std::cout << "k2: " << depthDist.k2 << '\n';
    std::cout << "k3: " << depthDist.k3 << '\n';
    std::cout << "k4: " << depthDist.k4 << '\n';
    std::cout << "k5: " << depthDist.k5 << '\n';
    std::cout << "k6: " << depthDist.k6 << '\n';
    std::cout << "p1: " << depthDist.p1 << '\n';
    std::cout << "p2: " << depthDist.p2 << '\n';
    std::cout << std::endl;

}


enum class PropertyType { Bool, Float, Int };

struct CheckParam {
    const char* label;
    OBPropertyID id;
    PropertyType type;
};

const CheckParam check_params[] = {
    {"color_auto_exposure", OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, PropertyType::Bool},
    {"color_auto_white_balance", OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL, PropertyType::Bool},
    {"color_backlight_compensation", OB_PROP_COLOR_BACKLIGHT_COMPENSATION_INT, PropertyType::Int},
    {"color_brightness", OB_PROP_COLOR_BRIGHTNESS_INT, PropertyType::Int},
    {"color_contrast", OB_PROP_COLOR_CONTRAST_INT, PropertyType::Int},
    {"color_exposure_time", OB_PROP_COLOR_EXPOSURE_INT, PropertyType::Int},
    {"color_gain", OB_PROP_COLOR_GAIN_INT, PropertyType::Int},
    {"color_gamma", OB_PROP_COLOR_GAMMA_INT, PropertyType::Int},
    {"color_hue", OB_PROP_COLOR_HUE_INT, PropertyType::Int},
    {"color_power_line_frequency", OB_PROP_COLOR_POWER_LINE_FREQUENCY_INT, PropertyType::Int},
    {"color_saturation", OB_PROP_COLOR_SATURATION_INT, PropertyType::Int},
    {"color_sharpness", OB_PROP_COLOR_SHARPNESS_INT, PropertyType::Int},
    {"color_white_balance", OB_PROP_COLOR_WHITE_BALANCE_INT, PropertyType::Int},
    {"depth_auto_exposure", OB_PROP_DEPTH_AUTO_EXPOSURE_BOOL, PropertyType::Bool},
    {"depth_exposure_time", OB_PROP_DEPTH_EXPOSURE_INT, PropertyType::Int},
    {"depth_gain", OB_PROP_DEPTH_GAIN_INT, PropertyType::Int},
    {"laser_state", OB_PROP_LASER_CONTROL_INT, PropertyType::Int},
    {"laser_power_level", OB_PROP_LASER_POWER_LEVEL_CONTROL_INT, PropertyType::Int},
    {"HW_align", OB_PROP_DEPTH_ALIGN_HARDWARE_BOOL, PropertyType::Bool},
    {"depth_unit_flexible_adjustment", OB_PROP_DEPTH_UNIT_FLEXIBLE_ADJUSTMENT_FLOAT, PropertyType::Float}
};

void Camera::checkParameters() {
    for (const auto& param : check_params) {
        std::ostringstream value;

        try {
            switch (param.type) {
                case PropertyType::Bool:
                    value << (device_->getBoolProperty(param.id) ? "True" : "False");
                    break;
                case PropertyType::Float:
                    value << device_->getFloatProperty(param.id);
                    break;
                case PropertyType::Int:
                    value << device_->getIntProperty(param.id);
                    break;
            }
        } catch (const ob::Error&) {
            value << "[조회 실패 / 지원하지 않는 프로퍼티]";
        }

        std::cout << " ▶ " << std::left << std::setw(30) << param.label
                  << " : " << value.str() << '\n';
    }
}

