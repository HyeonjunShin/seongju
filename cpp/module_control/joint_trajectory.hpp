#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <ruckig/ruckig.hpp>

// Angles in degrees, time in seconds. Does not transmit commands to the robot.
class JointTrajectory {
public:
    using Joints = std::array<double, 6>;
    struct Sample {
        Joints position;
        Joints velocity;
        Joints acceleration;
        bool finished;
    };

    JointTrajectory(double period, const Joints& position, const Joints& velocity,
                    const Joints& acceleration, const Joints& lower, const Joints& upper,
                    const Joints& max_velocity, const Joints& max_acceleration,
                    const Joints& max_jerk)
        : generator_(period), lower_(lower), upper_(upper) {
        if (!std::isfinite(period) || period < 0.002)
            throw std::invalid_argument("Control period must be at least 2 ms");
        for (size_t i = 0; i < 6; ++i) {
            if (!std::isfinite(lower[i]) || !std::isfinite(upper[i]) || lower[i] >= upper[i] ||
                !std::isfinite(position[i]) || position[i] < lower[i] || position[i] > upper[i] ||
                !std::isfinite(velocity[i]) || !std::isfinite(acceleration[i]) ||
                !std::isfinite(max_velocity[i]) || max_velocity[i] <= 0 ||
                !std::isfinite(max_acceleration[i]) || max_acceleration[i] <= 0 ||
                !std::isfinite(max_jerk[i]) || max_jerk[i] <= 0)
                throw std::invalid_argument("Invalid joint state or limits");
        }
        input_.current_position = position;
        input_.current_velocity = velocity;
        input_.current_acceleration = acceleration;
        input_.target_position = position;
        input_.target_velocity.fill(0);
        input_.target_acceleration.fill(0);
        input_.max_velocity = max_velocity;
        input_.max_acceleration = max_acceleration;
        input_.max_jerk = max_jerk;
    }

    void movej(const Joints& target) {
        for (size_t i = 0; i < 6; ++i)
            if (!std::isfinite(target[i]) || target[i] < lower_[i] || target[i] > upper_[i])
                throw std::invalid_argument("Joint target outside limits");
        input_.target_position = target;
    }

    Sample step() {
        const auto result = generator_.update(input_, output_);
        if (result != ruckig::Result::Working && result != ruckig::Result::Finished)
            throw std::runtime_error("Joint trajectory generation failed: " + std::to_string(static_cast<int>(result)));
        for (size_t i = 0; i < 6; ++i)
            if (!std::isfinite(output_.new_position[i]) || output_.new_position[i] < lower_[i] || output_.new_position[i] > upper_[i])
                throw std::runtime_error("Joint trajectory exceeds position limits");
        Sample sample{output_.new_position, output_.new_velocity, output_.new_acceleration,
                      result == ruckig::Result::Finished};
        output_.pass_to_input(input_);
        return sample;
    }
private:
    ruckig::Ruckig<6> generator_;
    ruckig::InputParameter<6> input_;
    ruckig::OutputParameter<6> output_;
    Joints lower_, upper_;
};

// First-joint test: caller supplies controller safety limits and measured start position.
class Joint1TestTrajectory {
public:
    using Joints = JointTrajectory::Joints;
    Joint1TestTrajectory(double period, const Joints& position,
                         const Joints& controller_lower, const Joints& controller_upper,
                         const Joints& max_velocity, const Joints& max_acceleration,
                         const Joints& max_jerk)
        : hold_position_(position), trajectory_(period, position, Joints{}, Joints{},
              controller_lower, controller_upper, max_velocity, max_acceleration, max_jerk) {
        if (position[0] < -30.0 || position[0] > 30.0)
            throw std::invalid_argument("First joint must start within [-30, 30] degrees");
    }
    void movej(double first_joint_degrees) {
        if (!std::isfinite(first_joint_degrees) || first_joint_degrees < -30.0 || first_joint_degrees > 30.0)
            throw std::invalid_argument("First joint test target must be within [-30, 30] degrees");
        auto target = hold_position_;
        target[0] = first_joint_degrees;
        trajectory_.movej(target);
    }
    JointTrajectory::Sample step() {
        auto sample = trajectory_.step();
        if (sample.position[0] < -30.0 || sample.position[0] > 30.0)
            throw std::runtime_error("First joint trajectory exceeds test range");
        return sample;
    }
private:
    Joints hold_position_;
    JointTrajectory trajectory_;
};
