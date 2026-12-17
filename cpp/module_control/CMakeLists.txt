add_executable(robot_sdk main.cpp)
target_link_libraries(robot_sdk PRIVATE HanwahSDK::SDK)

target_compile_definitions(robot_sdk PRIVATE
    PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}"
)


find_package(Threads REQUIRED)
target_compile_features(robot_sdk PRIVATE cxx_std_17)
target_link_libraries(robot_sdk PRIVATE Threads::Threads)

target_link_libraries(robot_sdk PRIVATE ruckig::ruckig)