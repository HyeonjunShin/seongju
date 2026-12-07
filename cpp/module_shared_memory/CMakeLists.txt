add_library(system_shm INTERFACE)
target_include_directories(system_shm INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(system_shm INTERFACE common)

set(Python_ROOT_DIR "${CMAKE_SOURCE_DIR}/.venv")
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
include(FetchContent)
FetchContent_Declare(
  pybind11
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG        v3.1.0
)
FetchContent_MakeAvailable(pybind11)

pybind11_add_module(system_shm_py bindings.cpp)
target_link_libraries(system_shm_py PRIVATE system_shm)
target_compile_features(system_shm_py PRIVATE cxx_std_17)

set(STUB_GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/generate_stubs.py")
set_property(TARGET system_shm_py APPEND PROPERTY LINK_DEPENDS "${STUB_GENERATOR}")
add_custom_command(
    TARGET system_shm_py
    POST_BUILD
    COMMAND ${Python_EXECUTABLE} "${STUB_GENERATOR}"
        "$<TARGET_FILE:system_shm_py>"
        "$<TARGET_FILE_DIR:system_shm_py>"
    COMMENT "Generating Python type stubs"
    VERBATIM
)

install(TARGETS system_shm_py DESTINATION .)
install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/system_shm_py.pyi"
    DESTINATION .
    OPTIONAL
)
install(
    DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/system_shm_py"
    DESTINATION .
    OPTIONAL
)

if(NOT BUILD_SYSTEM_SHM_WHEEL)
    add_executable(shm_main main.cpp)
    target_link_libraries(shm_main PRIVATE system_shm)
endif()
