cmake_minimum_required(VERSION 3.20)
project(SystemShm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BUILD_SYSTEM_SHM_WHEEL "Build and install the system_shm_py Python module only" OFF)

if(BUILD_SYSTEM_SHM_WHEEL)
    # pip install 시: common과 shared_memory_module만 로드
    add_subdirectory(cpp/common)
    add_subdirectory(cpp/module_shared_memory)
    return()
endif()

set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_CLOUD_CLIENT OFF CACHE BOOL "" FORCE)
set(BUILD_PYTHON_MODULE OFF CACHE BOOL "" FORCE)

add_subdirectory(third_party/ruckig)

add_subdirectory(third_party)
add_subdirectory(cpp)

