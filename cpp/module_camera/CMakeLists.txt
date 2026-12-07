add_library(module_camera STATIC camera.cpp)
target_include_directories(module_camera PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(module_camera PUBLIC ob::OrbbecSDK common)

find_package(OpenCV REQUIRED)
target_link_libraries(module_camera PUBLIC ${OpenCV_LIBS})
target_include_directories(module_camera PUBLIC ${OpenCV_INCLUDE_DIRS})

add_executable(camera main.cpp)
target_include_directories(camera PRIVATE ${CMAKE_SOURCE_DIR})
# target_link_libraries(camera PRIVATE module_camera ob_examples_utils)
target_link_libraries(camera PRIVATE module_camera system_shm)

# for linking to the python library
# set_target_properties(module_camera PROPERTIES POSITION_INDEPENDENT_CODE ON)
