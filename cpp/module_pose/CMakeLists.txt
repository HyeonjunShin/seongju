add_library(module_robot INTERFACE)
target_include_directories(module_robot INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(module_robot INTERFACE common)


add_executable(robot main.cpp)
target_include_directories(robot PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(robot PRIVATE module_robot system_shm)
