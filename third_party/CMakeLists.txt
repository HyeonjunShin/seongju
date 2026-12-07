add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/OrbbecSDK/utils)

set(OrbbecSDK_DIR ${CMAKE_CURRENT_LIST_DIR}/OrbbecSDK/lib)
find_package(OrbbecSDK REQUIRED)
set_target_properties(ob::OrbbecSDK PROPERTIES IMPORTED_GLOBAL TRUE)