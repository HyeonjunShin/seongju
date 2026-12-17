add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/OrbbecSDK/utils)

set(OrbbecSDK_DIR ${CMAKE_CURRENT_LIST_DIR}/OrbbecSDK/lib)
find_package(OrbbecSDK REQUIRED)
set_target_properties(ob::OrbbecSDK PROPERTIES IMPORTED_GLOBAL TRUE)

set(HANWAH_SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/HanwahSDK")
add_library(HanwahSDK::SDK SHARED IMPORTED GLOBAL)
set_target_properties(HanwahSDK::SDK PROPERTIES
    IMPORTED_LOCATION
        "${HANWAH_SDK_DIR}/lib/libclink_api_rpc_client.so"

    INTERFACE_INCLUDE_DIRECTORIES
        "${HANWAH_SDK_DIR}/inc"
)
