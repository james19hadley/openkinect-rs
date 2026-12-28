cmake_minimum_required(VERSION 3.20)

project(openkinect_ffi
    VERSION 0.2.1
    DESCRIPTION "C11 and C++20 FFI bindings for openkinect (Kinect v1 and v2)"
    LANGUAGES C CXX
)

include(GNUInstallDirs)

option(OPENKINECT_FFI_BUILD_SHARED "Link shared openkinect_ffi library (OFF for static)" ON)
option(OPENKINECT_FFI_RELEASE "Build openkinect-ffi via Cargo in release profile" ON)
option(OPENKINECT_FFI_NO_DEFAULT_FEATURES "Pass --no-default-features to Cargo" OFF)
set(OPENKINECT_FFI_FEATURES "" CACHE STRING "Comma-separated Cargo features for openkinect-ffi")
set(OPENKINECT_FFI_TARGET_CPU "" CACHE STRING "Optional rustc -C target-cpu value (empty = portable binary with runtime SIMD dispatch)")
set(OPENKINECT_FFI_CARGO_TARGET_DIR "" CACHE PATH "Cargo target directory (defaults to CARGO_TARGET_DIR or workspace target)")
option(OPENKINECT_FFI_BUILD_TESTS "Build and register C11 and C++20 CTest smoke/replay tests" OFF)

find_program(OPENKINECT_FFI_CARGO_EXECUTABLE cargo REQUIRED)
find_package(Threads REQUIRED)

if(OPENKINECT_FFI_CARGO_TARGET_DIR)
    set(_ok_target_dir "${OPENKINECT_FFI_CARGO_TARGET_DIR}")
elseif(DEFINED ENV{CARGO_TARGET_DIR} AND NOT "$ENV{CARGO_TARGET_DIR}" STREQUAL "")
    set(_ok_target_dir "$ENV{CARGO_TARGET_DIR}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../Cargo.toml")
    get_filename_component(_ok_target_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../target" ABSOLUTE)
else()
    set(_ok_target_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo-target")
endif()

if(OPENKINECT_FFI_RELEASE)
    set(_ok_profile "release")
else()
    set(_ok_profile "debug")
endif()
set(OPENKINECT_FFI_PROFILE_DIR "${_ok_target_dir}/${_ok_profile}")

set(_ok_cargo_args
    build
    --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
    --target-dir "${_ok_target_dir}"
)
if(OPENKINECT_FFI_RELEASE)
    list(APPEND _ok_cargo_args --release)
endif()
if(OPENKINECT_FFI_NO_DEFAULT_FEATURES)
    list(APPEND _ok_cargo_args --no-default-features)
endif()
if(NOT "${OPENKINECT_FFI_FEATURES}" STREQUAL "")
    list(APPEND _ok_cargo_args --features "${OPENKINECT_FFI_FEATURES}")
endif()

if(OPENKINECT_FFI_BUILD_SHARED)
    set(_ok_lib_type SHARED)
    set(_ok_lib_filename "${CMAKE_SHARED_LIBRARY_PREFIX}openkinect_ffi${CMAKE_SHARED_LIBRARY_SUFFIX}")
else()
    set(_ok_lib_type STATIC)
    set(_ok_lib_filename "${CMAKE_STATIC_LIBRARY_PREFIX}openkinect_ffi${CMAKE_STATIC_LIBRARY_SUFFIX}")
endif()
set(OPENKINECT_FFI_LIB_PATH "${OPENKINECT_FFI_PROFILE_DIR}/${_ok_lib_filename}")

set(_ok_byproducts "${OPENKINECT_FFI_LIB_PATH}")
if(WIN32 AND OPENKINECT_FFI_BUILD_SHARED)
    set(_ok_implib_path "${OPENKINECT_FFI_PROFILE_DIR}/openkinect_ffi.dll.lib")
    list(APPEND _ok_byproducts "${_ok_implib_path}")
endif()

file(GLOB_RECURSE _ok_rust_sources CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.rs"
    "${CMAKE_CURRENT_SOURCE_DIR}/../openkinect/Cargo.toml"
    "${CMAKE_CURRENT_SOURCE_DIR}/../openkinect/src/*.rs"
    "${CMAKE_CURRENT_SOURCE_DIR}/../freenect/Cargo.toml"
    "${CMAKE_CURRENT_SOURCE_DIR}/../freenect/src/*.rs"
    "${CMAKE_CURRENT_SOURCE_DIR}/../freenect2/Cargo.toml"
    "${CMAKE_CURRENT_SOURCE_DIR}/../freenect2/src/*.rs"
    "${CMAKE_CURRENT_SOURCE_DIR}/../freenect2/src/*.wgsl"
)

set(_ok_cargo_cmd "${OPENKINECT_FFI_CARGO_EXECUTABLE}" ${_ok_cargo_args})
if(NOT "${OPENKINECT_FFI_TARGET_CPU}" STREQUAL "")
    if(DEFINED ENV{RUSTFLAGS} AND NOT "$ENV{RUSTFLAGS}" STREQUAL "")
        set(_ok_rustflags "$ENV{RUSTFLAGS} -C target-cpu=${OPENKINECT_FFI_TARGET_CPU}")
    else()
        set(_ok_rustflags "-C target-cpu=${OPENKINECT_FFI_TARGET_CPU}")
    endif()
    set(_ok_cargo_cmd
        "${CMAKE_COMMAND}" -E env "RUSTFLAGS=${_ok_rustflags}"
        "${OPENKINECT_FFI_CARGO_EXECUTABLE}" ${_ok_cargo_args}
    )
endif()

add_custom_command(
    OUTPUT ${_ok_byproducts}
    COMMAND ${_ok_cargo_cmd}
    DEPENDS ${_ok_rust_sources}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Building openkinect-ffi (${_ok_profile}) via Cargo"
    VERBATIM
)

add_custom_target(openkinect_ffi_cargo_build ALL
    DEPENDS "${OPENKINECT_FFI_LIB_PATH}"
)

set(_ok_link_libs "")
set(_ok_libs_private_list "")
if(UNIX)
    list(APPEND _ok_link_libs Threads::Threads ${CMAKE_DL_LIBS} m)
    list(APPEND _ok_libs_private_list "-lpthread" "-ldl" "-lm")
endif()

set(_ok_uses_rusb OFF)
if(NOT OPENKINECT_FFI_NO_DEFAULT_FEATURES OR OPENKINECT_FFI_FEATURES MATCHES "(^|[,; ])rusb([,; ]|$)")
    set(_ok_uses_rusb ON)
endif()

if(_ok_uses_rusb AND UNIX AND NOT APPLE)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(OPENKINECT_LIBUSB QUIET libusb-1.0)
    endif()
    if(OPENKINECT_LIBUSB_FOUND)
        list(APPEND _ok_link_libs ${OPENKINECT_LIBUSB_LIBRARIES})
        list(APPEND _ok_libs_private_list ${OPENKINECT_LIBUSB_LDFLAGS_OTHER} "-lusb-1.0")
    else()
        find_library(OPENKINECT_LIBUSB_LIBRARY NAMES usb-1.0)
        if(OPENKINECT_LIBUSB_LIBRARY)
            list(APPEND _ok_link_libs "${OPENKINECT_LIBUSB_LIBRARY}")
            list(APPEND _ok_libs_private_list "-lusb-1.0")
        endif()
    endif()
endif()
string(JOIN " " OPENKINECT_FFI_PC_LIBS_PRIVATE ${_ok_libs_private_list})

add_library(openkinect_ffi ${_ok_lib_type} IMPORTED GLOBAL)
add_dependencies(openkinect_ffi openkinect_ffi_cargo_build)

set_target_properties(openkinect_ffi PROPERTIES
    IMPORTED_LOCATION "${OPENKINECT_FFI_LIB_PATH}"
    INTERFACE_INCLUDE_DIRECTORIES "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>;$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
if(WIN32 AND OPENKINECT_FFI_BUILD_SHARED)
    set_target_properties(openkinect_ffi PROPERTIES IMPORTED_IMPLIB "${_ok_implib_path}")
endif()
if(NOT OPENKINECT_FFI_BUILD_SHARED AND _ok_link_libs)
    set_target_properties(openkinect_ffi PROPERTIES INTERFACE_LINK_LIBRARIES "${_ok_link_libs}")
endif()

add_library(openkinect::ffi ALIAS openkinect_ffi)

# Installed pkg-config file
set(OPENKINECT_FFI_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
set(OPENKINECT_FFI_PC_LIBDIR "\${prefix}/${CMAKE_INSTALL_LIBDIR}")
set(OPENKINECT_FFI_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/openkinect-ffi.pc.in"
    "${CMAKE_CURRENT_BINARY_DIR}/openkinect-ffi.pc"
    @ONLY
)

# Uninstalled pkg-config file for direct build-tree / Caldera integration
set(OPENKINECT_FFI_PC_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}")
set(OPENKINECT_FFI_PC_LIBDIR "${OPENKINECT_FFI_PROFILE_DIR}")
set(OPENKINECT_FFI_PC_INCLUDEDIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/openkinect-ffi.pc.in"
    "${CMAKE_CURRENT_BINARY_DIR}/openkinect-ffi-uninstalled.pc"
    @ONLY
)

install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/include/openkinect.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/openkinect.hpp"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(FILES "${OPENKINECT_FFI_LIB_PATH}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/openkinect-ffi.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)

if(OPENKINECT_FFI_BUILD_TESTS)
    enable_testing()

    add_executable(openkinect_ffi_c11_smoke "${CMAKE_CURRENT_SOURCE_DIR}/tests/c11_smoke.c")
    set_target_properties(openkinect_ffi_c11_smoke PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
        BUILD_RPATH "${OPENKINECT_FFI_PROFILE_DIR}"
    )
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(openkinect_ffi_c11_smoke PRIVATE -Wall -Wextra -Werror -pedantic)
    endif()
    target_link_libraries(openkinect_ffi_c11_smoke PRIVATE openkinect::ffi)
    add_test(NAME openkinect_ffi_c11_smoke COMMAND openkinect_ffi_c11_smoke)

    add_executable(openkinect_ffi_cpp20_replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp20_replay.cpp")
    set_target_properties(openkinect_ffi_cpp20_replay PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${OPENKINECT_FFI_PROFILE_DIR}"
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(openkinect_ffi_cpp20_replay PRIVATE -Wall -Wextra -Werror -pedantic)
    endif()
    target_link_libraries(openkinect_ffi_cpp20_replay PRIVATE openkinect::ffi)
    add_test(NAME openkinect_ffi_cpp20_replay COMMAND openkinect_ffi_cpp20_replay)
endif()
