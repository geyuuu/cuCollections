#=============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
#=============================================================================
#
# libcudf backend of the cuco Parquet persistence layer.
#
# This is a standalone CMake project on purpose: libcudf ships (and its CMake package mutates) its
# own CCCL, which must not leak into the translation units that include cuco. The backend only
# exposes the type-erased interface of <cuco/detail/parquet/backend.hpp>, built from standard
# library types and raw device pointers. It is normally configured by the top-level cuco project
# through `-DCUCO_BUILD_PARQUET=ON`, but can also be built and installed on its own.
#
# Locating libcudf:
#   * conda / source installs: put the libcudf prefix on CMAKE_PREFIX_PATH.
#   * pip wheels (libcudf-cu12 / libcudf-cu13): set CUCO_PARQUET_SITE_PACKAGES to the
#     site-packages directory holding the `libcudf` package.
#=============================================================================
cmake_minimum_required(VERSION 3.26.4 FATAL_ERROR)

project(cuco_parquet VERSION 0.0.1 LANGUAGES CXX)

set(CUCO_PARQUET_SITE_PACKAGES "" CACHE PATH
    "site-packages directory of a pip installed libcudf wheel (optional)")

set(_cuco_wheel_runtime_libs)
if(CUCO_PARQUET_SITE_PACKAGES)
  set(_sp "${CUCO_PARQUET_SITE_PACKAGES}")
  # The wheels install their CMake packages under lib64/cmake/<name>
  set(cudf_DIR "${_sp}/libcudf/lib64/cmake/cudf" CACHE PATH "")
  set(rmm_DIR "${_sp}/librmm/lib64/cmake/rmm" CACHE PATH "")
  set(rapids_logger_DIR "${_sp}/rapids_logger/lib64/cmake/rapids_logger" CACHE PATH "")
  set(nvtx3_DIR "${_sp}/librmm/lib64/cmake/nvtx3" CACHE PATH "")
  # Wheels rely on the Python package loaders to dlopen libcudf's dependencies; libcudf itself
  # only has `$ORIGIN` as RUNPATH. Record them as direct dependencies of the backend so that
  # plain C++ executables can load libcudf.
  foreach(_lib IN ITEMS "librapids_logger.so|${_sp}/rapids_logger/lib64"
                        "librmm.so|${_sp}/librmm/lib64"
                        "libnvcomp.so.5|${_sp}/nvidia/libnvcomp/lib64"
                        "libkvikio.so|${_sp}/libkvikio/lib64")
    string(REPLACE "|" ";" _lib "${_lib}")
    list(GET _lib 0 _name)
    list(GET _lib 1 _dir)
    if(EXISTS "${_dir}/${_name}")
      list(APPEND _cuco_wheel_runtime_libs "${_dir}/${_name}")
    endif()
  endforeach()
endif()

find_package(cudf REQUIRED CONFIG)
find_package(CUDAToolkit REQUIRED)

add_library(cuco_parquet SHARED backend.cpp)
add_library(cuco::parquet ALIAS cuco_parquet)

set_target_properties(cuco_parquet PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  # Only the backend interface is exported, the libcudf/CCCL instantiations stay private
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  POSITION_INDEPENDENT_CODE ON
  BUILD_RPATH_USE_ORIGIN ON)

target_include_directories(cuco_parquet PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(cuco_parquet PRIVATE cudf::cudf CUDA::cudart)
target_compile_options(cuco_parquet PRIVATE -Wall -Wextra -Werror)

if(_cuco_wheel_runtime_libs)
  set(_rpath)
  foreach(_lib IN LISTS _cuco_wheel_runtime_libs)
    get_filename_component(_dir "${_lib}" DIRECTORY)
    list(APPEND _rpath "${_dir}")
  endforeach()
  get_target_property(_cudf_lib cudf::cudf LOCATION)
  get_filename_component(_cudf_dir "${_cudf_lib}" DIRECTORY)
  list(APPEND _rpath "${_cudf_dir}")
  list(REMOVE_DUPLICATES _rpath)
  target_link_libraries(cuco_parquet PRIVATE "-Wl,--no-as-needed" ${_cuco_wheel_runtime_libs}
                                             "-Wl,--as-needed")
  set_target_properties(cuco_parquet PROPERTIES BUILD_RPATH "${_rpath}" INSTALL_RPATH "${_rpath}")
  message(STATUS "cuco_parquet: linking libcudf wheel runtime dependencies directly")
endif()

include(GNUInstallDirs)
install(TARGETS cuco_parquet EXPORT cuco_parquet-targets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(EXPORT cuco_parquet-targets NAMESPACE cuco::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cuco_parquet
        FILE cuco_parquet-config.cmake)
