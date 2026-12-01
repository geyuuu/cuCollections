#=============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
#=============================================================================
#
# Builds the libcudf backend of <cuco/parquet.cuh> and exposes it as `cuco::parquet`.
#
# The backend is configured as a separate CMake project (src/parquet): libcudf's CMake package
# brings its own CCCL and adds compile definitions to the global `CCCL::CCCL` target, which must
# not affect the CCCL used by cuco. Code that includes <cuco/parquet.cuh> only sees cuco's CCCL
# and talks to libcudf through a type-erased shared library.
#
# Locate libcudf with CMAKE_PREFIX_PATH / cudf_ROOT (conda, source installs) or with
# CUCO_PARQUET_SITE_PACKAGES (pip wheels such as libcudf-cu13).
#=============================================================================

include(ExternalProject)

set(CUCO_PARQUET_SITE_PACKAGES "" CACHE PATH
    "site-packages directory of a pip installed libcudf wheel (for CUCO_BUILD_PARQUET)")

set(_cuco_parquet_binary_dir "${CUCO_BINARY_DIR}/parquet")
set(_cuco_parquet_library
    "${_cuco_parquet_binary_dir}/${CMAKE_SHARED_LIBRARY_PREFIX}cuco_parquet${CMAKE_SHARED_LIBRARY_SUFFIX}")

set(_cuco_parquet_build_type "${CMAKE_BUILD_TYPE}")
if(NOT _cuco_parquet_build_type)
  set(_cuco_parquet_build_type Release)
endif()

ExternalProject_Add(cuco_parquet_backend
  SOURCE_DIR "${CUCO_SOURCE_DIR}/src/parquet"
  BINARY_DIR "${_cuco_parquet_binary_dir}"
  CMAKE_CACHE_ARGS
    "-DCMAKE_BUILD_TYPE:STRING=${_cuco_parquet_build_type}"
    "-DCMAKE_INSTALL_PREFIX:PATH=${CMAKE_INSTALL_PREFIX}"
    "-DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}"
    "-DCMAKE_PREFIX_PATH:STRING=${CMAKE_PREFIX_PATH}"
    "-DCUCO_PARQUET_SITE_PACKAGES:PATH=${CUCO_PARQUET_SITE_PACKAGES}"
    "-DCMAKE_EXPORT_COMPILE_COMMANDS:BOOL=${CMAKE_EXPORT_COMPILE_COMMANDS}"
  # Rebuild when backend.cpp or the backend headers change
  BUILD_ALWAYS ON
  INSTALL_COMMAND ""
  BUILD_BYPRODUCTS "${_cuco_parquet_library}")

add_library(cuco_parquet SHARED IMPORTED GLOBAL)
set_target_properties(cuco_parquet PROPERTIES
  IMPORTED_LOCATION "${_cuco_parquet_library}"
  IMPORTED_NO_SONAME ON
  INTERFACE_LINK_LIBRARIES "cuco::cuco;CUDA::cudart")
add_dependencies(cuco_parquet cuco_parquet_backend)
add_library(cuco::parquet ALIAS cuco_parquet)

# Installing: the backend is a regular CMake project, `cmake --install build/parquet` installs
# libcuco_parquet and its `cuco_parquet` CMake package (target `cuco::parquet`).
