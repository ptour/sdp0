cmake_minimum_required(VERSION 3.20)
project(SDP0 VERSION 0.5.0 LANGUAGES CXX)

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SDP0_ENABLE_OPENMP "Enable OpenMP multi-threading" ON)
option(SDP0_ENABLE_CUDA "Enable CUDA backend" OFF)
option(SDP0_BUILD_TESTS "Build and register tests" ON)
option(SDP0_BUILD_VERIFIER "Build the independent sdp0-verify executable" ON)

# Homebrew / standard prefix search paths
list(APPEND CMAKE_PREFIX_PATH
  /opt/homebrew
  /opt/homebrew/opt/gmp
  /opt/homebrew/opt/mpfr
  /opt/homebrew/opt/flint
  /opt/homebrew/opt/openblas
  /usr/local
)

find_path(GMP_INCLUDE_DIR gmp.h REQUIRED)
find_library(GMP_LIBRARY gmp REQUIRED)

find_path(MPFR_INCLUDE_DIR mpfr.h REQUIRED)
find_library(MPFR_LIBRARY mpfr REQUIRED)

find_path(FLINT_INCLUDE_DIR flint/flint.h REQUIRED)
find_library(FLINT_LIBRARY flint REQUIRED)

find_package(BLAS REQUIRED)
find_package(Threads REQUIRED)

if(SDP0_ENABLE_OPENMP)
  find_package(OpenMP)
  if(NOT OpenMP_CXX_FOUND)
    message(WARNING
      "OpenMP was not found: sdp0 will be built single-threaded and --threads will have little effect. "
      "On macOS, run `brew install libomp` and configure with -DOpenMP_ROOT=$(brew --prefix libomp).")
  endif()
endif()

add_library(sdp0_lib STATIC
  src/core/problem.cpp
  src/core/packed.cpp
  src/core/compression.cpp
  src/core/crt.cpp
  src/core/hash.cpp
  src/io/pmp_json.cpp
  src/io/sdpb_output.cpp
  src/io/checkpoint.cpp
  src/io/sdp0_binary.cpp
  src/backend_cpu/ref_backend.cpp
  src/backend_cpu/crt_backend.cpp
  src/ipm/ipm.cpp
)
# CRT accumulation relies on exact integer arithmetic in FP64.
set_source_files_properties(
  src/core/crt.cpp
  src/backend_cpu/crt_backend.cpp
  PROPERTIES COMPILE_OPTIONS "-fno-fast-math"
)
target_include_directories(sdp0_lib PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${GMP_INCLUDE_DIR}
  ${MPFR_INCLUDE_DIR}
  ${FLINT_INCLUDE_DIR}
)
target_link_libraries(sdp0_lib PUBLIC
  ${FLINT_LIBRARY}
  ${MPFR_LIBRARY}
  ${GMP_LIBRARY}
  BLAS::BLAS
  Threads::Threads
  ${CMAKE_DL_LIBS}
)
target_compile_options(sdp0_lib PRIVATE -Wall -Wextra)
if(SDP0_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
  target_link_libraries(sdp0_lib PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(sdp0_lib PUBLIC SDP0_HAVE_OPENMP=1)
endif()

if(SDP0_ENABLE_CUDA)
  # Build for the GPU of the build machine unless told otherwise
  # (for example -DCMAKE_CUDA_ARCHITECTURES=80 for an Ampere GPU). This must be set before the
  # language is enabled; older CMake falls back to the compiler default.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS}
     AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set_property(TARGET sdp0_lib PROPERTY CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  target_sources(sdp0_lib PRIVATE src/backend_cuda/cuda_backend.cu)
  # Preserve the rounding and subnormal behavior used by the CUDA arithmetic.
  set_source_files_properties(
    src/backend_cuda/cuda_backend.cu
    PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math;--ftz=false;--prec-div=true;--prec-sqrt=true;--fmad=false>"
  )
  target_link_libraries(sdp0_lib PUBLIC CUDA::cudart CUDA::cublas)
  target_compile_definitions(sdp0_lib PUBLIC SDP0_HAVE_CUDA=1)
endif()

add_executable(sdp0 src/main.cpp)
target_link_libraries(sdp0 PRIVATE sdp0_lib)
target_compile_options(sdp0 PRIVATE -Wall -Wextra)
set_target_properties(sdp0 PROPERTIES OUTPUT_NAME sdp0 INSTALL_RPATH_USE_LINK_PATH TRUE)
install(TARGETS sdp0 RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

if(SDP0_BUILD_TESTS)
  enable_testing()
endif()

if(SDP0_BUILD_VERIFIER)
  add_subdirectory(tools/verify)
  if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set_target_properties(sdp0-verify PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  endif()
  set(SDP0_VERIFIER_TEST_ARG $<TARGET_FILE:sdp0-verify>)
endif()

if(SDP0_BUILD_TESTS)
  add_executable(test_smoke tests/test_smoke.cpp)
  target_link_libraries(test_smoke PRIVATE sdp0_lib)
  target_compile_options(test_smoke PRIVATE -Wall -Wextra)
  add_test(NAME smoke COMMAND test_smoke)

  add_executable(test_solver tests/test_solver.cpp)
  target_link_libraries(test_solver PRIVATE sdp0_lib)
  target_compile_options(test_solver PRIVATE -Wall -Wextra)
  target_compile_definitions(test_solver PRIVATE
    SDP0_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  add_test(NAME solver COMMAND test_solver)

  add_executable(test_parity_reg tests/test_parity_reg.cpp)
  target_link_libraries(test_parity_reg PRIVATE sdp0_lib)
  target_compile_options(test_parity_reg PRIVATE -Wall -Wextra)
  target_compile_definitions(test_parity_reg PRIVATE
    SDP0_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME parity_reg COMMAND test_parity_reg ${SDP0_VERIFIER_TEST_ARG})

  add_executable(test_crt tests/test_crt.cpp)
  target_link_libraries(test_crt PRIVATE sdp0_lib)
  target_compile_options(test_crt PRIVATE -Wall -Wextra -fno-fast-math)
  target_compile_definitions(test_crt PRIVATE
    SDP0_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME crt COMMAND test_crt)

  add_test(NAME sdpb_compat
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sdpb_compat.sh"
                 "${CMAKE_CURRENT_SOURCE_DIR}" "$<TARGET_FILE:sdp0>" ${SDP0_VERIFIER_TEST_ARG})

  add_test(NAME compression_cli
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compression_cli.sh"
                 "$<TARGET_FILE:sdp0>" ${SDP0_VERIFIER_TEST_ARG})
  add_test(NAME examples
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_examples.sh"
                 "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/examples_test"
                 "$<TARGET_FILE:sdp0>" ${SDP0_VERIFIER_TEST_ARG})

  add_executable(test_dev_extract tests/test_dev_extract.cpp)
  target_link_libraries(test_dev_extract PRIVATE sdp0_lib)
  add_test(NAME dev_extract COMMAND test_dev_extract)

  add_executable(test_dev_float_tmpl tests/test_dev_float_tmpl.cpp)
  target_link_libraries(test_dev_float_tmpl PRIVATE sdp0_lib)
  add_test(NAME dev_float_tmpl COMMAND test_dev_float_tmpl)

  add_executable(test_chol_inplace tests/test_chol_inplace.cpp)
  target_link_libraries(test_chol_inplace PRIVATE sdp0_lib)
  add_test(NAME chol_inplace COMMAND test_chol_inplace)

  add_executable(test_io_and_compression tests/test_io_and_compression.cpp)
  target_link_libraries(test_io_and_compression PRIVATE sdp0_lib)
  target_compile_options(test_io_and_compression PRIVATE -Wall -Wextra)
  target_compile_definitions(test_io_and_compression PRIVATE
    SDP0_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME io_and_compression COMMAND test_io_and_compression ${SDP0_VERIFIER_TEST_ARG})

  if(SDP0_ENABLE_CUDA)
    add_executable(test_cuda tests/test_cuda.cpp)
    target_link_libraries(test_cuda PRIVATE sdp0_lib)
    target_compile_options(test_cuda PRIVATE -Wall -Wextra -fno-fast-math)
    target_compile_definitions(test_cuda PRIVATE
      SDP0_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME cuda COMMAND test_cuda ${SDP0_VERIFIER_TEST_ARG})
  endif()
endif()
