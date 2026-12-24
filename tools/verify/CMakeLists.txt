# Build the checker independently or include it from the top-level SDP0 build.
cmake_minimum_required(VERSION 3.20)
project(sdp0_verify CXX)
include(GNUInstallDirs)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_path(FLINT_INCLUDE_DIR flint/arb.h HINTS /opt/homebrew/include /usr/local/include $ENV{FLINT_ROOT}/include)
find_library(FLINT_LIBRARY flint HINTS /opt/homebrew/lib /usr/local/lib $ENV{FLINT_ROOT}/lib)
find_path(GMP_INCLUDE_DIR gmp.h HINTS /opt/homebrew/include /usr/local/include $ENV{GMP_ROOT}/include)
find_library(GMP_LIBRARY gmp HINTS /opt/homebrew/lib /usr/local/lib $ENV{GMP_ROOT}/lib)
find_path(MPFR_INCLUDE_DIR mpfr.h HINTS /opt/homebrew/include /usr/local/include $ENV{MPFR_ROOT}/include)
find_library(MPFR_LIBRARY mpfr HINTS /opt/homebrew/lib /usr/local/lib $ENV{MPFR_ROOT}/lib)
if(NOT EXISTS "${FLINT_INCLUDE_DIR}/flint/arb.h" OR NOT FLINT_LIBRARY
   OR NOT GMP_INCLUDE_DIR OR NOT GMP_LIBRARY OR NOT MPFR_INCLUDE_DIR OR NOT MPFR_LIBRARY)
  message(FATAL_ERROR
    "sdp0-verify needs FLINT >= 3 (with Arb), GMP and MPFR. Configure the repository root with -DSDP0_BUILD_VERIFIER=OFF to build just the solver.")
endif()
find_package(Threads REQUIRED)

add_executable(sdp0-verify sdp0_verify.cpp)
target_include_directories(sdp0-verify PRIVATE ${FLINT_INCLUDE_DIR} ${GMP_INCLUDE_DIR} ${MPFR_INCLUDE_DIR})
target_link_libraries(sdp0-verify PRIVATE ${FLINT_LIBRARY} ${MPFR_LIBRARY} ${GMP_LIBRARY} Threads::Threads)
set_target_properties(sdp0-verify PROPERTIES OUTPUT_NAME sdp0-verify INSTALL_RPATH_USE_LINK_PATH TRUE)
install(TARGETS sdp0-verify RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
if(NOT MSVC)
  target_compile_options(sdp0-verify PRIVATE -Wall -Wextra)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  option(SDP0_BUILD_TESTS "Build and register tests" ON)
  if(SDP0_BUILD_TESTS)
    enable_testing()
  endif()
endif()

if(NOT SDP0_BUILD_TESTS)
  return()
endif()

set(THREE_BLOCKS "${CMAKE_CURRENT_SOURCE_DIR}/../../examples/three_blocks.pmp.json")
set(FIXTURES "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
# Register a verifier invocation and the exit code it must return.
function(verify_test name code)
  add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:sdp0-verify> -DCODE=${code}
           "-DARGS=${ARGN}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/expect_exit.cmake")
endfunction()
verify_test(interior_pd        0 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/y_half.txt --tol 0)
verify_test(optimum_40digits   0 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/y_opt.txt --tol 1e-35 --out ${FIXTURES}/out_opt.txt)
verify_test(optimum_tight_fail 1 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/y_opt.txt --tol 1e-60)
verify_test(violated_3x3       1 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/y_over.txt)
verify_test(violated_all       1 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/y_bad.txt)
verify_test(array_first_bare   0 --pmp ${FIXTURES}/t3_reordered.pmp.json --y ${FIXTURES}/y_half.txt --tol 0)
verify_test(degree1_rejected   2 --pmp ${FIXTURES}/t3_degree1.pmp.json --y ${FIXTURES}/y_half.txt)
verify_test(negative_prefactor_rejected 2 --pmp ${FIXTURES}/negative_prefactor.pmp.json --y ${FIXTURES}/y_half.txt --tol 0)
verify_test(wrong_y_length     2 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/y_two.txt)
# Normalization convention, pinned to SDPB 3.1.0 outputs (2026-12-01): pivot = largest |n_a|, first on ties.
verify_test(tie_sdpb_first_index 0 --pmp ${FIXTURES}/tie.pmp.json --y ${FIXTURES}/tie_sdpb_y.txt --out ${FIXTURES}/tie_sdpb_out.txt --tol 1e-20)
verify_test(tie_last_index_flagged 1 --pmp ${FIXTURES}/tie.pmp.json --y ${FIXTURES}/tie_lastidx_y.txt --out ${FIXTURES}/tie_lastidx_out.txt --tol 1e-20)
verify_test(n12_sdpb_largest 0 --pmp ${FIXTURES}/tie_n12.pmp.json --y ${FIXTURES}/tie_n12_sdpb_y.txt --out ${FIXTURES}/tie_n12_sdpb_out.txt --tol 1e-20)
# Level 2 (rigorous primal bound). Fixture: SDP0 output on t3, 512 bits, thresholds 1e-30.
verify_test(level2_t3_certified 0 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/l2_t3_y.txt --out ${FIXTURES}/l2_t3_out.txt --X ${FIXTURES}/l2_t3_X.txt --tol 1e-25)
# Claiming a bound below the true optimum 1/sqrt(2) (by ~1e-38) must not certify.
verify_test(level2_below_optimum_rejected 1 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/l2_t3_y.txt --out ${FIXTURES}/l2_t3_out_below_opt.txt --X ${FIXTURES}/l2_t3_X.txt --tol 1e-25 --objtol 1)
verify_test(level2_asymmetric_X_false_bound_rejected 1
  --pmp ${FIXTURES}/l2_asymmetric_X.pmp.json --y ${FIXTURES}/l2_asymmetric_X_y.txt
  --out ${FIXTURES}/l2_asymmetric_X_out.txt --X ${FIXTURES}/l2_asymmetric_X.txt --tol 0)
# Asymmetric PMP blocks are rejected unless --symmetrize-pmp.
verify_test(asymmetric_pmp_rejected 2 --pmp ${FIXTURES}/t3_asym_pmp.pmp.json --y ${FIXTURES}/y_half.txt)
verify_test(asymmetric_pmp_symmetrized 0 --pmp ${FIXTURES}/t3_asym_pmp.pmp.json --y ${FIXTURES}/y_half.txt --symmetrize-pmp)
# The optional subset method falls back to the default Gram method when needed.
verify_test(level2_t3_subset_method 0 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/l2_t3_y.txt --out ${FIXTURES}/l2_t3_out.txt --X ${FIXTURES}/l2_t3_X.txt --tol 1e-25 --l2-method subset)
# Coordinate recovery and metadata binding
verify_test(sha256_self_test 0 --self-test)
# Pivot identity: n = (1, 1+1e-30) cannot be ordered at 64 bits -> input error, not a silent tie.
verify_test(neartie_legacy_64_ambiguous 2 --pmp ${FIXTURES}/neartie.pmp.json --y ${FIXTURES}/neartie_y.txt --tol 0 --prec 64)
verify_test(neartie_legacy_512_pivot1 1 --pmp ${FIXTURES}/neartie.pmp.json --y ${FIXTURES}/neartie_y.txt --tol 0 --prec 512)
verify_test(neartie_cli_pivot0 0 --pmp ${FIXTURES}/neartie.pmp.json --y ${FIXTURES}/neartie_y.txt --tol 0 --prec 64 --pivot 0)
# The solver's sidecar gives pivot 1 at any --prec (auto-detected next to out.txt).
verify_test(neartie_meta_pivot1_64 1 --pmp ${FIXTURES}/neartie.pmp.json --y ${FIXTURES}/meta_neartie/y.txt --out ${FIXTURES}/meta_neartie/out.txt --tol 0 --prec 64)
verify_test(meta_pivot_contradiction 2 --pmp ${FIXTURES}/neartie.pmp.json --y ${FIXTURES}/meta_neartie/y.txt --out ${FIXTURES}/meta_neartie/out.txt --meta ${FIXTURES}/meta_neartie/sdp0_meta.json --pivot 0)
verify_test(pivot_at_zero_normalization 2 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/l2_t3_y.txt --tol 0 --pivot 0)
# Metadata binding: out/y/X and raw PMP hashes.
verify_test(meta_t3_bound_bracket 0 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/meta_t3/y.txt --out ${FIXTURES}/meta_t3/out.txt --X ${FIXTURES}/meta_t3/X.txt --tol 0 --max-bracket-width 1e-25)
verify_test(meta_t3_width_exceeded 1 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/meta_t3/y.txt --out ${FIXTURES}/meta_t3/out.txt --X ${FIXTURES}/meta_t3/X.txt --tol 0 --max-bracket-width 1e-60)
verify_test(meta_t3_wrong_out_hash 2 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/meta_t3/y.txt --out ${FIXTURES}/l2_t3_out_below_opt.txt --meta ${FIXTURES}/meta_t3/sdp0_meta.json --X ${FIXTURES}/meta_t3/X.txt --tol 0)
verify_test(meta_t3_wrong_pmp 2 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/meta_t3_badpmp/y.txt --out ${FIXTURES}/meta_t3_badpmp/out.txt --X ${FIXTURES}/meta_t3_badpmp/X.txt --tol 0)
verify_test(meta_X_not_recorded 2 --pmp ${FIXTURES}/neartie.pmp.json --y ${FIXTURES}/meta_neartie/y.txt --out ${FIXTURES}/meta_neartie/out.txt --X ${FIXTURES}/bracket1_X.txt --tol 0)
verify_test(no_meta_skips_sidecar 0 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/meta_t3/y.txt --out ${FIXTURES}/meta_t3/out.txt --tol 1e-25 --no-meta)
verify_test(failed_feasibility_message 1 --pmp ${FIXTURES}/bracket2.pmp.json --y ${FIXTURES}/bracket_y_over.txt --out ${FIXTURES}/bracket_out_over.txt --X ${FIXTURES}/bracket2_X.txt --tol 0 --require-bracket)
set_tests_properties(failed_feasibility_message PROPERTIES
  FAIL_REGULAR_EXPRESSION "a tolerance pass only")
# Strict bracket: a tolerance-only lower endpoint passes legacy mode but fails the gate.
verify_test(tolerance_only_legacy_exit0 0 --pmp ${FIXTURES}/bracket2.pmp.json --y ${FIXTURES}/bracket_y_over.txt --out ${FIXTURES}/bracket_out_over.txt --X ${FIXTURES}/bracket2_X.txt --tol 1e-9)
verify_test(tolerance_only_require_bracket 1 --pmp ${FIXTURES}/bracket2.pmp.json --y ${FIXTURES}/bracket_y_over.txt --out ${FIXTURES}/bracket_out_over.txt --X ${FIXTURES}/bracket2_X.txt --tol 1e-9 --require-bracket)
verify_test(require_bracket_needs_X 2 --pmp ${FIXTURES}/bracket2.pmp.json --y ${FIXTURES}/bracket_y_exact.txt --out ${FIXTURES}/bracket_out.txt --require-bracket)
verify_test(exact_bracket_width0 0 --pmp ${FIXTURES}/bracket2.pmp.json --y ${FIXTURES}/bracket_y_exact.txt --out ${FIXTURES}/bracket_out.txt --X ${FIXTURES}/bracket2_X.txt --tol 0 --max-bracket-width 0)
# Exact-identity fast path: r = 0 with a singular Gram matrix certifies without a solve.
verify_test(exact_identity_singular_gram 0 --pmp ${FIXTURES}/bracket1.pmp.json --y ${FIXTURES}/bracket_y_exact.txt --out ${FIXTURES}/bracket_out.txt --X ${FIXTURES}/bracket1_X.txt --tol 0 --require-bracket)
# Malformed metadata and reporting failures
# Malformed or missing PMP digests are binding errors; a binary input without a source hash stays not_bound.
verify_test(meta_pmp_bad_digest 2 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/meta_t3_baddigest/y.txt --out ${FIXTURES}/meta_t3_baddigest/out.txt --X ${FIXTURES}/meta_t3_baddigest/X.txt --tol 0 --max-bracket-width 1e-25)
verify_test(meta_pmp_missing_digest 2 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/meta_t3_nodigest/y.txt --out ${FIXTURES}/meta_t3_nodigest/out.txt --X ${FIXTURES}/meta_t3_nodigest/X.txt --tol 0 --max-bracket-width 1e-25)
verify_test(meta_bad_source_digest 2 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/meta_t3_badsource/y.txt --out ${FIXTURES}/meta_t3_badsource/out.txt --X ${FIXTURES}/meta_t3_badsource/X.txt --tol 0 --max-bracket-width 1e-25)
verify_test(meta_binary_no_source_not_bound 0 --pmp "${THREE_BLOCKS}" --y ${FIXTURES}/meta_binary_nosource/y.txt --out ${FIXTURES}/meta_binary_nosource/out.txt --X ${FIXTURES}/meta_binary_nosource/X.txt --tol 0 --max-bracket-width 1e-25)
# A requested status report that cannot be written fails the run.
verify_test(status_json_unwritable 2 --pmp ${FIXTURES}/bracket2.pmp.json --y ${FIXTURES}/bracket_y_exact.txt --out ${FIXTURES}/bracket_out.txt --X ${FIXTURES}/bracket2_X.txt --tol 0 --require-bracket --status-json ${FIXTURES}/no_such_dir/status.json)
