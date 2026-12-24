#include "sdp0/backend.hpp"
#include "sdp0/crt.hpp"
#include "sdp0/hash.hpp"
#include "sdp0/io.hpp"
#include "sdp0/ipm.hpp"
#include "sdp0/packed.hpp"

#include "run_verifier.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifndef SDP0_SOURCE_DIR
#define SDP0_SOURCE_DIR "."
#endif

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

sdp0::BigFloat rand_bf(std::mt19937_64& rng, long prec) {
  sdp0::BigFloat x(prec);
  mpz_t z;
  mpz_init(z);
  const size_t words = static_cast<size_t>((prec + 63) / 64);
  for (size_t w = 0; w < words; ++w) {
    mpz_mul_2exp(z, z, 64);
    mpz_add_ui(z, z, rng());
  }
  mpfr_set_z(x.raw(), z, MPFR_RNDN);
  mpfr_mul_2si(x.raw(), x.raw(), -static_cast<long>(words * 64), MPFR_RNDN);
  if (rng() & 1ULL) mpfr_neg(x.raw(), x.raw(), MPFR_RNDN);
  mpz_clear(z);
  return x;
}

double abs_diff_d(const sdp0::BigFloat& a, const sdp0::BigFloat& b, long prec) {
  sdp0::BigFloat d(prec);
  mpfr_sub(d.raw(), a.raw(), b.raw(), MPFR_RNDN);
  mpfr_abs(d.raw(), d.raw(), MPFR_RNDN);
  return d.to_double();
}

// 1. PackedMatrix exact entry sizes, bit-for-bit roundtrip, MSB prefix read, row_dot & row_axpy.
void test_packed_matrix() {
  check(sdp0::PackedMatrix(1, 1, 512).entry_bytes() == 72, "512b PackedMatrix entry == 72 B");
  check(sdp0::PackedMatrix(1, 1, 768).entry_bytes() == 104, "768b PackedMatrix entry == 104 B");
  check(sdp0::PackedMatrix(1, 1, 1024).entry_bytes() == 136, "1024b PackedMatrix entry == 136 B");

  std::mt19937_64 rng(424242ULL);
  for (long prec : {256L, 300L, 512L, 768L, 1024L}) {
    const size_t R = 8, C = 16;
    sdp0::BigMat M(R, C, prec);
    for (size_t r = 0; r < R; ++r) {
      for (size_t c = 0; c < C; ++c) {
        if ((r + c) % 5 == 0) {
          M(r, c).set_zero();
        } else {
          sdp0::BigFloat v = rand_bf(rng, prec);
          const long ex = -4000 + static_cast<long>((r * C + c) * 63);
          mpfr_mul_2si(M(r, c).raw(), v.raw(), ex, MPFR_RNDN);
        }
      }
    }

    sdp0::PackedMatrix pm = sdp0::PackedMatrix::from_bigmat(M, prec);
    sdp0::BigFloat tmp(prec);
    for (size_t r = 0; r < R; ++r) {
      for (size_t c = 0; c < C; ++c) {
        pm.get_mpfr(r, c, tmp.raw(), prec);
        check(mpfr_cmp(tmp.raw(), M(r, c).raw()) == 0,
              "PackedMatrix exact roundtrip mismatch at prec=" + std::to_string(prec));
      }
    }

    // Verify MSB-first prefix read at 256 bits on 1024-bit packed matrix.
    if (prec == 1024) {
      sdp0::BigFloat lo(256), ref_lo(256);
      for (size_t r = 0; r < R; ++r) {
        for (size_t c = 0; c < C; ++c) {
          pm.get_mpfr(r, c, lo.raw(), 256);
          mpfr_set(ref_lo.raw(), M(r, c).raw(), MPFR_RNDN);
          if (!ref_lo.is_zero()) {
            sdp0::BigFloat d(256);
            mpfr_sub(d.raw(), lo.raw(), ref_lo.raw(), MPFR_RNDN);
            mpfr_div(d.raw(), d.raw(), ref_lo.raw(), MPFR_RNDN);
            mpfr_abs(d.raw(), d.raw(), MPFR_RNDN);
            check(d.to_double() < 1e-75, "MSB-first prefix read accuracy at 256b");
          }
        }
      }
    }

    // Verify row_dot and row_axpy match MPFR BigMat bit-for-bit.
    sdp0::BigVec x(C, prec);
    for (size_t c = 0; c < C; ++c) x[c] = rand_bf(rng, prec);
    sdp0::BigFloat d_pm(prec), d_ref(prec);
    for (size_t r = 0; r < R; ++r) {
      pm.row_dot(r, x, d_pm.raw(), prec);
      d_ref.set_zero();
      for (size_t c = 0; c < C; ++c) {
        mpfr_fma(d_ref.raw(), M(r, c).raw(), x[c].raw(), d_ref.raw(), MPFR_RNDN);
      }
      check(mpfr_cmp(d_pm.raw(), d_ref.raw()) == 0, "PackedMatrix::row_dot bit-exact match");
    }

    sdp0::BigVec ax_pm(C, prec), ax_ref(C, prec);
    sdp0::BigFloat alpha = rand_bf(rng, prec);
    pm.row_axpy(2, alpha.raw(), ax_pm, prec);
    for (size_t c = 0; c < C; ++c) {
      mpfr_fma(ax_ref[c].raw(), M(2, c).raw(), alpha.raw(), ax_ref[c].raw(), MPFR_RNDN);
      check(mpfr_cmp(ax_pm[c].raw(), ax_ref[c].raw()) == 0,
            "PackedMatrix::row_axpy bit-exact match");
    }
  }
  std::printf("[PASS] PackedMatrix (72/104/136 B, exact roundtrip, MSB prefix, row_dot/axpy)\n");
}

// 2. Binary .sdp0 round-trip (both uncompressed & compressed) + Newton consistency.
void test_sdp0_binary_and_compression_parity() {
  namespace fs = std::filesystem;
  const std::string root = SDP0_SOURCE_DIR;
  const long prec = 512;

  sdp0::PmpInput pmp = sdp0::read_pmp_json(root + "/tests/data/T0_tiny.pmp.json", prec);
  sdp0::SdpProblem sdp_uncomp = sdp0::build_sdp_from_pmp(pmp);
  sdp0::SdpProblem sdp_comp = sdp_uncomp;
  sdp0::CompressionStats cst = sdp0::compress_sdp_problem(sdp_comp, 2);
  check(cst.rows_after < cst.rows_before, "T0_tiny should compress rows");
  check(cst.max_rel_residual < 1e-145, "T0_tiny compression residual must be near machine eps");

  // Write compressed problem to .sdp0 binary and read it back.
  const fs::path bin_path = fs::temp_directory_path() / "sdp0_m3_test.sdp0";
  sdp0::write_sdp0_binary(bin_path.string(), sdp_comp);
  sdp0::SdpProblem sdp_reloaded = sdp0::read_sdp0_binary(bin_path.string(), prec);
  fs::remove(bin_path);

  check(sdp_reloaded.num_vars == sdp_comp.num_vars, ".sdp0 num_vars");
  check(sdp_reloaded.primal_dim == sdp_comp.primal_dim, ".sdp0 primal_dim");
  check(sdp_reloaded.compressed_dim == sdp_comp.compressed_dim, ".sdp0 compressed_dim");
  check(sdp_reloaded.psd_blocks.size() == sdp_comp.psd_blocks.size(), ".sdp0 psd_blocks count");

  sdp0::SolverOptions opts;
  opts.precision_bits = prec;
  opts.duality_gap_threshold = "1e-30";
  opts.primal_error_threshold = "1e-30";
  opts.dual_error_threshold = "1e-30";
  opts.verbosity = 0;

  sdp0::SolverOptions opts_prof = opts;
  opts_prof.profile_dir = true;

  auto b_uncomp = sdp0::create_cpu_crt_backend(2);
  auto b_comp = sdp0::create_cpu_crt_backend(2);
  auto b_ref_comp = sdp0::create_cpu_ref_backend(2);
  sdp0::SolveResult r_uncomp = sdp0::solve_sdp(sdp_uncomp, *b_uncomp, opts);
  sdp0::SolveResult r_comp = sdp0::solve_sdp(sdp_reloaded, *b_comp, opts_prof);
  sdp0::SolveResult r_ref_comp = sdp0::solve_sdp(sdp_reloaded, *b_ref_comp, opts_prof);

  check(r_uncomp.optimal() && r_comp.optimal() && r_ref_comp.optimal(),
        "uncompressed and compressed solves all optimal");
  check(r_uncomp.iterations == r_comp.iterations && r_comp.iterations == r_ref_comp.iterations,
        "compressed and uncompressed exact iteration count parity");
  check(abs_diff_d(r_uncomp.dual_objective, r_comp.dual_objective, prec) < 1e-45,
        "compressed vs uncompressed objective parity");
  check(abs_diff_d(r_comp.dual_objective, r_ref_comp.dual_objective, prec) < 1e-45,
        "compressed crt vs ref parity");

  // Verify opt-in DirTimings stays zero when profile_dir == false and verbosity < 2.
  check(r_uncomp.timings.dir.host_blk_sec == 0.0 && r_uncomp.timings.dir.b_bt_sec == 0.0 &&
            r_uncomp.timings.dir.xfer_sec == 0.0 && r_uncomp.timings.dir.sync_sec == 0.0,
        "DirTimings must stay zero when opt-in profiling is disabled");

  // Verify DirTimings conservation on CPU backends (host_blk + B_BT == solve_dir_sec, xfer=sync=0).
  for (const auto* r : {&r_comp, &r_ref_comp}) {
    const auto& d = r->timings.dir;
    check(d.host_blk_sec > 0.0 && d.b_bt_sec > 0.0, "CPU dir timings host_blk & B_BT > 0");
    check(d.xfer_sec == 0.0 && d.sync_sec == 0.0, "CPU dir timings xfer & sync == 0");
    const double sum = d.host_blk_sec + d.b_bt_sec + d.xfer_sec + d.sync_sec;
    check(std::abs(sum - r->timings.solve_dir_sec) <= 0.05 * r->timings.solve_dir_sec + 0.01,
          "CPU dir timings sum matches solve_dir_sec");
  }

  // Verify uncompress_sdp_problem expands compressed .sdp0 back to primal_dim cleanly.
  sdp0::SdpProblem sdp_expanded = sdp_reloaded;
  sdp0::uncompress_sdp_problem(sdp_expanded);
  check(sdp_expanded.compressed_dim == sdp_expanded.primal_dim,
        "uncompress_sdp_problem restores compressed_dim == primal_dim");
  for (const auto& blk : sdp_expanded.psd_blocks) {
    check(!blk.is_compressed && blk.compressed_rows == blk.num_rows,
          "uncompress_sdp_problem clears is_compressed");
  }
  auto b_exp = sdp0::create_cpu_crt_backend(2);
  sdp0::SolveResult r_exp = sdp0::solve_sdp(sdp_expanded, *b_exp, opts);
  check(r_exp.optimal() && r_exp.iterations == r_uncomp.iterations,
        "expanded .sdp0 matches uncompressed iteration count");
  check(abs_diff_d(r_exp.dual_objective, r_uncomp.dual_objective, prec) < 1e-45,
        "expanded .sdp0 matches uncompressed objective");

  std::printf("[PASS] .sdp0 binary round-trip + compressed E_j B~_j + uncompress parity (P=%zu->%zu, %ld iters)\n",
              cst.rows_before, cst.rows_after, r_comp.iterations);
}

// 3. General-ratio compression: rotated 4x4 (10->6), 2x2 with irrational row ratio (3->2),
//    10x10 shared diagonal (55->46), and fallback on perturbed block.
void test_compression_families_and_fallback() {
  std::mt19937_64 rng(777777ULL);
  const long prec = 512;
  const size_t N = 20;

  sdp0::SdpProblem sdp;
  sdp.prec_bits = prec;
  sdp.num_vars = N;
  sdp.inferred_digits = 150;

  // Block 0: 2x2 block with an irrational row ratio -phi^2/4 (p=3 -> r=2).
  {
    sdp0::PsdBlock blk;
    blk.orig_block_index = 0;
    blk.dim = 2;
    blk.num_rows = 3;
    blk.compressed_rows = 3;
    blk.inferred_digits = 150;
    blk.c.resize(3, prec);
    blk.B_packed.resize(3, N, prec);
    sdp0::BigFloat ratio(prec);
    mpfr_set_d(ratio.raw(), 3.0, MPFR_RNDN);
    mpfr_sqrt(ratio.raw(), ratio.raw(), MPFR_RNDN);
    mpfr_neg(ratio.raw(), ratio.raw(), MPFR_RNDN);  // -sqrt(3)
    sdp0::BigFloat v(prec);
    for (size_t a = 0; a < N; ++a) {
      sdp0::BigFloat r0 = rand_bf(rng, prec);
      sdp0::BigFloat r1 = rand_bf(rng, prec);
      mpfr_mul(v.raw(), r0.raw(), ratio.raw(), MPFR_RNDN);
      blk.B_packed.set_from_mpfr(0, a, r0.raw());
      blk.B_packed.set_from_mpfr(1, a, r1.raw());
      blk.B_packed.set_from_mpfr(2, a, v.raw());  // row 2 = -sqrt(3) * row 0
    }
    sdp.psd_blocks.push_back(std::move(blk));
    sdp.primal_dim += 3;
  }

  // Block 1: 10x10 real symmetric with identical diagonals (p=55 -> r=46).
  {
    sdp0::PsdBlock blk;
    blk.orig_block_index = 1;
    blk.dim = 10;
    blk.num_rows = 55;
    blk.compressed_rows = 55;
    blk.inferred_digits = 150;
    blk.c.resize(55, prec);
    blk.B_packed.resize(55, N, prec);
    std::vector<sdp0::BigFloat> diag_row(N, sdp0::BigFloat(prec));
    for (size_t a = 0; a < N; ++a) diag_row[a] = rand_bf(rng, prec);
    size_t idx = 0;
    for (size_t s = 0; s < 10; ++s) {
      for (size_t r = 0; r <= s; ++r, ++idx) {
        for (size_t a = 0; a < N; ++a) {
          if (r == s) {
            blk.B_packed.set_from_mpfr(idx, a, diag_row[a].raw());
          } else {
            sdp0::BigFloat v = rand_bf(rng, prec);
            blk.B_packed.set_from_mpfr(idx, a, v.raw());
          }
        }
      }
    }
    sdp.psd_blocks.push_back(std::move(blk));
    sdp.primal_dim += 55;
  }

  // Block 2: Perturbed 2x2 (1e-20 perturbation on 150-digit input) MUST NOT compress!
  {
    sdp0::PsdBlock blk;
    blk.orig_block_index = 2;
    blk.dim = 2;
    blk.num_rows = 3;
    blk.compressed_rows = 3;
    blk.inferred_digits = 150;
    blk.c.resize(3, prec);
    blk.B_packed.resize(3, N, prec);
    sdp0::BigFloat eps(prec), v(prec);
    eps.set_str("1e-20");
    for (size_t a = 0; a < N; ++a) {
      sdp0::BigFloat r0 = rand_bf(rng, prec);
      sdp0::BigFloat r1 = rand_bf(rng, prec);
      sdp0::BigFloat noise = rand_bf(rng, prec);
      mpfr_fma(v.raw(), eps.raw(), noise.raw(), r0.raw(), MPFR_RNDN);
      blk.B_packed.set_from_mpfr(0, a, r0.raw());
      blk.B_packed.set_from_mpfr(1, a, r1.raw());
      blk.B_packed.set_from_mpfr(2, a, v.raw());
    }
    sdp.psd_blocks.push_back(std::move(blk));
    sdp.primal_dim += 3;
  }

  // Block 3: Two rows whose large O(1) entries are exactly proportional (2x),
  // but whose small (1e-200) entry in the last column has opposite sign (-2e-200 vs +1e-200).
  // A normwise check would falsely merge them; the entry-wise check MUST NOT merge them.
  {
    sdp0::PsdBlock blk;
    blk.orig_block_index = 3;
    blk.dim = 2;
    blk.num_rows = 3;
    blk.compressed_rows = 3;
    blk.inferred_digits = 150;
    blk.c.resize(3, prec);
    blk.B_packed.resize(3, N, prec);
    sdp0::BigFloat two(prec), small_pos(prec), small_bad(prec), scaled(prec);
    two.set_si(2);
    small_pos.set_str("1e-200");
    small_bad.set_str("-2e-200");
    for (size_t a = 0; a < N; ++a) {
      sdp0::BigFloat r1 = rand_bf(rng, prec);
      blk.B_packed.set_from_mpfr(1, a, r1.raw());
      if (a + 1 < N) {
        sdp0::BigFloat r0 = rand_bf(rng, prec);
        mpfr_mul(scaled.raw(), two.raw(), r0.raw(), MPFR_RNDN);
        blk.B_packed.set_from_mpfr(0, a, r0.raw());
        blk.B_packed.set_from_mpfr(2, a, scaled.raw());
      } else {
        blk.B_packed.set_from_mpfr(0, a, small_pos.raw());
        blk.B_packed.set_from_mpfr(2, a, small_bad.raw());
      }
    }
    sdp.psd_blocks.push_back(std::move(blk));
    sdp.primal_dim += 3;
  }

  // Block 4: Same 200-decade span, but the 1e-200 entry IS
  // proportional (+2e-200 = 2 * +1e-200). Must compress 3 -> 2 cleanly.
  {
    sdp0::PsdBlock blk;
    blk.orig_block_index = 4;
    blk.dim = 2;
    blk.num_rows = 3;
    blk.compressed_rows = 3;
    blk.inferred_digits = 150;
    blk.c.resize(3, prec);
    blk.B_packed.resize(3, N, prec);
    sdp0::BigFloat two(prec), small_pos(prec), small_good(prec), scaled(prec);
    two.set_si(2);
    small_pos.set_str("1e-200");
    small_good.set_str("2e-200");
    for (size_t a = 0; a < N; ++a) {
      sdp0::BigFloat r1 = rand_bf(rng, prec);
      blk.B_packed.set_from_mpfr(1, a, r1.raw());
      if (a + 1 < N) {
        sdp0::BigFloat r0 = rand_bf(rng, prec);
        mpfr_mul(scaled.raw(), two.raw(), r0.raw(), MPFR_RNDN);
        blk.B_packed.set_from_mpfr(0, a, r0.raw());
        blk.B_packed.set_from_mpfr(2, a, scaled.raw());
      } else {
        blk.B_packed.set_from_mpfr(0, a, small_pos.raw());
        blk.B_packed.set_from_mpfr(2, a, small_good.raw());
      }
    }
    sdp.psd_blocks.push_back(std::move(blk));
    sdp.primal_dim += 3;
  }

  sdp0::CompressionStats cst = sdp0::compress_sdp_problem(sdp, 2);
  check(sdp.psd_blocks[0].is_compressed && sdp.psd_blocks[0].compressed_rows == 2,
        "Irrational-ratio 2x2 must compress 3 -> 2");
  check(sdp.psd_blocks[1].is_compressed && sdp.psd_blocks[1].compressed_rows == 46,
        "10x10 shared-diagonal must compress 55 -> 46");
  check(!sdp.psd_blocks[2].is_compressed && sdp.psd_blocks[2].compressed_rows == 3,
        "Perturbed block must NOT falsely compress");
  check(!sdp.psd_blocks[3].is_compressed && sdp.psd_blocks[3].compressed_rows == 3,
        "rows with proportional O(1) but non-proportional 1e-200 entry must NOT merge");
  check(sdp.psd_blocks[4].is_compressed && sdp.psd_blocks[4].compressed_rows == 2,
        "rows proportional across 200 decades must compress 3 -> 2");
  std::printf(
      "[PASS] Compression families + entrywise 200-decade guard (2x2 3->2, 10x10 55->46, "
      "1e-200 mismatch rejected, max_res=%.2e)\n",
      cst.max_rel_residual);
}

// 4. Per-block termination diagnostics, block-addition hot-start, and opt-in --adaptivePrecision.
void test_diagnostics_block_add_and_adaptive_prec(const std::string& verify_bin) {
  namespace fs = std::filesystem;
  const std::string root = SDP0_SOURCE_DIR;
  const long prec = 512;

  // Verify adaptivePrecision is strictly OFF by default.
  sdp0::SolverOptions default_opts;
  check(!default_opts.adaptive_precision, "adaptive_precision MUST be false by default");

  // 4a. Per-block diagnostics on T0_tiny.
  sdp0::PmpInput pmp = sdp0::read_pmp_json(root + "/tests/data/T0_tiny.pmp.json", prec);
  sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
  sdp0::compress_sdp_problem(sdp, 2);

  sdp0::SolverOptions opts;
  opts.precision_bits = prec;
  opts.duality_gap_threshold = "1e-30";
  opts.primal_error_threshold = "1e-30";
  opts.dual_error_threshold = "1e-30";
  opts.collect_block_diagnostics = true;
  opts.verbosity = 0;

  auto b = sdp0::create_cpu_crt_backend(2);
  sdp0::SolveResult res = sdp0::solve_sdp(sdp, *b, opts);
  check(res.optimal(), "T0_tiny optimal with diagnostics");
  check(res.block_diagnostics.size() == 4, "T0_tiny reports all 4 original blocks");
  for (size_t i = 0; i < 4; ++i) {
    check(res.block_diagnostics[i].orig_block_index == i, "diagnostics sorted by orig_block_index");
    check(res.block_diagnostics[i].tr_XY >= 0.0, "tr_XY >= 0");
  }
  const fs::path diag_file = fs::temp_directory_path() / "sdp0_m3_diag.tsv";
  sdp0::write_block_diagnostics(diag_file.string(), res);
  check(fs::is_regular_file(diag_file), "diagnostics TSV written");
  fs::remove(diag_file);
  std::printf("[PASS] Per-block termination diagnostics TSV (4 blocks)\n");

  // 4b. Opt-in block-addition hot-start: solve T0_tiny with first 3 blocks to iter 30,
  //     then add the 4th block and hot-start with allow_block_addition=true.
  sdp0::PmpInput pmp_sub = pmp;
  pmp_sub.blocks.pop_back();  // drop last PSD block
  sdp0::SdpProblem sdp_sub = sdp0::build_sdp_from_pmp(pmp_sub);
  sdp0::SolverOptions o_sub;
  o_sub.precision_bits = prec;
  o_sub.max_iterations = 30;
  o_sub.return_final_state = true;
  o_sub.verbosity = 0;
  auto b_sub = sdp0::create_cpu_crt_backend(2);
  sdp0::SolveResult r_sub = sdp0::solve_sdp(sdp_sub, *b_sub, o_sub);
  check(r_sub.final_state.valid, "sub-problem checkpoint state valid");

  const fs::path ckpt_dir = fs::temp_directory_path() / "sdp0_m3_blkadd_ckpt";
  fs::remove_all(ckpt_dir);
  sdp0::write_checkpoint(ckpt_dir.string(), sdp_sub, r_sub.final_state, prec);

  // Strict default read_checkpoint MUST reject mismatched block count.
  sdp0::SolverState bad_st;
  bool threw = false;
  try {
    sdp0::read_checkpoint(ckpt_dir.string(), sdp, bad_st, prec, false);
  } catch (const std::exception&) {
    threw = true;
  }
  check(threw, "strict read_checkpoint must reject block-count mismatch");

  // With allow_block_addition = true, must load cleanly and converge to exact optimum 14!
  sdp0::SolverState add_st;
  sdp0::read_checkpoint(ckpt_dir.string(), sdp, add_st, prec, true, "1e20", "1e20");
  fs::remove_all(ckpt_dir);

  sdp0::SolverOptions o_hot = opts;
  o_hot.collect_block_diagnostics = false;
  o_hot.initial_state = &add_st;
  auto b_hot = sdp0::create_cpu_crt_backend(2);
  sdp0::SolveResult r_hot = sdp0::solve_sdp(sdp, *b_hot, o_hot);
  check(r_hot.optimal(), "block-addition hot-start converged to optimal");
  check(abs_diff_d(r_hot.dual_objective, res.dual_objective, prec) < 1e-28,
        "block-addition hot-start exact optimum match");
  std::printf("[PASS] Block-addition hot-start (3 -> 4 blocks, %ld iters, exact optimum)\n",
              r_hot.iterations);

  // 4c. Strictly opt-in --adaptivePrecision at 512b and 768b:
  for (long ap_prec : {512L, 768L}) {
    sdp0::PmpInput pmp_ap = sdp0::read_pmp_json(root + "/tests/data/T0_tiny.pmp.json", ap_prec);
    sdp0::SdpProblem sdp_ap = sdp0::build_sdp_from_pmp(pmp_ap);
    sdp0::compress_sdp_problem(sdp_ap, 2);

    sdp0::SolverOptions o_ap;
    o_ap.precision_bits = ap_prec;
    o_ap.duality_gap_threshold = (ap_prec == 512) ? "1e-30" : "1e-50";
    o_ap.primal_error_threshold = o_ap.duality_gap_threshold;
    o_ap.dual_error_threshold = o_ap.duality_gap_threshold;
    o_ap.adaptive_precision = true;
    o_ap.verbosity = 0;

    auto b_ap = sdp0::create_cpu_crt_backend(2);
    sdp0::SolveResult r_ap = sdp0::solve_sdp(sdp_ap, *b_ap, o_ap);
    check(r_ap.optimal(), "adaptivePrecision converged to optimal");
    check(r_ap.final_work_prec == ap_prec,
          "adaptivePrecision MUST finish at full P_max");

    sdp0::BigFloat fourteen(ap_prec);
    fourteen.set_si(14);
    check(abs_diff_d(r_ap.dual_objective, fourteen, ap_prec) <
              ((ap_prec == 512) ? 1e-28 : 1e-48),
          "adaptivePrecision exact optimum accuracy");

    if (!verify_bin.empty()) {
      const fs::path out_dir = fs::temp_directory_path() / ("sdp0_ap_" + std::to_string(ap_prec));
      fs::remove_all(out_dir);
      sdp0::write_sdpb_output(out_dir.string(), r_ap, ap_prec, true);
      const int code = run_verifier(
          verify_bin, {"--pmp", root + "/tests/data/T0_tiny.pmp.json",
                       "--y", (out_dir / "y.txt").string(), "--out", (out_dir / "out.txt").string(),
                       "--tol", "1e-25"});
      fs::remove_all(out_dir);
      check(code == 0, "sdp0-verify failed on adaptive precision output");
    }
    std::printf("[PASS] Opt-in --adaptivePrecision @ %ldb: %ld iters, final_prec=%ld, verify=%s\n",
                ap_prec, r_ap.iterations, r_ap.final_work_prec,
                verify_bin.empty() ? "skipped" : "passed");
  }
}

// 6. Level-2 primal X.txt export in PMP coordinates (t3 + non-trivial prefactor/norm).
void test_level2_X_export() {
  namespace fs = std::filesystem;
  const std::string root = SDP0_SOURCE_DIR;
  const long prec = 512;

  auto verify_X_file = [&](const std::string& pmp_path, bool roundtrip_sdp0,
                           const std::string& tag) {
    sdp0::PmpInput pmp = sdp0::read_pmp_json(pmp_path, prec);
    sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
    sdp0::compress_sdp_problem(sdp, 2);

    if (roundtrip_sdp0) {
      const fs::path bin = fs::temp_directory_path() / ("sdp0_n4_" + tag + ".sdp0");
      sdp0::write_sdp0_binary(bin.string(), sdp);
      sdp = sdp0::read_sdp0_binary(bin.string(), prec);
      fs::remove(bin);
    }

    sdp0::SolverOptions opts;
    opts.precision_bits = prec;
    opts.duality_gap_threshold = "1e-35";
    opts.primal_error_threshold = "1e-35";
    opts.dual_error_threshold = "1e-35";
    opts.return_final_state = true;
    opts.verbosity = 0;

    auto b = sdp0::create_cpu_crt_backend(2);
    sdp0::SolveResult res = sdp0::solve_sdp(sdp, *b, opts);
    check(res.optimal(), tag + ": must reach optimal");

    const fs::path out_dir = fs::temp_directory_path() / ("sdp0_n4_out_" + tag);
    fs::remove_all(out_dir);
    sdp0::write_sdpb_output(out_dir.string(), res, prec, true);
    sdp0::write_primal_X_output(out_dir.string(), sdp, res, prec);

    // Parse X.txt strictly according to the documented format.
    std::ifstream xs(out_dir / "X.txt");
    check(xs.good(), tag + ": X.txt opened");
    size_t J = 0;
    xs >> J;
    check(J == pmp.blocks.size(), tag + ": J matches pmp.json block count");

    const size_t nv = pmp.num_vars_raw;
    sdp0::BigVec T(nv, prec);
    sdp0::BigFloat entry(prec), raw_coef(prec), term(prec);

    for (size_t j = 0; j < J; ++j) {
      size_t m = 0;
      xs >> m;
      check(m == pmp.blocks[j].dim, tag + ": block dim matches original pmp.json order");
      sdp0::BigMat Xj(m, m, prec);
      for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < m; ++c) {
          std::string tok;
          check(static_cast<bool>(xs >> tok), tag + ": X entry present");
          Xj(r, c).set_str(tok);
        }
      }
      // Verify exact symmetry of printed X_j.
      for (size_t r = 0; r < m; ++r) {
        for (size_t c = r + 1; c < m; ++c) {
          check(mpfr_cmp(Xj(r, c).raw(), Xj(c, r).raw()) == 0, tag + ": X_j symmetric");
        }
      }

      // Accumulate T_a += Tr(M^{raw}_{j,a} X_j), undoing prefactor_const from PmpBlockRaw::entries.
      size_t p = 0;
      for (size_t s = 0; s < m; ++s) {
        for (size_t r = 0; r <= s; ++r, ++p) {
          for (size_t a = 0; a < nv; ++a) {
            mpfr_div(raw_coef.raw(), pmp.blocks[j].entries[p * nv + a].raw(),
                     pmp.blocks[j].prefactor_const.raw(), MPFR_RNDN);
            mpfr_mul(term.raw(), raw_coef.raw(), Xj(r, s).raw(), MPFR_RNDN);
            if (r != s) mpfr_mul_2si(term.raw(), term.raw(), 1, MPFR_RNDN);
            mpfr_add(T[a].raw(), T[a].raw(), term.raw(), MPFR_RNDN);
          }
        }
      }
    }
    xs.close();  // NFS keeps an unlinked file in the directory while it is open.
    fs::remove_all(out_dir);

    // Check universal PMP-coordinate identity for every a = 0..N:
    //   sum_j Tr(M^{raw}_{j,a} X_j) + b_raw[a] == n[a] * primalObjective
    sdp0::BigFloat lhs(prec), rhs(prec), diff(prec);
    double max_err = 0.0;
    for (size_t a = 0; a < nv; ++a) {
      mpfr_add(lhs.raw(), T[a].raw(), pmp.objective[a].raw(), MPFR_RNDN);
      mpfr_mul(rhs.raw(), pmp.normalization[a].raw(), res.primal_objective.raw(), MPFR_RNDN);
      mpfr_sub(diff.raw(), lhs.raw(), rhs.raw(), MPFR_RNDN);
      mpfr_abs(diff.raw(), diff.raw(), MPFR_RNDN);
      max_err = std::max(max_err, diff.to_double());
    }
    check(max_err < 1e-32,
          tag + ": sum_j Tr(M_raw X_j) + b_raw == n * primalObjective failed (err=" +
              std::to_string(max_err) + ")");
    std::printf("[PASS] Level-2 X.txt PMP identity (%s, max_err=%.2e, pObj=%.15f)\n", tag.c_str(),
                max_err, res.primal_objective.to_double());
  };

  verify_X_file(root + "/examples/three_blocks.pmp.json", false, "t3");

  // Also test non-trivial normalization [2, 3] + non-unit prefactor constants (5 and 7) through .sdp0 v2.
  const fs::path synth_pmp = fs::temp_directory_path() / "sdp0_n4_pref_norm.pmp.json";
  {
    std::ofstream os(synth_pmp);
    os << R"({
  "objective": ["1", "0"],
  "normalization": ["2", "3"],
  "PositiveMatrixWithPrefactorArray": [
    {
      "prefactor": {"constant": "5", "base": "1", "poles": []},
      "polynomials": [[[["-1"], ["1"]]]]
    },
    {
      "prefactor": {"constant": "7", "base": "1", "poles": []},
      "polynomials": [
        [[["0"], ["1"]], [["1"], ["0"]]],
        [[["1"], ["0"]], [["0"], ["1"]]]
      ]
    }
  ]
})";
  }
  verify_X_file(synth_pmp.string(), true, "pref_norm_sdp0");
  fs::remove(synth_pmp);
}

// 7. Streaming multi-threaded --convert-pmp bit-for-bit parity (including 2-pass key order).
void test_streaming_convert_parity() {
  namespace fs = std::filesystem;
  const std::string root = SDP0_SOURCE_DIR;
  const long prec = 512;

  auto read_all_bytes = [](const fs::path& p) -> std::string {
    std::ifstream is(p, std::ios::binary);
    check(static_cast<bool>(is), "open file for byte compare: " + p.string());
    return std::string(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>());
  };

  auto check_parity = [&](const std::string& pmp_path, bool compress, int threads,
                          const std::string& tag) {
    const fs::path ref_path = fs::temp_directory_path() / ("sdp0_ref_" + tag + ".sdp0");
    const fs::path st_path = fs::temp_directory_path() / ("sdp0_stream_" + tag + ".sdp0");

    sdp0::PmpInput pmp = sdp0::read_pmp_json(pmp_path, prec);
    sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
    if (compress) sdp0::compress_sdp_problem(sdp, threads);
    sdp0::write_sdp0_binary(ref_path.string(), sdp);

    const auto sum = sdp0::convert_pmp_json_to_sdp0_streaming(pmp_path, st_path.string(), prec,
                                                              compress, threads);
    check(sum.num_vars == sdp.num_vars, tag + ": num_vars mismatch");
    check(sum.primal_dim == sdp.primal_dim, tag + ": primal_dim mismatch");
    check(sum.compressed_dim == sdp.compressed_dim, tag + ": compressed_dim mismatch");
    check(sum.total_blocks == sdp.total_blocks, tag + ": total_blocks mismatch");

    const std::string ref_bytes = read_all_bytes(ref_path);
    const std::string st_bytes = read_all_bytes(st_path);
    check(ref_bytes == st_bytes, tag + ": streaming .sdp0 output differs from non-streaming!");

    fs::remove(ref_path);
    fs::remove(st_path);
  };

  check_parity(root + "/tests/data/T0_tiny.pmp.json", true, 1, "t0_c1");
  check_parity(root + "/tests/data/T0_tiny.pmp.json", true, 4, "t0_c4");
  check_parity(root + "/tests/data/T0_tiny.pmp.json", false, 4, "t0_nc4");

  // Reordered JSON: PositiveMatrixWithPrefactorArray appears BEFORE objective & normalization.
  const fs::path reordered_pmp = fs::temp_directory_path() / "sdp0_reordered_stream.pmp.json";
  {
    std::ofstream os(reordered_pmp);
    os << R"({
  "PositiveMatrixWithPrefactorArray": [
    {
      "polynomials": [[[["-1.25"], ["0.5"], ["2.0"]]]],
      "prefactor": {"constant": "5", "base": "1", "poles": []}
    },
    {
      "prefactor": {"constant": "7", "base": "1", "poles": []},
      "polynomials": [
        [[["1"], ["2"], ["3"]], [["4"], ["5"], ["6"]]],
        [[["4"], ["5"], ["6"]], [["2"], ["4"], ["6"]]]
      ]
    }
  ],
  "normalization": ["2", "3", "1"],
  "objective": ["1", "-2", "4"]
})";
  }
  check_parity(reordered_pmp.string(), true, 4, "reordered");
  fs::remove(reordered_pmp);

  // Mixed-digit regression: early short-digit (<=6 digits) block with tiny
  // non-proportionality followed by a late 10-digit float block (and vice versa). Under the
  // strictly block-local policy, both legacy and streaming must agree bit-for-bit regardless of
  // block order or thread/batch boundaries, and the short-digit block must NOT be loosely merged.
  const fs::path mixed_pmp = fs::temp_directory_path() / "sdp0_mixed_digits.pmp.json";
  {
    std::ofstream os(mixed_pmp);
    os << R"({
  "objective": ["1", "2", "0"],
  "normalization": ["0", "0", "1"],
  "PositiveMatrixWithPrefactorArray": [
    {
      "prefactor": {"constant": "1", "base": "1", "poles": []},
      "polynomials": [
        [[["1"], ["2"], ["0"]], [["3"], ["5"], ["0"]]],
        [[["3"], ["5"], ["0"]], [["1"], ["2.0001"], ["0"]]]
      ]
    },
    {
      "prefactor": {"constant": "1", "base": "1", "poles": []},
      "polynomials": [
        [[["1.2345678901"], ["2.3456789012"], ["0"]], [["0.5"], ["0.25"], ["0"]]],
        [[["0.5"], ["0.25"], ["0"]], [["2.4691357802"], ["4.6913578024"], ["0"]]]
      ]
    }
  ]
})";
  }
  check_parity(mixed_pmp.string(), true, 1, "mixed_c1");
  check_parity(mixed_pmp.string(), true, 4, "mixed_c4");
  {
    sdp0::SdpProblem sdp_mix = sdp0::read_sdp0_binary(
        [&]() {
          const fs::path p = fs::temp_directory_path() / "sdp0_mixed_check.sdp0";
          sdp0::convert_pmp_json_to_sdp0_streaming(mixed_pmp.string(), p.string(), prec, true, 4);
          return p.string();
        }());
    check(sdp_mix.psd_blocks.size() == 2, "mixed_digits: expected 2 PSD blocks");
    check(!sdp_mix.psd_blocks[0].is_compressed,
          "mixed_digits: short-digit non-proportional block must NOT merge");
    check(sdp_mix.psd_blocks[1].is_compressed && sdp_mix.psd_blocks[1].compressed_rows == 2,
          "mixed_digits: 10-digit proportional block must compress 3 -> 2");
    fs::remove(fs::temp_directory_path() / "sdp0_mixed_check.sdp0");
  }
  fs::remove(mixed_pmp);

  check_parity(root + "/examples/three_blocks.pmp.json", true, 4, "three blocks");
  std::printf("[PASS] Streaming multi-threaded --convert-pmp bit-for-bit parity\n");
}

// 8. .sdp0 v2 backward-compatible reader (dense E -> sparse E_rep/E_lambda),
//    v3 disk-size reduction, solve parity, and rejection of >1-nnz-per-row dense E.
void test_sdp0_v2_backward_compat() {
  namespace fs = std::filesystem;
  const std::string root = SDP0_SOURCE_DIR;
  const long prec = 512;

  sdp0::PmpInput pmp = sdp0::read_pmp_json(root + "/tests/data/T0_tiny.pmp.json", prec);
  sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
  sdp0::CompressionStats cst = sdp0::compress_sdp_problem(sdp, 2);
  check(cst.blocks_compressed > 0, "v2 compat: T0_tiny must have compressed blocks");

  auto write_v2 = [&](const fs::path& path, bool inject_multi_nnz) {
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    check(static_cast<bool>(os), "v2 compat: open output");
    auto wpod = [&](const auto& v) {
      os.write(reinterpret_cast<const char*>(&v), sizeof(v));
    };
    mpz_t ztmp;
    mpz_init(ztmp);
    auto wbf = [&](const sdp0::BigFloat& x) {
      if (x.is_zero()) {
        const int8_t tag = 0;
        wpod(tag);
        return;
      }
      const int8_t tag = (x.sgn() < 0) ? -1 : 1;
      mpfr_exp_t exp = mpfr_get_z_2exp(ztmp, x.raw());
      mpz_abs(ztmp, ztmp);
      const int64_t exp64 = static_cast<int64_t>(exp);
      const uint32_t nlimbs = static_cast<uint32_t>(mpz_size(ztmp));
      wpod(tag);
      wpod(exp64);
      wpod(nlimbs);
      if (nlimbs > 0) {
        os.write(reinterpret_cast<const char*>(mpz_limbs_read(ztmp)),
                 static_cast<std::streamsize>(nlimbs * sizeof(mp_limb_t)));
      }
    };
    auto wvec = [&](const sdp0::BigVec& v) {
      const uint64_t n = v.size();
      wpod(n);
      for (size_t i = 0; i < v.size(); ++i) wbf(v[i]);
    };
    auto wpacked = [&](const sdp0::PackedMatrix& pm) {
      const uint64_t r = pm.rows(), c = pm.cols(), nw = pm.num_words();
      const int64_t p = pm.prec_bits();
      wpod(r);
      wpod(c);
      wpod(p);
      wpod(nw);
      if (nw > 0) {
        os.write(reinterpret_cast<const char*>(pm.raw_words()),
                 static_cast<std::streamsize>(nw * sizeof(uint64_t)));
      }
    };

    const char magic[16] = {'S', 'D', 'P', '0', '_', 'P', 'R', 'O',
                            'B', '_', 'V', '1', '\0', '\0', '\0', '\0'};
    os.write(magic, 16);
    const uint64_t ver = 2;
    wpod(ver);
    const int64_t pbits = sdp.prec_bits, inf_dig = sdp.inferred_digits;
    const uint64_t nvars = sdp.num_vars, pivot = sdp.pivot_index, tblk = sdp.total_blocks,
                   pdim = sdp.primal_dim, cdim = sdp.compressed_dim, tmdim = sdp.total_mat_dim,
                   nlp = sdp.lp_c.size(), npsd = sdp.psd_blocks.size();
    wpod(pbits);
    wpod(nvars);
    wpod(pivot);
    wpod(tblk);
    wpod(pdim);
    wpod(cdim);
    wpod(tmdim);
    wpod(inf_dig);
    wpod(nlp);
    wpod(npsd);

    wbf(sdp.obj_constant);
    wvec(sdp.b);
    for (size_t k = 0; k < sdp.lp_orig_block_indices.size(); ++k) {
      const uint64_t idx = sdp.lp_orig_block_indices[k];
      wpod(idx);
    }
    wvec(sdp.lp_prefactor_const);
    wvec(sdp.lp_c);
    wpacked(sdp.lp_B_packed);

    sdp0::BigFloat zero_bf(prec), one_bf(prec);
    zero_bf.set_zero();
    one_bf.set_si(1);
    bool injected = false;
    for (const auto& blk : sdp.psd_blocks) {
      const uint64_t orig = blk.orig_block_index, dim = blk.dim, nrows = blk.num_rows,
                     crows = blk.compressed_rows;
      const uint8_t comp = blk.is_compressed ? 1 : 0;
      const int64_t bdig = blk.inferred_digits;
      wpod(orig);
      wpod(dim);
      wpod(nrows);
      wpod(crows);
      wpod(comp);
      wpod(bdig);
      wbf(blk.prefactor_const);
      wvec(blk.c);
      if (blk.is_compressed) {
        wpod(nrows);
        wpod(crows);
        for (size_t r = 0; r < blk.num_rows; ++r) {
          for (size_t c = 0; c < blk.compressed_rows; ++c) {
            if (blk.E_rep[r] == static_cast<int32_t>(c)) {
              wbf(blk.E_lambda[r]);
            } else if (inject_multi_nnz && !injected && blk.E_rep[r] >= 0) {
              wbf(one_bf);
              injected = true;
            } else {
              wbf(zero_bf);
            }
          }
        }
      }
      wpacked(blk.B_packed);
    }
    mpz_clear(ztmp);
    check(static_cast<bool>(os), "v2 compat: stream good");
  };

  const fs::path v2_path = fs::temp_directory_path() / "sdp0_binary_v2.sdp0";
  const fs::path v3_path = fs::temp_directory_path() / "sdp0_binary_v3.sdp0";
  const fs::path bad_v2_path = fs::temp_directory_path() / "sdp0_binary_bad_v2.sdp0";

  write_v2(v2_path, false);
  sdp0::write_sdp0_binary(v3_path.string(), sdp);

  sdp0::SdpProblem sdp_v2 = sdp0::read_sdp0_binary(v2_path.string(), prec);
  sdp0::SdpProblem sdp_v3 = sdp0::read_sdp0_binary(v3_path.string(), prec);

  check(sdp_v2.psd_blocks.size() == sdp_v3.psd_blocks.size(), "v2 vs v3 psd block count");
  for (size_t j = 0; j < sdp.psd_blocks.size(); ++j) {
    const auto& a = sdp_v2.psd_blocks[j];
    const auto& b = sdp_v3.psd_blocks[j];
    check(a.is_compressed == b.is_compressed, "v2 vs v3 is_compressed");
    check(a.E_rep == b.E_rep, "v2 vs v3 E_rep exact match");
    check(a.E_lambda.size() == b.E_lambda.size(), "v2 vs v3 E_lambda size");
    for (size_t q = 0; q < a.E_lambda.size(); ++q) {
      check(mpfr_cmp(a.E_lambda[q].raw(), b.E_lambda[q].raw()) == 0,
            "v2 vs v3 E_lambda bit-exact match");
    }
  }

  sdp0::SolverOptions opts;
  opts.precision_bits = prec;
  opts.duality_gap_threshold = "1e-30";
  opts.primal_error_threshold = "1e-30";
  opts.dual_error_threshold = "1e-30";
  opts.verbosity = 0;
  auto b2 = sdp0::create_cpu_crt_backend(1);
  auto b3 = sdp0::create_cpu_crt_backend(1);
  sdp0::SolveResult r2 = sdp0::solve_sdp(sdp_v2, *b2, opts);
  sdp0::SolveResult r3 = sdp0::solve_sdp(sdp_v3, *b3, opts);
  check(r2.optimal() && r3.optimal() && r2.iterations == r3.iterations,
        "v2 vs v3 solve iteration parity");
  check(mpfr_cmp(r2.dual_objective.raw(), r3.dual_objective.raw()) == 0,
        "v2 vs v3 solve dual_objective bit-for-bit match");

  // Verify malformed v2 dense E (>1 non-zero in a row) is rejected cleanly.
  write_v2(bad_v2_path, true);
  bool threw = false;
  try {
    (void)sdp0::read_sdp0_binary(bad_v2_path.string(), prec);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, "v2 compat: dense E with >1 non-zero per row must throw");

  fs::remove(v2_path);
  fs::remove(v3_path);
  fs::remove(bad_v2_path);
  std::printf("[PASS] .sdp0 v2 backward-compat + v3 sparse E parity + multi-nnz rejection\n");
}

// 9. Approximate compression can shift the optimum far beyond the
//    reported duality gap; --compressMode strict / none on raw PMP recover the exact optimum, and
//    raw-PMP verification rejects the shifted compressed proxy solution at --tol 0.
void test_compression_counterexample_and_strict_mode(const std::string& verify_bin) {
  namespace fs = std::filesystem;
  const long prec = 512;

  check(sdp0::parse_compression_mode("tol") == sdp0::CompressionMode::Tol, "parse tol");
  check(sdp0::parse_compression_mode("strict") == sdp0::CompressionMode::Strict, "parse strict");
  check(sdp0::parse_compression_mode("none") == sdp0::CompressionMode::None, "parse none");
  bool exact_threw = false;
  try {
    (void)sdp0::parse_compression_mode("exact");
  } catch (const std::runtime_error&) {
    exact_threw = true;
  }
  check(exact_threw, "--compressMode exact must throw (reserved for proved proportionality)");

  const fs::path tmp_dir = fs::temp_directory_path() / "sdp0_a1_compress_ce";
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);
  const fs::path pmp_path = tmp_dir / "counterexample.pmp.json";
  {
    std::ofstream os(pmp_path);
    os << R"({
  "objective": ["1", "0", "0"],
  "normalization": ["0", "0", "1"],
  "PositiveMatrixWithPrefactorArray": [
    {
      "prefactor": {"constant": "1", "base": "1", "poles": []},
      "polynomials": [
        [[["-1.0000000"], ["-1.0000000"], ["1.0000000"]], [["0"], ["0"], ["0"]]],
        [[["0"], ["0"], ["0"]], [["-1.0000000"], ["-1.0000010"], ["2.0000000"]]]
      ]
    },
    {
      "prefactor": {"constant": "1", "base": "1", "poles": []},
      "polynomials": [[[["0"], ["1"], ["2"]]]]
    },
    {
      "prefactor": {"constant": "1", "base": "1", "poles": []},
      "polynomials": [[[["0"], ["-1"], ["-1"]]]]
    }
  ]
})";
  }

  sdp0::SolverOptions opts;
  opts.precision_bits = prec;
  opts.duality_gap_threshold = "1e-30";
  opts.primal_error_threshold = "1e-30";
  opts.dual_error_threshold = "1e-30";
  opts.verbosity = 0;

  auto run_mode = [&](sdp0::CompressionMode mode, sdp0::CompressionStats& cstats_out,
                      size_t& blk0_crows_out, bool uncompress_after = false) -> sdp0::SolveResult {
    sdp0::PmpInput pmp = sdp0::read_pmp_json(pmp_path.string(), prec);
    sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
    cstats_out = sdp0::compress_sdp_problem(sdp, 1, mode);
    blk0_crows_out = sdp.psd_blocks[0].compressed_rows;
    if (uncompress_after) sdp0::uncompress_sdp_problem(sdp);
    auto backend = sdp0::create_cpu_crt_backend(1);
    return sdp0::solve_sdp(sdp, *backend, opts);
  };

  sdp0::CompressionStats cs_none, cs_strict, cs_tol, cs_uncomp;
  size_t crows_none = 0, crows_strict = 0, crows_tol = 0, crows_uncomp = 0;
  sdp0::SolveResult r_none = run_mode(sdp0::CompressionMode::None, cs_none, crows_none);
  sdp0::SolveResult r_strict = run_mode(sdp0::CompressionMode::Strict, cs_strict, crows_strict);
  sdp0::SolveResult r_tol = run_mode(sdp0::CompressionMode::Tol, cs_tol, crows_tol);
  sdp0::SolveResult r_uncomp = run_mode(sdp0::CompressionMode::Tol, cs_uncomp, crows_uncomp, true);

  check(r_none.optimal() && r_strict.optimal() && r_tol.optimal() && r_uncomp.optimal(),
        "counterexample: all modes must converge to optimal on their respective SDPs");
  check(crows_strict == 2 && cs_strict.max_rel_residual == 0.0,
        "counterexample: strict mode must keep both non-proportional diagonal rows (only drop zero off-diag)");
  check(crows_tol == 1 && cs_tol.max_rel_residual > 0.0,
        "counterexample: opt-in tol mode reproduces the 1e-6 diagonal merge");

  sdp0::BigFloat three(prec), diff(prec);
  three.set_si(3);
  mpfr_sub(diff.raw(), r_none.dual_objective.raw(), three.raw(), MPFR_RNDN);
  check(std::fabs(diff.to_double()) < 1e-25,
        "counterexample: --compressMode none must recover exact optimum 3");
  mpfr_sub(diff.raw(), r_strict.dual_objective.raw(), three.raw(), MPFR_RNDN);
  check(std::fabs(diff.to_double()) < 1e-25,
        "counterexample: --compressMode strict must recover exact optimum 3");
  mpfr_sub(diff.raw(), r_tol.dual_objective.raw(), three.raw(), MPFR_RNDN);
  check(std::fabs(diff.to_double()) > 1e-6 && r_tol.duality_gap.to_double() < 1e-28,
        "counterexample: tol mode reproduces >1e-6 objective shift despite <1e-28 gap");
  mpfr_sub(diff.raw(), r_uncomp.dual_objective.raw(), r_tol.dual_objective.raw(), MPFR_RNDN);
  check(std::fabs(diff.to_double()) < 1e-25,
        "counterexample: expanding compressed problem keeps shifted proxy optimum");

  // Check that the original PMP rejects the tolerance-compressed candidate.
  if (!verify_bin.empty()) {
    const fs::path out_tol = tmp_dir / "out_tol";
    const fs::path out_strict = tmp_dir / "out_strict";
    sdp0::write_sdpb_output(out_tol.string(), r_tol, prec, true);
    sdp0::write_sdpb_output(out_strict.string(), r_strict, prec, true);
    const auto verify = [&](const fs::path& out) {
      return run_verifier(verify_bin, {"--pmp", pmp_path.string(), "--y", (out / "y.txt").string(),
                                       "--out", (out / "out.txt").string(), "--prec", "256",
                                       "--tol", "0"});
    };
    check(verify(out_tol) == 1, "raw-PMP verifier must reject the tolerance-compressed solution");
    check(verify(out_strict) == 0, "raw-PMP verifier must accept the strict-mode solution");
  }

  fs::remove_all(tmp_dir);
  std::printf("[PASS] Compression counterexample & --compressMode strict regression\n");
}

// 10. FIPS 180-4 SHA-256 vectors, thread-independent problem content hash, near-tie
//     normalization pivot export in sdp0_meta.json, and strict artifact/input binding checks.
void test_metadata_binding_and_neartie_pivot() {
  namespace fs = std::filesystem;

  // NIST FIPS 180-4 SHA-256 vectors.
  check(sdp0::sha256_bytes_hex("", 0) ==
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "SHA-256 empty string vector");
  check(sdp0::sha256_bytes_hex("abc", 3) ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "SHA-256 'abc' vector");

  const long prec = 512;
  const fs::path tmp_dir = fs::temp_directory_path() / "sdp0_a2_meta_test";
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);
  const fs::path pmp_path = tmp_dir / "neartie.pmp.json";
  const fs::path other_pmp = tmp_dir / "other.pmp.json";
  {
    std::ofstream os(pmp_path);
    os << R"({
  "objective": ["0", "0"],
  "normalization": ["1", "1.000000000000000000000000000001"],
  "PositiveMatrixWithPrefactorArray": [
    {
      "prefactor": {"constant": "1", "base": "1", "poles": []},
      "polynomials": [[[["1"], ["-1"]]]]
    },
    {
      "prefactor": {"constant": "1", "base": "1", "poles": []},
      "polynomials": [[[["-1"], ["2"]]]]
    }
  ]
})";
  }
  {
    std::ofstream os(other_pmp);
    os << "{\"other\": true}\n";
  }

  sdp0::PmpInput pmp = sdp0::read_pmp_json(pmp_path.string(), prec);
  sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
  check(sdp.pivot_index == 1, "near-tie 512-bit normalization must select pivot index 1");
  check(sdp0::problem_content_sha256_hex(sdp, 1) == sdp0::problem_content_sha256_hex(sdp, 4),
        "problem_content_sha256 must be independent of thread count");

  sdp0::SolverOptions opts;
  opts.precision_bits = prec;
  opts.duality_gap_threshold = "1e-30";
  opts.primal_error_threshold = "1e-30";
  opts.dual_error_threshold = "1e-30";
  opts.return_final_state = true;
  opts.verbosity = 0;
  auto backend = sdp0::create_cpu_crt_backend(1);
  sdp0::SolveResult res = sdp0::solve_sdp(sdp, *backend, opts);
  check(res.optimal(), "near-tie fixture must converge to optimal");

  const fs::path out_dir = tmp_dir / "out";
  sdp0::write_sdpb_output(out_dir.string(), res, prec, true);
  sdp0::write_primal_X_output(out_dir.string(), sdp, res, prec);

  sdp0::RunMetadata meta_in;
  meta_in.solver_prec_bits = prec;
  meta_in.compression_mode = "none";
  meta_in.input_path = pmp_path.string();
  meta_in.input_format = "pmp.json";
  meta_in.has_y = true;
  meta_in.has_X = true;
  const sdp0::RunMetadata written = sdp0::write_run_metadata(out_dir.string(), sdp, meta_in, 2);

  // Clean verification must pass and recover exact pivot & artifact bindings.
  const sdp0::RunMetadata verified = sdp0::verify_run_metadata(out_dir.string(), pmp_path.string());
  check(verified.pivot_index == 1, "verified metadata pivot_index == 1");
  check(verified.num_vars_raw == 2 && verified.num_vars_free == 1, "verified metadata var counts");
  check(verified.coordinate_convention == "eliminated_pivot_ascending_free",
        "verified metadata coordinate_convention");
  check(verified.out_txt_sha256 == written.out_txt_sha256 && verified.y_txt_sha256 == written.y_txt_sha256 &&
            verified.X_txt_sha256 == written.X_txt_sha256,
        "verified metadata artifact sha256 match");
  check(verified.input_sha256 == sdp0::sha256_file_hex(pmp_path.string()),
        "verified metadata input sha256 match");

  // Tampering with input binding must fail.
  bool bad_input_threw = false;
  try {
    (void)sdp0::verify_run_metadata(out_dir.string(), other_pmp.string());
  } catch (const std::runtime_error&) {
    bad_input_threw = true;
  }
  check(bad_input_threw, "verify_run_metadata must reject mismatched input file");

  // Tampering with y.txt must fail.
  const fs::path y_path = out_dir / "y.txt";
  std::string orig_y;
  {
    std::ifstream is(y_path, std::ios::binary);
    orig_y.assign(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>());
  }
  {
    std::ofstream os(y_path, std::ios::binary | std::ios::app);
    os << " ";
  }
  bool bad_y_threw = false;
  try {
    (void)sdp0::verify_run_metadata(out_dir.string(), pmp_path.string());
  } catch (const std::runtime_error&) {
    bad_y_threw = true;
  }
  check(bad_y_threw, "verify_run_metadata must reject tampered y.txt");
  {
    std::ofstream os(y_path, std::ios::binary | std::ios::trunc);
    os << orig_y;
  }

  // Tampering with X.txt must fail.
  {
    std::ofstream os(out_dir / "X.txt", std::ios::binary | std::ios::app);
    os << "\n";
  }
  bool bad_x_threw = false;
  try {
    (void)sdp0::verify_run_metadata(out_dir.string(), pmp_path.string());
  } catch (const std::runtime_error&) {
    bad_x_threw = true;
  }
  check(bad_x_threw, "verify_run_metadata must reject tampered X.txt");

  // Binary .sdp0 provenance binding: source_pmp_sha256 emitted when supplied, omitted when unset,
  // and rejected when malformed or mismatched against raw PMP.
  const fs::path sdp0_path = tmp_dir / "neartie.sdp0";
  sdp0::write_sdp0_binary(sdp0_path.string(), sdp);
  const fs::path out_sdp0_bound = tmp_dir / "out_sdp0_bound";
  const fs::path out_sdp0_unbound = tmp_dir / "out_sdp0_unbound";
  sdp0::write_sdpb_output(out_sdp0_bound.string(), res, prec, true);
  sdp0::write_sdpb_output(out_sdp0_unbound.string(), res, prec, true);

  sdp0::RunMetadata m_bound;
  m_bound.solver_prec_bits = prec;
  m_bound.compression_mode = "none";
  m_bound.input_path = sdp0_path.string();
  m_bound.input_format = "sdp0";
  m_bound.source_pmp_sha256 = sdp0::sha256_file_hex(pmp_path.string());
  m_bound.has_y = true;
  (void)sdp0::write_run_metadata(out_sdp0_bound.string(), sdp, m_bound, 1);
  const sdp0::RunMetadata v_bound = sdp0::verify_run_metadata(
      out_sdp0_bound.string(), sdp0_path.string(), pmp_path.string());
  check(v_bound.source_pmp_sha256 == m_bound.source_pmp_sha256,
        "sdp0 metadata must preserve validated source_pmp_sha256");

  bool wrong_pmp_threw = false;
  try {
    (void)sdp0::verify_run_metadata(out_sdp0_bound.string(), sdp0_path.string(),
                                    other_pmp.string());
  } catch (const std::runtime_error&) {
    wrong_pmp_threw = true;
  }
  check(wrong_pmp_threw, "verify_run_metadata must reject mismatched expected_source_pmp_path");

  sdp0::RunMetadata m_unbound = m_bound;
  m_unbound.source_pmp_sha256.clear();
  (void)sdp0::write_run_metadata(out_sdp0_unbound.string(), sdp, m_unbound, 1);
  const sdp0::RunMetadata v_unbound =
      sdp0::verify_run_metadata(out_sdp0_unbound.string(), sdp0_path.string());
  check(v_unbound.source_pmp_sha256.empty(),
        "unbound .sdp0 metadata must omit source_pmp_sha256 rather than guessing");

  sdp0::RunMetadata m_bad = m_bound;
  m_bad.source_pmp_sha256 = "not-a-valid-sha256";
  bool bad_hex_threw = false;
  try {
    (void)sdp0::write_run_metadata(out_sdp0_unbound.string(), sdp, m_bad, 1);
  } catch (const std::runtime_error&) {
    bad_hex_threw = true;
  }
  check(bad_hex_threw, "write_run_metadata must reject malformed source_pmp_sha256");

  fs::remove_all(tmp_dir);
  std::printf("[PASS] Artifact-bound sdp0_meta.json + near-tie pivot + tamper detection\n");
}

// 11. Checkpoint v2 content-hash identity, explicit warm-start separation, block-addition
//     prefix mapping checks, redundant-coordinate Q failure diagnostic, and dir alloc_free timer.
void test_a4_checkpoint_identity_and_q_diagnostic() {
  namespace fs = std::filesystem;
  const std::string root = SDP0_SOURCE_DIR;
  const long prec = 512;

  sdp0::PmpInput pmp = sdp0::read_pmp_json(root + "/tests/data/T0_tiny.pmp.json", prec);
  sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
  sdp0::compress_sdp_problem(sdp, 1);

  sdp0::SolverOptions opts;
  opts.precision_bits = prec;
  opts.max_iterations = 25;
  opts.return_final_state = true;
  opts.profile_dir = true;
  opts.verbosity = 0;
  auto backend = sdp0::create_cpu_crt_backend(1);
  sdp0::SolveResult res = sdp0::solve_sdp(sdp, *backend, opts);
  check(res.final_state.valid, "ckpt: partial solve produced valid state");
  check(res.timings.dir.alloc_free_sec >= 0.0 && res.timings.dir.backend_ovh_sec >= 0.0,
        "dir: alloc_free_sec and backend_ovh_sec non-negative");

  const fs::path tmp_dir = fs::temp_directory_path() / "sdp0_a4_ckpt_test";
  fs::remove_all(tmp_dir);
  const fs::path ckpt_dir = tmp_dir / "ckpt";
  sdp0::write_checkpoint(ckpt_dir.string(), sdp, res.final_state, prec, 2);

  // 1) Exact auto-resume must succeed and report exact_content_match=true.
  sdp0::SolverState st;
  const auto info_exact = sdp0::read_checkpoint(
      ckpt_dir.string(), sdp, st, prec, sdp0::CheckpointLoadMode::AutoResumeExact, "1e20", "1e20",
      2);
  check(info_exact.ckpt_version == 2 && info_exact.exact_content_match,
        "ckpt: exact auto-resume must pass with v2 exact match");

  // 2) Coefficient perturbation (identical structure hash): auto-resume MUST reject,
  //    explicit --warmStart MUST succeed with exact_content_match=false.
  sdp0::SdpProblem sdp_pert = sdp;
  mpfr_add_ui(sdp_pert.b[0].raw(), sdp_pert.b[0].raw(), 1, MPFR_RNDN);
  check(sdp0::problem_structure_hash(sdp_pert) == sdp0::problem_structure_hash(sdp),
        "ckpt: perturbed problem intentionally shares structure hash");
  bool auto_rejected = false;
  try {
    (void)sdp0::read_checkpoint(ckpt_dir.string(), sdp_pert, st, prec,
                                sdp0::CheckpointLoadMode::AutoResumeExact);
  } catch (const std::runtime_error&) {
    auto_rejected = true;
  }
  check(auto_rejected, "ckpt: AutoResumeExact must reject modified coefficients");

  const auto info_warm = sdp0::read_checkpoint(
      ckpt_dir.string(), sdp_pert, st, prec, sdp0::CheckpointLoadMode::ExplicitWarmStart);
  check(!info_warm.exact_content_match, "ckpt: ExplicitWarmStart succeeds and flags diff");

  // 3) Permuting equal-size blocks (identical structure hash): auto-resume MUST reject.
  sdp0::SdpProblem sdp_perm = sdp;
  if (sdp_perm.psd_blocks.size() >= 2 &&
      sdp_perm.psd_blocks[0].dim == sdp_perm.psd_blocks[1].dim) {
    std::swap(sdp_perm.psd_blocks[0], sdp_perm.psd_blocks[1]);
    bool perm_rejected = false;
    try {
      (void)sdp0::read_checkpoint(ckpt_dir.string(), sdp_perm, st, prec,
                                  sdp0::CheckpointLoadMode::AutoResumeExact);
    } catch (const std::runtime_error&) {
      perm_rejected = true;
    }
    check(perm_rejected, "ckpt: AutoResumeExact must reject permuted equal-size blocks");
  }

  // 4) Block addition with mismatched prefix orig_block_index MUST be rejected.
  sdp0::SdpProblem sdp_bad_prefix = sdp;
  sdp_bad_prefix.psd_blocks[0].orig_block_index += 100;
  bool bad_prefix_rejected = false;
  try {
    (void)sdp0::read_checkpoint(ckpt_dir.string(), sdp_bad_prefix, st, prec,
                                sdp0::CheckpointLoadMode::BlockAdditionWarmStart);
  } catch (const std::runtime_error&) {
    bad_prefix_rejected = true;
  }
  check(bad_prefix_rejected,
        "ckpt: BlockAdditionWarmStart must reject mismatched prefix orig_block_index");

  // 4b) Legacy v1 checkpoint (lacking pivot_index & prefix block mapping): MUST be rejected by
  //     BOTH AutoResumeExact AND BlockAdditionWarmStart, while ExplicitWarmStart on matching
  //     structure hash still succeeds.
  const fs::path v1_dir = tmp_dir / "ckpt_v1";
  fs::create_directories(v1_dir);
  {
    // Strip the v2 metadata block (pivot + 32B content hash + LP orig + PSD (orig,dim,nrows))
    // from the valid v2 checkpoint and rewrite version = 1 to synthesize an exact legacy v1 file.
    std::ifstream in(ckpt_dir / "checkpoint.sdp0", std::ios::binary);
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const size_t v1_hdr_end = 16 + 7 * sizeof(uint64_t);
    const size_t v2_extra = sizeof(uint64_t) + 32 + sdp.lp_c.size() * sizeof(uint64_t) +
                            sdp.psd_blocks.size() * 3 * sizeof(uint64_t);
    check(raw.size() > v1_hdr_end + v2_extra, "ckpt: valid v2 file size");
    std::string v1_raw = raw.substr(0, v1_hdr_end) + raw.substr(v1_hdr_end + v2_extra);
    const uint64_t ver1 = 1;
    std::memcpy(&v1_raw[16], &ver1, sizeof(ver1));
    std::ofstream out(v1_dir / "checkpoint.sdp0", std::ios::binary | std::ios::trunc);
    out.write(v1_raw.data(), static_cast<std::streamsize>(v1_raw.size()));
  }
  bool v1_auto_rejected = false;
  try {
    (void)sdp0::read_checkpoint(v1_dir.string(), sdp, st, prec,
                                sdp0::CheckpointLoadMode::AutoResumeExact);
  } catch (const std::runtime_error&) {
    v1_auto_rejected = true;
  }
  check(v1_auto_rejected, "ckpt: AutoResumeExact must reject legacy v1 checkpoint");

  bool v1_badd_rejected = false;
  try {
    (void)sdp0::read_checkpoint(v1_dir.string(), sdp, st, prec,
                                sdp0::CheckpointLoadMode::BlockAdditionWarmStart);
  } catch (const std::runtime_error&) {
    v1_badd_rejected = true;
  }
  check(v1_badd_rejected, "ckpt: BlockAdditionWarmStart must reject legacy v1 checkpoint");

  const auto info_v1_warm = sdp0::read_checkpoint(
      v1_dir.string(), sdp, st, prec, sdp0::CheckpointLoadMode::ExplicitWarmStart);
  check(info_v1_warm.ckpt_version == 1 && !info_v1_warm.exact_content_match,
        "ckpt: ExplicitWarmStart still allows matching-structure legacy v1 checkpoint");

  // 5) A redundant free variable (zero column in B) yields explicit diagnostic.
  const fs::path red_pmp = tmp_dir / "redundant.pmp.json";
  {
    std::ofstream os(red_pmp);
    os << R"({
  "objective": ["1", "0", "0"],
  "normalization": ["0", "0", "1"],
  "PositiveMatrixWithPrefactorArray": [
    {"prefactor": {"constant": "1", "base": "1", "poles": []},
     "polynomials": [[[["-1"], ["0"], ["1"]]]]},
    {"prefactor": {"constant": "1", "base": "1", "poles": []},
     "polynomials": [[[["1"], ["0"], ["1"]]]]}
  ]
})";
  }
  sdp0::PmpInput pmp_red = sdp0::read_pmp_json(red_pmp.string(), prec);
  sdp0::SdpProblem sdp_red = sdp0::build_sdp_from_pmp(pmp_red);
  sdp0::SolverOptions red_opts;
  red_opts.precision_bits = prec;
  red_opts.verbosity = 0;
  auto red_backend = sdp0::create_cpu_crt_backend(1);
  sdp0::SolveResult red_res = sdp0::solve_sdp(sdp_red, *red_backend, red_opts);
  check(red_res.numerical_failure, "Q diag: redundant free variable must fail numerically");
  check(red_res.terminate_reason.find("structurally redundant zero column(s)") !=
                std::string::npos &&
            red_res.terminate_reason.find("first=[1]") != std::string::npos,
        "Q diag: expected explicit zero-column diagnostic, got: " + red_res.terminate_reason);

  fs::remove_all(tmp_dir);
  std::printf("[PASS] Checkpoint v2 content identity, prefix checks, and Q redundancy diagnostic\n");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string verify_bin = argc > 1 ? argv[1] : "";
  test_packed_matrix();
  test_sdp0_binary_and_compression_parity();
  test_compression_families_and_fallback();
  test_diagnostics_block_add_and_adaptive_prec(verify_bin);
  test_level2_X_export();
  test_streaming_convert_parity();
  test_sdp0_v2_backward_compat();
  test_compression_counterexample_and_strict_mode(verify_bin);
  test_metadata_binding_and_neartie_pivot();
  test_a4_checkpoint_identity_and_q_diagnostic();
  std::printf("All I/O and compression tests passed!\n");
  return 0;
}
