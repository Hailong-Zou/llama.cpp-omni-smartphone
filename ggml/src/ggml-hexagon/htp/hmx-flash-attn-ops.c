// HMX-accelerated Flash Attention for prefill (neq1 >= 32).
// Ported from htp-ops-lib/src/dsp/ops/flash_attn.c, adapted to the htp/ codebase.

#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <assert.h>
#include <HAP_compute_res.h>
#include <HAP_farf.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-dma.h"
#include "hmx-profile.h"
#include "hmx-queue.h"
#include "hmx-utils.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "hvx-dump.h"
#include "hvx-reduce.h"
#include "hvx-utils.h"
#include "vtcm-utils.h"
#include "worker-pool.h"

// ============================================================================
// Constants
// ============================================================================

// Tile constants from hmx-utils.h
// HMX_FP16_TILE_N_ROWS  = 32
// HMX_FP16_TILE_N_COLS  = 32
// HMX_FP16_TILE_N_ELMS  = 1024
// HMX_FP16_TILE_SIZE    = 2048

// ============================================================================
// Dynamic block size computation (GQA-aware)
// ============================================================================

// Exact VTCM usage for a given (gqa_factor, DK, DV, Br, Bc) configuration.
// g_br = hex_align_up(gqa_factor * Br, 32) replaces Br for all Q/O/S/P/D dimensions.
// Layout: Q + O_ping + O_pong + K_dma*2 + V_dma*2 + K_tile + V_tile + S + P + D + vectors + scales + Q_dma
// Mask is DMA'd into a VTCM buffer (Br rows per KV block) to avoid DDR reads in softmax.
// Q is DMA'd into a VTCM buffer (one Q block, in the Q type) before the conversion into Q tiles.
static size_t hmx_fa_compute_vtcm_usage(size_t gqa_factor, size_t DK, size_t DV, size_t Br, size_t Bc, size_t n_threads,
                                        size_t q_elem_size, bool s_double) {
    const size_t g_br         = hex_align_up(gqa_factor * Br, HMX_FP16_TILE_N_ROWS);
    const size_t q_tile_size  = hex_align_up(g_br * DK * sizeof(__fp16), 4096);    // Q:  [g_br, DK]
    const size_t q_dma_size   = hex_align_up(g_br * DK * q_elem_size, 4096);       // Q DMA: [g_br, DK] in the Q type
    const size_t o_tile_size  = hex_align_up(g_br * DV * sizeof(__fp16), 4096);    // O:  [g_br, DV] x2 ping-pong
    const size_t k_dma_size   = hex_align_up(Bc * hex_round_up(DK * sizeof(__fp16), 128), 4096);      // K DMA: [Bc, DK] x2 double-buf
    const size_t v_dma_size   = hex_align_up(Bc * hex_round_up(DV * sizeof(__fp16), 128), 4096);      // V DMA: [Bc, DV] x2 double-buf
    const size_t k_tile_size  = hex_align_up(Bc * DK * sizeof(__fp16), 4096);      // K tiles: [Bc, DK] interleaved
    const size_t v_tile_size  = hex_align_up(Bc * DV * sizeof(__fp16), 4096);      // V tiles: [Bc, DV] interleaved
    const size_t s_tile_size  = hex_align_up(g_br * Bc * sizeof(__fp16), 4096);    // S/P:[g_br, Bc]
    const size_t d_tile_size  = hex_align_up(g_br * HMX_FP16_TILE_N_COLS * sizeof(__fp16), 4096);  // D: diagonal tiles
    const size_t col_vec_size = hex_align_up(g_br * sizeof(__fp16), 256);          // m, l, etc.
    const size_t row_vec_size = hex_align_up(Bc * sizeof(__fp16), 256);
    const size_t m_line_size  = hex_align_up(Bc * sizeof(__fp16), 128);
    const size_t m_buf_size   = hex_align_up(Br * m_line_size, 4096);
    const size_t slopes_size  = hex_align_up(g_br * sizeof(__fp16), 128);

    return   q_tile_size * 1               // Q tiles
           + o_tile_size * 2               // O ping-pong
           + k_dma_size  * 2               // K DMA x2
           + v_dma_size  * 2               // V DMA x2
           + k_tile_size * 2               // K tiles x2 (the pipeline interleaves the next block)
           + v_tile_size * 3               // V tiles x3 (O_update(b-1) reads one while b+1 is interleaved)
           + s_tile_size * (s_double ? 4 : 3)  // S (x2 with s_double: QK(b+1) during softmax(b)) + P x2
           + d_tile_size * 2               // D x2 (diagonal tiles of the diagonal matrix)
           + col_vec_size * 4              // m_vec, l_vec, s_rowmax, p_rowsum
           + row_vec_size * 2 * n_threads  // per-thread softmax row scratch
           + m_buf_size * 1                // mask VTCM buffer [Br rows]
           + slopes_size                   // Slopes
           + 256 * 2                       // HMX scales (id + qk)
           + q_dma_size * 2;               // Q DMA buffers (the next Q block is prefetched)
}

// ============================================================================
// FP16 exp2 polynomial (ported from htp-ops-lib/include/dsp/hvx_math.h)
// ============================================================================
// 5th-order Horner polynomial for exp2(x) in qf16/hf16 domain.  Input must be
// ≤ 0 (safe softmax invariant — overflow handling omitted).  ~18 ALU ops per
// 64 fp16 lanes, fully parallel across HVX threads (no scatter/gather engine).
// Replaces the F32 round-trip (qf16→f32→exp→f32→f16, ~44 ops for 2×32 lanes).
static inline HVX_Vector hvx_exp2_hf(HVX_Vector x_v) {
    const HVX_Vector zero_v = Q6_V_vzero();

    // exp2(x) is 0 in fp16 below -24; the clamp keeps -inf (masked or padding scores) out of the int16 k
    x_v = Q6_Vhf_vmax_VhfVhf(x_v, Q6_Vh_vsplat_R(0xcf80));  // fp16 -30.0

    // k = trunc(x), toward zero: ceil(x) for x <= 0;  f = (float)k;  frac = x - f in (-1, 0]
    HVX_Vector k_v = Q6_Vh_equals_Vhf(x_v);
    HVX_Vector f_v = Q6_Vhf_equals_Vh(k_v);

    HVX_Vector x_qf16 = Q6_Vqf16_vsub_VhfVhf(x_v, f_v);  // fractional part in qf16

    // Horner, degree 3 (relative least-squares fit of 2^x on (-1, 0], max relative error 2.7e-4 in exact
    // arithmetic with these fp16 coefficients): y = ((C3*x + C2)*x + C1)*x + 1
    HVX_Vector y = Q6_Vqf16_vmpy_Vqf16Vhf(x_qf16, Q6_Vh_vsplat_R(0x291a));   // C3*x (C3 in fp16)
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x3368));        // + C2
    y            = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x3988));        // + C1
    y            = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x3c00));        // + 1.0

    // Combine polynomial (mantissa) with integer part (exponent): result = y * 2^k. y is in (0.5, 1] (exponent
    // field 14 or 15), so k >= -14 keeps the exponent field >= 0, and k < -14 gives 0 (2^-15 and below)
    y                          = Q6_Vhf_equals_Vqf16(y);
    HVX_VectorPred q_underflow = Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(-14), k_v);
    y                          = Q6_Vh_vaslacc_VhVhR(y, k_v, 10);
    return Q6_V_vmux_QVV(q_underflow, zero_v, y);
}

#define FA_MIN_KV_BLOCKS 3

// Cost-based (Br, Bc) search for flash attention with pipeline constraint.
//
// VTCM model (same as before):
//   overhead + g_br * per_gbr + g_br² * per_gbr2 + Bc * per_bc + g_br * Bc * per_gbr_bc
//
// Cost model (minimization objective):
//   Q * (c_q_fixed + K * c_iter_fixed),  where Q = ceil(qo/Br), K = ceil(kv/Bc)
static int hmx_fa_find_chunk_size(size_t * Br_out,
                                  size_t * Bc_out,
                                  size_t   gqa_factor,
                                  size_t   DK,
                                  size_t   DV,
                                  size_t   qo_len,
                                  size_t   kv_len,
                                  size_t   vtcm_budget,
                                  size_t   n_threads,
                                  size_t   q_elem_size,
                                  bool     vpm_blocks,
                                  bool     one_block) {
    const size_t T       = HMX_FP16_TILE_N_ROWS;  // 32
    const size_t br_unit = hmx_ceil_div(T, gqa_factor);
    // Bc must be a multiple of 64 so that n_tiles_per_bc is even.  The softmax
    // P-tile write uses a dual-tile pattern (vshuff + two stores 16 slots apart)
    // that would race across r0 blocks if the last dual-tile is half-occupied.
    // See .cursor/todos/hmx-flash-attn-bc-search-space.md for the perf trade-off.
    const size_t bc_unit = HMX_FP16_TILE_N_COLS * 2;  // 64
    const size_t fp16    = sizeof(__fp16);

    // Approximate per-unit VTCM costs (without per-buffer alignment padding).
    const size_t per_gbr  = (DK + 2 * DV + 2 * T) * fp16 + 4 * fp16 + 2 * DK * q_elem_size;  // Q + O×2 + D×2 + 4 col vectors + Q DMA×2
    const size_t per_gbr2 = 0;
    const size_t per_bc =
        (4 * DK + 5 * DV) * fp16 + 2 * n_threads * fp16;      // K_dma×2 + V_dma×2 + K_tile×2 + V_tile×3 + row bufs
    const size_t per_gbr_bc = (vpm_blocks ? 4 : 3) * fp16;    // S (×2 with vpm_blocks) + P×2

    const size_t overhead = 256 * 2 + 14 * 4096;

    if (vtcm_budget <= overhead) {
        return -1;
    }
    const size_t usable = vtcm_budget - overhead;

    // Br_max: one Q block for all of qo_len (the last Q tile rows are padding)
    const size_t Br_max = hex_align_up(qo_len, br_unit);

    // Pipeline constraint: cap Bc so n_kv_blocks >= FA_MIN_KV_BLOCKS.
    // Only relax when kv_len is too short to form enough blocks.
    // one_block: the whole KV in one block, without the pipeline
    const bool   can_pipeline = (!one_block && kv_len >= FA_MIN_KV_BLOCKS * bc_unit && n_threads >= 2);
    size_t       Bc_limit     = one_block    ? hex_align_up(kv_len, bc_unit) :
                                can_pipeline ? hex_align_down(kv_len / FA_MIN_KV_BLOCKS, bc_unit) :
                                               (kv_len >= bc_unit ? hex_align_down(kv_len, bc_unit) : bc_unit);
    // vpm_blocks: the largest Bc that still gives FA_MIN_KV_BLOCKS blocks (1032: 384 x 3 instead of 320 x 4), and two
    // S buffers
    if (can_pipeline && vpm_blocks) {
        const size_t bc_up = hex_align_up(hmx_ceil_div(kv_len, FA_MIN_KV_BLOCKS), bc_unit);
        if (hmx_ceil_div(kv_len, bc_up) >= FA_MIN_KV_BLOCKS) {
            Bc_limit = bc_up;
        }
    }
    // Cost coefficients calibrated from profiling
    const size_t c_q_fixed    = 1400;  // per-Q-block: q_load + epilogue o_update + o_norm + o_store
    const size_t c_iter_fixed = 200;   // per-KV-iter: HMX queue push/pop + DMA pop + barriers

    size_t best_cost = SIZE_MAX, best_mn = 0;
    size_t best_Br = 0, best_Bc = 0;

    for (size_t Br = Br_max; Br >= br_unit; Br -= br_unit) {
        const size_t g_br = hex_align_up(gqa_factor * Br, T);

        // g_br-dependent VTCM cost: g_br * per_gbr + g_br² * per_gbr2
        const size_t gbr_cost = g_br * per_gbr + g_br * g_br * per_gbr2;
        if (gbr_cost >= usable) {
            if (Br == br_unit) {
                break;
            }
            continue;
        }

        // Analytically solve for max Bc:
        //   remain >= Bc * (per_bc + g_br * per_gbr_bc + Br * fp16_mask)
        // The Br * fp16 term accounts for the VTCM mask buffer [Br × Bc].
        const size_t remain   = usable - gbr_cost;
        const size_t bc_denom = per_bc + g_br * per_gbr_bc + Br * fp16;
        size_t       Bc       = hex_smin(hex_align_down(remain / bc_denom, bc_unit), Bc_limit);
        if (Bc < bc_unit) {
            if (Br == br_unit) {
                break;
            }
            continue;
        }

        // Exact VTCM verification (alignment padding may push over budget)
        while (Bc >= bc_unit && hmx_fa_compute_vtcm_usage(gqa_factor, DK, DV, Br, Bc, n_threads, q_elem_size, vpm_blocks) > vtcm_budget) {
            Bc -= bc_unit;
        }
        if (Bc < bc_unit) {
            if (Br == br_unit) {
                break;
            }
            continue;
        }

        const size_t q_blocks  = (qo_len + Br - 1) / Br;
        const size_t kv_blocks = (kv_len + Bc - 1) / Bc;
        const size_t cost      = q_blocks * (c_q_fixed + kv_blocks * c_iter_fixed);
        const size_t mn        = Br * Bc;

        if (cost < best_cost || (cost == best_cost && mn > best_mn)) {
            best_cost = cost;
            best_mn   = mn;
            best_Br   = Br;
            best_Bc   = Bc;
        }

        if (Br == br_unit) {
            break;
        }
    }

    if (best_Br == 0) {
        return -1;
    }

    *Br_out = best_Br;
    *Bc_out = best_Bc;
    return 0;
}

// ============================================================================
// Tile interleave / extract helpers
// ============================================================================

// transpose scatter offsets moved to hmx-utils.h as hmx_transpose_scatter_offsets

// Row pair k of a 32x32 fp16 tile is one vector with the two rows interleaved per column, so the diagonal
// D[2k][2k], D[2k+1][2k+1] is lanes 4k and 4k+3. Lane m of this table is m / 4 for those lanes, else -1.
static const int16_t d_diag_pair_lanes[64] __attribute__((aligned(128))) = {
    0,  -1, -1, 0,  1,  -1, -1, 1,  2,  -1, -1, 2,  3,  -1, -1, 3,  4,  -1, -1, 4,  5,  -1,
    -1, 5,  6,  -1, -1, 6,  7,  -1, -1, 7,  8,  -1, -1, 8,  9,  -1, -1, 9,  10, -1, -1, 10,
    11, -1, -1, 11, 12, -1, -1, 12, 13, -1, -1, 13, 14, -1, -1, 14, 15, -1, -1, 15,
};

// Diagonal D tiles for the rows [r_lo, r_hi) of the 64-row group g (r_lo even), with e lane j = D[64g + j]:
// whole vectors, so the row pairs need no zeroing first.
static inline void fa_d_diag_store(__fp16 * d_tiles, HVX_Vector e, size_t g, size_t r_lo, size_t r_hi) {
    const HVX_Vector pair_lanes = *(const HVX_Vector *) d_diag_pair_lanes;
    const HVX_Vector one        = Q6_Vh_vsplat_R(1);
    for (size_t r = r_lo; r < r_hi;) {
        const size_t     t    = r / HMX_FP16_TILE_N_ROWS;  // tile, 2g or 2g+1
        const size_t     r_te = hex_smin((t + 1) * HMX_FP16_TILE_N_ROWS, r_hi);
        const HVX_Vector et   = Q6_V_vror_VR(e, (t - 2 * g) * 64);
        const HVX_Vector x    = Q6_V_lo_W(Q6_W_vshuff_VVR(et, et, -2));  // lane m: et[m / 2]
        HVX_Vector *     out  = (HVX_Vector *) (d_tiles + t * HMX_FP16_TILE_N_ELMS);
        HVX_Vector       kv   = Q6_Vh_vsplat_R((r % HMX_FP16_TILE_N_ROWS) / 2);
        for (size_t k = (r % HMX_FP16_TILE_N_ROWS) / 2; 2 * k < r_te - t * HMX_FP16_TILE_N_ROWS; ++k) {
            out[k] = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(pair_lanes, kv), x, Q6_V_vzero());
            kv     = Q6_Vh_vadd_VhVh(kv, one);
        }
        r = r_te;
    }
}

// Scatter offsets for diagonal tile: entry[2i] = i*136, entry[2i+1] = i*136+6
// 136 = 4 * 32 + 8 = byte offset to diagonal in a 32x32 fp16 interleaved tile
static const int16_t d_tile_scatter_offsets[64] __attribute__((aligned(128))) = {
    0 * 136,  0 * 136 + 6,
    1 * 136,  1 * 136 + 6,
    2 * 136,  2 * 136 + 6,
    3 * 136,  3 * 136 + 6,
    4 * 136,  4 * 136 + 6,
    5 * 136,  5 * 136 + 6,
    6 * 136,  6 * 136 + 6,
    7 * 136,  7 * 136 + 6,
    8 * 136,  8 * 136 + 6,
    9 * 136,  9 * 136 + 6,
    10 * 136, 10 * 136 + 6,
    11 * 136, 11 * 136 + 6,
    12 * 136, 12 * 136 + 6,
    13 * 136, 13 * 136 + 6,
    14 * 136, 14 * 136 + 6,
    15 * 136, 15 * 136 + 6,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
};

// hmx_interleave_rows_to_tiles and hmx_interleave_cols_to_tiles are in hmx-utils.h

// ============================================================================
// HMX Flash Attention context (GQA-merged)
// ============================================================================

struct hmx_fa_context {
    const struct htp_ops_context * octx;
    bool         use_pipeline;  // true when n_kv_blocks >= FA_MIN_KV_BLOCKS && n_threads >= 2
    bool         exp2_hf;       // softmax with the FP16 exp2 polynomial (log2(e) is in scale)
    uint32_t     n_threads;

    // Op parameters
    float        scale;
    float        max_bias;
    float        logit_softcap;
    uint32_t     n_head_log2;
    float        m0, m1;

    // Dimensions
    uint32_t     DK, DV;      // head dims in VTCM (zero-padded to a multiple of 32)
    uint32_t     DV_src;      // V head dim in DDR (the dst row width)
    uint32_t     n_kv;        // kv_len
    uint32_t     n_kv_heads;  // number of KV heads
    uint32_t     n_heads;     // number of Q heads
    uint32_t     G;           // GQA factor = n_heads / n_kv_heads
    uint32_t     n_kv_blocks;
    uint32_t     neq1;        // Q token count

    // Types
    bool         is_q_fp32;
    bool         is_dst_fp32;

    // Dynamic block sizes
    uint32_t     Br;    // Q tokens per block (before GQA expansion)
    uint32_t     Bc;
    uint32_t     g_br;  // hex_align_up(G * Br, 32) - actual tile row dim

    // VTCM buffers (allocated by vtcm_seq_alloc)
    __fp16 *     vtcm_q_tiles;         // Q tile format [g_br, D]
    __fp16 *     vtcm_o_tiles[2];      // O ping-pong [g_br, D]
    __fp16 *     vtcm_k_fp16[2];       // K DMA double-buffer [Bc, D]
    __fp16 *     vtcm_v_fp16[2];       // V DMA double-buffer [Bc, D]
    __fp16 *     vtcm_k_tiles;         // K tiles (transposed)
    __fp16 *     vtcm_v_tiles;         // V tiles (column-major)
    __fp16 *     vtcm_s_tiles;         // S = QK^T [g_br, Bc]
    __fp16 *     vtcm_p_tiles;         // P = softmax(S) [g_br, Bc]
    __fp16 *     vtcm_d_tiles;         // Diagonal rescale: its diagonal tiles, one per row tile
    HVX_Vector * vtcm_m_vec;           // Row max [g_br]
    HVX_Vector * vtcm_l_vec;           // Row sum [g_br]
    HVX_Vector * vtcm_s_rowmax;        // Softmax intermediate [g_br]
    HVX_Vector * vtcm_p_rowsum;        // Softmax intermediate [g_br]
    HVX_Vector * vtcm_row_bufs;        // Per-thread softmax row scratch [n_threads][2][Bc/64]
    uint8_t *    vtcm_hmx_scales_id;   // HMX output scales (identity)
    uint8_t *    vtcm_hmx_scales_qk;   // HMX output scales (qk_scale)
    __fp16 *     vtcm_mask_buf;        // VTCM mask buffer [Br × m_line], DMA'd per KV block
    __fp16 *     vtcm_slopes;          // ALiBi slopes [g_br]
    __fp16 *     vtcm_q_dma;           // Q DMA fetch buffer [n_rows_g, DK] in the Q type, DMA'd per Q block
    size_t       row_buf_stride;       // HVX vectors per row buffer (Bc/64)
    size_t       mask_buf_row_stride;  // elements (__fp16) per row in mask buffer
    bool         mask_broadcast;       // true when mask->ne[2] == 1 (head-independent, single 2D DMA)
};

// ============================================================================
// Multi-thread K interleave phase
// ============================================================================

typedef struct {
    struct hmx_fa_context * factx;
    int                     kv_rows;
    size_t                  src_stride;
    size_t                  buf_idx;
} fa_k_int_args_t;

static void fa_k_interleave_thread(unsigned int n, unsigned int i, void * data) {
    fa_k_int_args_t *       args  = (fa_k_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const int total_rows = args->kv_rows;
    const int rows_per_t = hex_align_up(hmx_ceil_div(total_rows, n), 2);  // ensure even (row pairs)
    const int start      = i * rows_per_t;
    const int end        = hex_smin(start + rows_per_t, total_rows);

    if (start >= total_rows) {
        return;
    }

    hmx_interleave_rows_to_tiles(factx->vtcm_k_tiles, factx->vtcm_k_fp16[args->buf_idx], total_rows, (int) factx->DK,
                             (int) args->src_stride, start, end);
}

static void fa_phase_k_interleave(struct hmx_fa_context * factx, int kv_rows, size_t src_stride, size_t buf_idx) {
    worker_pool_context_t wp = factx->octx->ctx->worker_pool;
    fa_k_int_args_t args = { factx, kv_rows, src_stride, buf_idx };
    if (factx->n_threads > 1 && kv_rows >= (int) (factx->n_threads * 2)) {
        worker_pool_run_func(wp, fa_k_interleave_thread, &args, factx->n_threads);
    } else {
        fa_k_interleave_thread(1, 0, &args);
    }
}

// ============================================================================
// Multi-thread V interleave phase
// ============================================================================

typedef struct {
    struct hmx_fa_context * factx;
    int                     kv_rows;
    size_t                  src_stride;
    size_t                  buf_idx;
    size_t                  n_col_tiles;
} fa_v_int_args_t;

static void fa_v_interleave_thread(unsigned int n, unsigned int i, void * data) {
    fa_v_int_args_t *       args  = (fa_v_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const int total_rows = args->kv_rows;
    const int rows_per_t = hex_align_up(hmx_ceil_div(total_rows, n), 2);
    const int start      = i * rows_per_t;
    const int end        = hex_smin(start + rows_per_t, total_rows);

    if (start >= total_rows) {
        return;
    }

    hmx_interleave_cols_to_tiles(factx->vtcm_v_tiles, factx->vtcm_v_fp16[args->buf_idx], total_rows, (int) factx->DV,
                             (int) args->src_stride, (int) args->n_col_tiles, start, end);
}

static void fa_phase_v_interleave(struct hmx_fa_context * factx,
                                  int                     kv_rows,
                                  size_t                  src_stride,
                                  size_t                  buf_idx,
                                  size_t                  n_col_tiles) {
    worker_pool_context_t wp = factx->octx->ctx->worker_pool;
    fa_v_int_args_t args = { factx, kv_rows, src_stride, buf_idx, n_col_tiles };
    if (factx->n_threads > 1 && kv_rows >= (int) (factx->n_threads * 2)) {
        worker_pool_run_func(wp, fa_v_interleave_thread, &args, factx->n_threads);
    } else {
        fa_v_interleave_thread(1, 0, &args);
    }
}

// ============================================================================
// Multi-thread Q load phase: read the Q block from vtcm_q_dma (DMA'd from DDR by
// the caller), convert F32→F16 (or deal F16 pairs), and write interleaved into
// vtcm_q_tiles.
// Each thread owns a disjoint range of row pairs; writes target distinct tile
// slots (r0 selects tile row, r1 selects intra-tile slot), so there is no
// write conflict.  Padding fill (when n_rows_g < g_br) is done single-threaded
// by the caller before dispatching.
// ============================================================================

typedef struct {
    struct hmx_fa_context *   factx;
    const struct htp_tensor * q;
    uint32_t                  q_start;
    uint32_t                  kv_head;
    uint32_t                  ib3;
    size_t                    n_rows_g;
    uint32_t                  n_rows_q;
    bool                      q_transposed;
} fa_q_load_args_t;

static void fa_q_load_thread(unsigned int n, unsigned int i, void * data) {
    fa_q_load_args_t *      args  = (fa_q_load_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g = args->n_rows_g;
    const size_t G        = factx->G;
    const size_t DK       = factx->DK;

    // Partition row pairs across threads.  Keep each thread's start even so r/r+1
    // are always in the same thread's range.
    const size_t rows_per_t = hex_align_up(hmx_ceil_div(n_rows_g, n), 2);
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, n_rows_g);

    if (start >= n_rows_g) {
        return;
    }

    const struct htp_tensor * q       = args->q;
    const uint32_t            q_start = args->q_start;
    const uint32_t            kv_head = args->kv_head;
    const uint32_t            ib3     = args->ib3;

    const uint8_t * q_dma  = (const uint8_t *) factx->vtcm_q_dma;
    const size_t    q_elem = factx->is_q_fp32 ? sizeof(float) : sizeof(__fp16);

    for (size_t r = start; r < end; r += 2) {
        const bool next_row_valid = (r + 1) < n_rows_g;

        const size_t q_idx0 = (r + 0) / G;
        const size_t h_idx0 = (r + 0) % G;
        const size_t q_idx1 = (r + 1) / G;
        const size_t h_idx1 = (r + 1) % G;

        // Rows of DK elements in vtcm_q_dma, in the order the Q DMA wrote them
        const size_t offset0 = args->q_transposed ? (h_idx0 * args->n_rows_q + q_idx0) : (q_idx0 * G + h_idx0);
        const size_t offset1 = args->q_transposed ? (h_idx1 * args->n_rows_q + q_idx1) : (q_idx1 * G + h_idx1);

        const uint8_t * q_ptr0 = q_dma + offset0 * DK * q_elem;
        const uint8_t * q_ptr1 = next_row_valid ? (q_dma + offset1 * DK * q_elem) : NULL;

        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = factx->vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

        if (factx->is_q_fp32) {
            const HVX_Vector * pv_in0 = (const HVX_Vector *) q_ptr0;
            const HVX_Vector * pv_in1 = q_ptr1 ? (const HVX_Vector *) q_ptr1 : NULL;

            for (uint32_t d = 0; d < DK / 32; ++d) {
                HVX_Vector v0   = pv_in0[d];
                HVX_Vector v1   = pv_in1 ? pv_in1[d] : Q6_V_vzero();
                HVX_Vector v_hf = hvx_vec_f32_to_f16_shuff(v0, v1);

                HVX_Vector * out_tile = (HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS);
                out_tile[r1 / 2]      = v_hf;
            }
        } else {
            const HVX_Vector * pv_in0 = (const HVX_Vector *) q_ptr0;
            const HVX_Vector * pv_in1 = q_ptr1 ? (const HVX_Vector *) q_ptr1 : NULL;

            for (uint32_t d = 0; d < DK / 64; ++d) {
                HVX_Vector     v0 = pv_in0[d];
                HVX_Vector     v1 = pv_in1 ? pv_in1[d] : Q6_V_vzero();
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);

                __fp16 *     out_dual_tile = out_base + d * HMX_FP16_TILE_N_ELMS * 2;
                HVX_Vector * pv_out0       = ((HVX_Vector *) out_dual_tile) + r1 / 2;
                HVX_Vector * pv_out1       = pv_out0 + 16;

                *pv_out0 = Q6_V_lo_W(vp);
                *pv_out1 = Q6_V_hi_W(vp);
            }
        }
    }
}

static void fa_phase_q_load(struct hmx_fa_context *   factx,
                            const struct htp_tensor * q,
                            uint32_t                  q_start,
                            uint32_t                  kv_head,
                            uint32_t                  ib3,
                            size_t                    n_rows_g) {
    worker_pool_context_t wp = factx->octx->ctx->worker_pool;
    fa_q_load_args_t args = { factx, q, q_start, kv_head, ib3, n_rows_g,
                              (uint32_t) hex_smin(factx->Br, factx->neq1 - q_start), q->nb[1] < q->nb[2] };
    // Require >= 2 row pairs per thread so partitioning is worthwhile.
    if (factx->n_threads > 1 && n_rows_g >= (size_t) (factx->n_threads * 2)) {
        worker_pool_run_func(wp, fa_q_load_thread, &args, factx->n_threads);
    } else {
        fa_q_load_thread(1, 0, &args);
    }
}

// ============================================================================
// Multi-thread O store phase: read O tiles from VTCM, convert F16->F32 (or
// deal F16 pairs), and write to strided DDR dst tensor.  Each thread owns a
// disjoint row range; writes target distinct dst rows (different q_idx/h_idx
// pairs produced by r/G and r%G), so there is no write conflict.
// ============================================================================

typedef struct {
    struct hmx_fa_context *   factx;
    const struct htp_tensor * dst;
    const __fp16 *            o_tile_src;
    uint32_t                  q_start;
    uint32_t                  kv_head;
    uint32_t                  ib3;
    size_t                    n_rows_g;
    uint8_t *                 stage;  // VTCM rows (DV_src floats, padded to 128 bytes) for a DMA to dst, or NULL
} fa_o_store_args_t;

static void fa_o_store_thread(unsigned int n, unsigned int i, void * data) {
    fa_o_store_args_t *     args  = (fa_o_store_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g = args->n_rows_g;
    const size_t G        = factx->G;
    const size_t DV       = factx->DV;

    if (args->stage) {
        // row pairs from one tile vector, as aligned vectors into staging rows padded to 128 bytes
        const size_t stride     = hex_round_up(factx->DV_src * sizeof(float), 128);
        const size_t pairs_per_t = hex_align_up(hmx_ceil_div(n_rows_g, n), 2);
        const size_t p_start    = (size_t) i * pairs_per_t;
        const size_t p_end      = hex_smin(p_start + pairs_per_t, n_rows_g);
        for (size_t r = p_start; r < p_end; r += 2) {
            const size_t   r1            = r % HMX_FP16_TILE_N_ROWS;
            const __fp16 * tile_row_base = args->o_tile_src + (r / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ROWS * DV;
            HVX_Vector *   out0          = (HVX_Vector *) (args->stage + r * stride);
            HVX_Vector *   out1          = (HVX_Vector *) (args->stage + (r + 1) * stride);
            for (uint32_t d = 0; d * 32 < factx->DV_src; ++d) {
                const HVX_Vector * in_tile = (const HVX_Vector *) (tile_row_base + d * HMX_FP16_TILE_N_ELMS);
                HVX_VectorPair     vp      = hvx_vec_f16_to_f32_shuff(in_tile[r1 / 2]);
                out0[d]                    = Q6_V_lo_W(vp);
                out1[d]                    = Q6_V_hi_W(vp);
            }
        }
        return;
    }

    const size_t rows_per_t = hmx_ceil_div(n_rows_g, n);
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, n_rows_g);

    if (start >= n_rows_g) {
        return;
    }

    const struct htp_tensor * dst        = args->dst;
    const __fp16 *            o_tile_src = args->o_tile_src;
    const uint32_t            q_start    = args->q_start;
    const uint32_t            kv_head    = args->kv_head;
    const uint32_t            ib3        = args->ib3;

    for (size_t r = start; r < end; ++r) {
        const size_t q_idx = r / G;
        const size_t h_idx = r % G;

        // FIX(dst-indexing): ggml_flash_attn_ext() creates dst as permute(0,2,1,3) ->
        // [DV, n_heads, n_tokens, n_seq], so head stride is nb[1] and token stride is nb[2].
        uint8_t * dst_row = (uint8_t *) dst->data + (kv_head * G + h_idx) * dst->nb[1] +
                            (q_start + q_idx) * dst->nb[2] + ib3 * dst->nb[3];

        size_t         r0            = r / HMX_FP16_TILE_N_ROWS;
        size_t         r1            = r % HMX_FP16_TILE_N_ROWS;
        const __fp16 * tile_row_base = o_tile_src + r0 * HMX_FP16_TILE_N_ROWS * DV;

        if (factx->is_dst_fp32) {
            float * out = (float *) dst_row;
            for (uint32_t d = 0; d * 32 < factx->DV_src; ++d) {
                const HVX_Vector * in_tile = (const HVX_Vector *) (tile_row_base + d * HMX_FP16_TILE_N_ELMS);
                HVX_VectorPair     vp      = hvx_vec_f16_to_f32_shuff(in_tile[r1 / 2]);
                const HVX_Vector   vo      = r1 % 2 == 0 ? Q6_V_lo_W(vp) : Q6_V_hi_W(vp);
                if (factx->DV_src - d * 32 >= 32) {
                    *(HVX_UVector *) (out + d * 32) = vo;
                } else {
                    hvx_vec_store_u(out + d * 32, (factx->DV_src - d * 32) * sizeof(float), vo);
                }
            }
        } else {
            __fp16 * out = (__fp16 *) dst_row;
            for (uint32_t d = 0; d < DV / 64; ++d) {
                const __fp16 *     in_dual_tile = tile_row_base + d * HMX_FP16_TILE_N_ELMS * 2;
                const HVX_Vector * pv_in0       = ((const HVX_Vector *) in_dual_tile) + r1 / 2;
                const HVX_Vector * pv_in1       = pv_in0 + 16;
                HVX_VectorPair     vp           = Q6_W_vdeal_VVR(*pv_in1, *pv_in0, -2);
                if (r1 % 2 == 0) {
                    *(HVX_UVector *) (out + d * 64) = Q6_V_lo_W(vp);
                } else {
                    *(HVX_UVector *) (out + d * 64) = Q6_V_hi_W(vp);
                }
            }
        }
    }
}

static void fa_phase_o_store(struct hmx_fa_context *   factx,
                             const struct htp_tensor * dst,
                             const __fp16 *            o_tile_src,
                             uint32_t                  q_start,
                             uint32_t                  kv_head,
                             uint32_t                  ib3,
                             size_t                    n_rows_g,
                             uint8_t *                 stage) {
    worker_pool_context_t wp = factx->octx->ctx->worker_pool;
    fa_o_store_args_t args = { factx, dst, o_tile_src, q_start, kv_head, ib3, n_rows_g, stage };
    if (factx->n_threads > 1 && n_rows_g >= (size_t) (factx->n_threads * 2)) {
        worker_pool_run_func(wp, fa_o_store_thread, &args, factx->n_threads);
    } else {
        fa_o_store_thread(1, 0, &args);
    }
}

// K and V interleave of one block in one dispatch (the pipeline)
typedef struct {
    fa_k_int_args_t k;
    fa_v_int_args_t v;
} fa_kv_int_args_t;

static void fa_kv_interleave_thread(unsigned int n, unsigned int i, void * data) {
    fa_kv_int_args_t * args = (fa_kv_int_args_t *) data;
    fa_k_interleave_thread(n, i, &args->k);
    fa_v_interleave_thread(n, i, &args->v);
}

static void fa_phase_kv_interleave(struct hmx_fa_context * factx,
                                   int                     kv_rows,
                                   size_t                  k_src_stride,
                                   size_t                  v_src_stride,
                                   size_t                  buf_idx,
                                   size_t                  n_col_tiles) {
    worker_pool_context_t wp = factx->octx->ctx->worker_pool;
    fa_kv_int_args_t args = { { factx, kv_rows, k_src_stride, buf_idx }, { factx, kv_rows, v_src_stride, buf_idx, n_col_tiles } };
    if (factx->n_threads > 1 && kv_rows >= (int) (factx->n_threads * 2)) {
        worker_pool_run_func(wp, fa_kv_interleave_thread, &args, factx->n_threads);
    } else {
        fa_kv_interleave_thread(1, 0, &args);
    }
}

// Q load and the K/V interleave of KV block 0 in one dispatch (the pipeline, at the start of a Q block)
typedef struct {
    fa_q_load_args_t q;
    fa_kv_int_args_t kv;
} fa_q_kv_args_t;

static void fa_q_kv_thread(unsigned int n, unsigned int i, void * data) {
    fa_q_kv_args_t * args = (fa_q_kv_args_t *) data;
    fa_q_load_thread(n, i, &args->q);
    fa_kv_interleave_thread(n, i, &args->kv);
}

static void fa_phase_q_kv_interleave(struct hmx_fa_context *   factx,
                                     const struct htp_tensor * q,
                                     uint32_t                  q_start,
                                     uint32_t                  kv_head,
                                     uint32_t                  ib3,
                                     size_t                    n_rows_g,
                                     int                       kv_rows,
                                     size_t                    k_src_stride,
                                     size_t                    v_src_stride,
                                     size_t                    n_col_tiles) {
    worker_pool_context_t wp   = factx->octx->ctx->worker_pool;
    fa_q_kv_args_t        args = {
        { factx, q, q_start, kv_head, ib3, n_rows_g, (uint32_t) hex_smin(factx->Br, factx->neq1 - q_start), q->nb[1] < q->nb[2] },
        { { factx, kv_rows, k_src_stride, 0 }, { factx, kv_rows, v_src_stride, 0, n_col_tiles } }
    };
    worker_pool_run_func(wp, fa_q_kv_thread, &args, factx->n_threads);
}

// K/V interleave of block 1 and the O store of the previous Q block in one dispatch (the pipeline)
typedef struct {
    fa_kv_int_args_t  kv;
    fa_o_store_args_t o;
} fa_kv_o_args_t;

static void fa_kv_o_thread(unsigned int n, unsigned int i, void * data) {
    fa_kv_o_args_t * args = (fa_kv_o_args_t *) data;
    fa_kv_interleave_thread(n, i, &args->kv);
    fa_o_store_thread(n, i, &args->o);
}

// ============================================================================
// Multi-thread softmax phase + serial m/l update + build_D
// ============================================================================

typedef struct {
    struct hmx_fa_context *   factx;
    size_t                    kv_rows;
    size_t                    n_rows_g;
    size_t                    n_col_tiles;
    size_t                    n_tiles_per_bc;
    size_t                    n_row_tiles;
    size_t                    n_row_tiles_g_br;
    uint32_t                  Bc;
    uint32_t                  G;
    uint32_t                  kv_head;
    uint32_t                  kv_start;
    uint32_t                  q_start;
    uint32_t                  ib3;
    bool                      has_alibi;  // true when max_bias != 0 (need slope * mask + add)

    // ALiBi per-head slopes (indexed by GQA-merged row: slope[r] for r in [0, n_rows_g))
    // slope[r] = 1.0 when max_bias == 0 (no ALiBi)
    // Pointer into hmx_fa_context.vtcm_slopes (sized to g_br)
    __fp16 *                  slopes;

    // Mask info (preloaded before softmax)
    const struct htp_tensor * mask;
    const __fp16 *            mask_vtcm;             // VTCM mask buffer base (NULL = DDR fallback)
    size_t                    mask_vtcm_row_stride;  // elements (__fp16) per row in VTCM mask buffer
} fa_softmax_args_t;

static void fa_softmax_thread(unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g       = args->n_rows_g;
    const size_t kv_rows        = args->kv_rows;
    const size_t Bc             = args->Bc;
    const size_t G              = args->G;
    const size_t n_tiles_per_bc = args->n_tiles_per_bc;
    const size_t n_row_vec_cnt  = hmx_ceil_div(n_rows_g, 64);

    // Partition r_vec_idx across threads
    const size_t vecs_per_t = hmx_ceil_div(n_row_vec_cnt, n);
    const size_t vec_start  = i * vecs_per_t;
    const size_t vec_end    = hex_smin(vec_start + vecs_per_t, n_row_vec_cnt);

    if (vec_start >= n_row_vec_cnt) {
        return;
    }

    // Per-thread row scratch: thread i uses bufs at offset i * 2 * stride
    const size_t row_buf_stride = factx->row_buf_stride;
    HVX_Vector * my_row_buf0    = factx->vtcm_row_bufs + i * 2 * row_buf_stride;
    HVX_Vector * my_row_buf1    = my_row_buf0 + row_buf_stride;

    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);

    // Per-row accumulators: each fp16 lane in a 64-lane vector holds one row's scalar.
    // CONTRACT: lane bits must be IEEE fp16 (hf), never qf16 — qf16 uses a different
    // bit layout, so a later hf-domain read would silently produce wrong values.
    // Convert first via Q6_Vhf_equals_Vqf16(). For reference: vtcm_m_vec/vtcm_s_rowmax
    // are hf; vtcm_l_vec is qf16 — don't mix them up.

    for (size_t r_vec_idx = vec_start; r_vec_idx < vec_end; ++r_vec_idx) {
        HVX_Vector rowmax_acc_v = v_neg_inf;
        HVX_Vector rowsum_acc_v = Q6_V_vzero();
        HVX_Vector m_prev_v     = factx->vtcm_m_vec[r_vec_idx];

        for (int r_vec_off = 0; r_vec_off < 64; r_vec_off += 2) {
            int r = r_vec_idx * 64 + r_vec_off;
            if (r >= (int) hex_align_up(n_rows_g, 2)) {
                break;
            }

            int r0 = r / HMX_FP16_TILE_N_ROWS;
            int r1 = r % HMX_FP16_TILE_N_ROWS;

            const __fp16 * s_ld_base = factx->vtcm_s_tiles + r0 * HMX_FP16_TILE_N_ROWS * Bc;
            __fp16 *       p_st_base = factx->vtcm_p_tiles + r0 * HMX_FP16_TILE_N_ROWS * Bc;

            // Decode 2 rows from S tiles into per-thread row buffers
            HVX_Vector * pv_row_buf0 = my_row_buf0;
            HVX_Vector * pv_row_buf1 = my_row_buf1;
            for (size_t c = 0; c < kv_rows; c += 64) {
                const __fp16 *     in_dual_tile = s_ld_base + (c / 64) * HMX_FP16_TILE_N_ELMS * 2;
                const HVX_Vector * pv_s_in0     = ((const HVX_Vector *) in_dual_tile) + r1 / 2;
                const HVX_Vector * pv_s_in1     = pv_s_in0 + 16;

                HVX_VectorPair vp_s_dual_row = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, -2);
                *pv_row_buf0++               = Q6_V_lo_W(vp_s_dual_row);
                *pv_row_buf1++               = Q6_V_hi_W(vp_s_dual_row);
            }

            // Apply softcap if enabled (in F32 precision)
            if (factx->logit_softcap != 0.0f) {
                // When EXP2_HF is on, fold log2(e) into v_cap so the output lands in
                // log2(e)-scaled space for the downstream exp2.  log2(e) is kept OUT
                // of qk_scale in this configuration (see scale setup) so tanh sees
                // the physical QK/(√d·c) argument.
                float cap = factx->logit_softcap;
                if (factx->exp2_hf) {
                    cap *= 1.44269504f;  // log2(e)
                }
                const HVX_Vector v_cap = hvx_vec_splat_f32(cap);
                for (size_t c = 0; c < kv_rows; c += 64) {
                    size_t ci = c / 64;

                    HVX_VectorPair r0_f32 = hvx_vec_f16_to_f32(my_row_buf0[ci]);
                    HVX_Vector     t0_lo  = hvx_vec_tanh_f32(Q6_V_lo_W(r0_f32));
                    HVX_Vector     t0_hi  = hvx_vec_tanh_f32(Q6_V_hi_W(r0_f32));
                    t0_lo                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t0_lo, v_cap));
                    t0_hi                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t0_hi, v_cap));
                    my_row_buf0[ci]       = hvx_vec_f32_to_f16(t0_lo, t0_hi);

                    HVX_VectorPair r1_f32 = hvx_vec_f16_to_f32(my_row_buf1[ci]);
                    HVX_Vector     t1_lo  = hvx_vec_tanh_f32(Q6_V_lo_W(r1_f32));
                    HVX_Vector     t1_hi  = hvx_vec_tanh_f32(Q6_V_hi_W(r1_f32));
                    t1_lo                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t1_lo, v_cap));
                    t1_hi                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t1_hi, v_cap));
                    my_row_buf1[ci]       = hvx_vec_f32_to_f16(t1_lo, t1_hi);
                }
            }

            // Apply mask & compute rowmax(S)
            //
            // Optimizations over baseline:
            //   A. No-ALiBi fast path: when max_bias==0 (slope≡1.0), skip the
            //      slope multiplication — still add mask (additive bias) but
            //      avoid the mul_f16_f16.  Saves 2 ops/dual-row vs ALiBi path.
            //   B. GQA mask row dedup: G consecutive Q rows share one mask row
            //      (qi = r / G).  Reuse mask vector when qi is unchanged between
            //      row0 and row1 (saves ~75% of VTCM loads for G=4).

            // ALiBi slopes — only needed when has_alibi (scheme A)
            HVX_Vector v_slope0, v_slope1;
            if (args->has_alibi) {
                HVX_Vector v_s = hvx_vmemu(args->slopes + r);
                v_slope0 = hvx_vec_repl_f16(v_s);
                v_slope1 = (r + 1 < (int) n_rows_g) ? hvx_vec_repl_f16(Q6_V_vror_VR(v_s, 2)) : Q6_V_vzero();
            }

            const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);  // fp16 -16.0 (hoisted outside for-c)

            HVX_Vector v_s_rowmax0 = v_neg_inf;
            HVX_Vector v_s_rowmax1 = v_neg_inf;
            for (size_t c = 0; c < kv_rows; c += 64) {
                size_t         ci          = c / 64;
                const size_t   ne          = hex_smin(kv_rows - c, 64);
                HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));

                if (args->mask) {
                    HVX_Vector v_mask0, v_mask1;

                    if (args->mask_vtcm) {
                        // Read mask from VTCM buffer (DMA'd per KV block).
                        // GQA dedup (scheme B): skip load when qi unchanged.
                        const size_t qi0 = (r + 0) / G;
                        v_mask0 = *(const HVX_UVector *) (args->mask_vtcm + qi0 * args->mask_vtcm_row_stride + c);
                        v_mask1 = v_neg_inf;
                        if (r + 1 < (int) n_rows_g) {
                            const size_t qi1 = (r + 1) / G;
                            if (qi1 == qi0) {
                                v_mask1 = v_mask0;  // scheme B: reuse — same mask row
                            } else {
                                v_mask1 = *(const HVX_UVector *) (args->mask_vtcm + qi1 * args->mask_vtcm_row_stride + c);
                            }
                        }
                    } else {
                        // Fallback: read mask directly from DDR (when mask->ne[2] > 1).
                        const struct htp_tensor * mask   = args->mask;
                        const size_t              q_idx0 = args->q_start + ((r + 0) / G);
                        const size_t              h_idx0 = args->kv_head * G + (r + 0) % G;
                        const uint32_t            im2_0  = h_idx0 % mask->ne[2];
                        const uint32_t            im3_0  = args->ib3 % mask->ne[3];

                        const __fp16 * m0_ptr = (const __fp16 *) ((const uint8_t *) mask->data + q_idx0 * mask->nb[1] +
                                                        im2_0 * mask->nb[2] + im3_0 * mask->nb[3]) + args->kv_start + c;
                        v_mask0 = *(const HVX_UVector *) m0_ptr;
                        v_mask1 = v_neg_inf;

                        if (r + 1 < (int) n_rows_g) {
                            const size_t q_idx1 = args->q_start + ((r + 1) / G);
                            if (q_idx1 == q_idx0) {
                                // scheme B: same mask row in DDR path
                                v_mask1 = v_mask0;
                            } else {
                                const size_t   h_idx1 = args->kv_head * G + (r + 1) % G;
                                const uint32_t im2_1  = h_idx1 % mask->ne[2];
                                const uint32_t im3_1  = args->ib3 % mask->ne[3];
                                const __fp16 * m1_ptr = (const __fp16 *) ((const uint8_t *) mask->data + q_idx1 * mask->nb[1] +
                                                                im2_1 * mask->nb[2] + im3_1 * mask->nb[3]) + args->kv_start + c;
                                v_mask1 = *(const HVX_UVector *) m1_ptr;
                            }
                        }
                    }

                    // Threshold: mask values below -16.0 are treated as -inf (causal mask).
                    HVX_VectorPred q_keep0 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask0, v_threshold), q_tail_keep);
                    HVX_VectorPred q_keep1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask1, v_threshold), q_tail_keep);

                    if (args->has_alibi) {
                        // ALiBi path: S += slope * mask (full mul + add)
                        HVX_Vector v_sm0 = hvx_vec_mul_f16_f16(v_mask0, v_slope0);
                        HVX_Vector v_sm1 = hvx_vec_mul_f16_f16(v_mask1, v_slope1);
                        my_row_buf0[ci]  = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(my_row_buf0[ci], v_sm0), v_neg_inf);
                        my_row_buf1[ci]  = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(my_row_buf1[ci], v_sm1), v_neg_inf);
                    } else {
                        // No-ALiBi fast path (scheme A): slope≡1.0, skip the mul
                        // but still add mask (additive positional bias).  vmux
                        // clamps mask < -16 to -inf as a numerical safeguard.
                        my_row_buf0[ci] = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(my_row_buf0[ci], v_mask0), v_neg_inf);
                        my_row_buf1[ci] = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(my_row_buf1[ci], v_mask1), v_neg_inf);
                    }
                } else {
                    if (ne < 64) {
                        my_row_buf0[ci] = Q6_V_vmux_QVV(q_tail_keep, my_row_buf0[ci], v_neg_inf);
                        my_row_buf1[ci] = Q6_V_vmux_QVV(q_tail_keep, my_row_buf1[ci], v_neg_inf);
                    }
                }

                v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci]);
                v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci]);
            }

            v_s_rowmax0 = hvx_vec_reduce_max_f16(v_s_rowmax0);
            v_s_rowmax1 = hvx_vec_reduce_max_f16(v_s_rowmax1);

            // Splat m_prev[r], m_prev[r+1] from the per-row accumulator.
            // vror brings the target lane to lane 0, then vdelta replicates it
            // across all lanes — stays in the vector domain (no store/reload).
            HVX_Vector v_m_prev0 = hvx_vec_repl_f16(Q6_V_vror_VR(m_prev_v, r_vec_off * 2));
            HVX_Vector v_m_prev1 = hvx_vec_repl_f16(Q6_V_vror_VR(m_prev_v, (r_vec_off + 1) * 2));

            // HVX max — both operands are splats, so result is splat of m_new.
            HVX_Vector v_dup_m0 = Q6_Vhf_vmax_VhfVhf(v_m_prev0, v_s_rowmax0);
            HVX_Vector v_dup_m1 = Q6_Vhf_vmax_VhfVhf(v_m_prev1, v_s_rowmax1);

            // Insert row r, r+1 rowmax into rowmax_acc_v via 2-byte-wide vmux.
            // Byte ranges: lane0 = [r_vec_off*2 .. r_vec_off*2+1], lane1 shifted by 2.
            // vsetq2 handles the n=128 corner case when r_vec_off reaches 62.
            {
                HVX_VectorPred p_start = Q6_Q_vsetq_R(r_vec_off * 2);
                HVX_VectorPred p_mid   = Q6_Q_vsetq_R((r_vec_off + 1) * 2);
                HVX_VectorPred p_end   = Q6_Q_vsetq2_R((r_vec_off + 2) * 2);
                HVX_VectorPred p_lane0 = Q6_Q_and_QQn(p_mid, p_start);
                HVX_VectorPred p_lane1 = Q6_Q_and_QQn(p_end, p_mid);
                rowmax_acc_v           = Q6_V_vmux_QVV(p_lane0, v_dup_m0, rowmax_acc_v);
                rowmax_acc_v           = Q6_V_vmux_QVV(p_lane1, v_dup_m1, rowmax_acc_v);
            }

            // Compute P = exp(S - m_new), using HVX exp
            const HVX_Vector v_zero      = Q6_V_vzero();
            HVX_Vector       v_p_rowsum0 = v_zero;
            HVX_Vector       v_p_rowsum1 = v_zero;

            for (size_t c = 0; c < kv_rows; c += 64) {
                size_t     ci           = c / 64;
                HVX_Vector v_s_minus_m0 = Q6_Vqf16_vsub_VhfVhf(my_row_buf0[ci], v_dup_m0);
                HVX_Vector v_s_minus_m1 = Q6_Vqf16_vsub_VhfVhf(my_row_buf1[ci], v_dup_m1);

                HVX_Vector v_p_row0_hf, v_p_row1_hf;
                if (factx->exp2_hf) {
                    // FP16 exp2 polynomial path (matches htp-ops-lib flash_attn.c): P = exp2(S - m_new)
                    v_p_row0_hf = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(v_s_minus_m0));
                    v_p_row1_hf = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(v_s_minus_m1));
                } else {
                    // F32 exp path: qf16 → f32 → exp → f32 → f16.  Higher precision,
                    HVX_VectorPair vp0   = hvx_vec_f16_to_f32_shuff(Q6_Vhf_equals_Vqf16(v_s_minus_m0));
                    HVX_Vector     p0_lo = hvx_vec_exp_f32(Q6_V_lo_W(vp0));
                    HVX_Vector     p0_hi = hvx_vec_exp_f32(Q6_V_hi_W(vp0));
                    v_p_row0_hf          = hvx_vec_f32_to_f16_shuff(p0_lo, p0_hi);

                    HVX_VectorPair vp1   = hvx_vec_f16_to_f32_shuff(Q6_Vhf_equals_Vqf16(v_s_minus_m1));
                    HVX_Vector     p1_lo = hvx_vec_exp_f32(Q6_V_lo_W(vp1));
                    HVX_Vector     p1_hi = hvx_vec_exp_f32(Q6_V_hi_W(vp1));
                    v_p_row1_hf          = hvx_vec_f32_to_f16_shuff(p1_lo, p1_hi);
                }
                // Write P to tile format.  Dual-tile pattern assumes Bc is a
                // multiple of 64 (enforced by bc_unit=64 in hmx_fa_find_chunk_size),
                // so both tile halves are always in the current r0 block.
                __fp16 *     out_dual_tile = p_st_base + (c / 64) * HMX_FP16_TILE_N_ELMS * 2;
                HVX_Vector * pv_p_out0     = ((HVX_Vector *) out_dual_tile) + r1 / 2;
                HVX_Vector * pv_p_out1     = pv_p_out0 + 16;

                HVX_VectorPair vp_p_dual = Q6_W_vshuff_VVR(v_p_row1_hf, v_p_row0_hf, -2);
                *pv_p_out0               = Q6_V_lo_W(vp_p_dual);
                *pv_p_out1               = Q6_V_hi_W(vp_p_dual);

                HVX_VectorPair vp_p0 = hvx_vec_f16_to_f32_shuff(v_p_row0_hf);
                HVX_VectorPair vp_p1 = hvx_vec_f16_to_f32_shuff(v_p_row1_hf);

                v_p_rowsum0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum0, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(vp_p0), Q6_V_hi_W(vp_p0)));
                v_p_rowsum1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum1, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(vp_p1), Q6_V_hi_W(vp_p1)));
            }

            HVX_Vector rowsum0_sf = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(v_p_rowsum0));
            HVX_Vector rowsum1_sf = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(v_p_rowsum1));
            {
                // Both inputs are f32 splats, so the f32->f16 output is an fp16 splat.
                HVX_Vector rv0_v = hvx_vec_f32_to_f16(rowsum0_sf, rowsum0_sf);
                HVX_Vector rv1_v = hvx_vec_f32_to_f16(rowsum1_sf, rowsum1_sf);

                HVX_VectorPred p_start = Q6_Q_vsetq_R(r_vec_off * 2);
                HVX_VectorPred p_mid   = Q6_Q_vsetq_R((r_vec_off + 1) * 2);
                HVX_VectorPred p_end   = Q6_Q_vsetq2_R((r_vec_off + 2) * 2);
                HVX_VectorPred p_lane0 = Q6_Q_and_QQn(p_mid, p_start);
                HVX_VectorPred p_lane1 = Q6_Q_and_QQn(p_end, p_mid);
                rowsum_acc_v           = Q6_V_vmux_QVV(p_lane0, rv0_v, rowsum_acc_v);
                rowsum_acc_v           = Q6_V_vmux_QVV(p_lane1, rv1_v, rowsum_acc_v);
            }
        }

        factx->vtcm_s_rowmax[r_vec_idx] = rowmax_acc_v;
        factx->vtcm_p_rowsum[r_vec_idx] = rowsum_acc_v;
    }
}

// masked S of fa_softmax_thread on the tile layout (row pairs interleaved per column, m the interleaved mask rows)
static inline HVX_Vector fa_rows4_mask(HVX_Vector s, HVX_Vector m, HVX_Vector v_threshold, HVX_Vector v_neg_inf) {
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(m, v_threshold), hvx_vec_add_f16_f16(s, m), v_neg_inf);
}

// P of fa_softmax_thread (F32 exp of the F16 S - m); elementwise, so the same on the tile layout
static inline HVX_Vector fa_rows4_exp(HVX_Vector s, HVX_Vector m) {
    const HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(s, m)));
    return hvx_vec_f32_to_f16_shuff(hvx_vec_exp_f32(Q6_V_lo_W(vp)), hvx_vec_exp_f32(Q6_V_hi_W(vp)));
}

// The masked F32 softmax of the LLM attention (mask in VTCM, whole 64-column vectors) on the HMX tile layout: 4 rows
// per step, the rows split in 4s over all threads. Every row has the arithmetic of fa_softmax_thread: the same masked
// S, max, exp and P, and the row sum over the same lane pairs (columns 2j and 2j + 1), in the same qf32 accumulation
// order and reduction. Rows past n_rows_g are masked as the second row of a pair there.
static void fa_softmax_thread_rows4(unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g   = args->n_rows_g;
    const size_t Bc         = args->Bc;
    const size_t G          = args->G;
    const size_t n_vec      = args->kv_rows / 64;
    const size_t rows_per_t = hex_align_up(hmx_ceil_div(n_rows_g, n), 4);
    const size_t row_start  = i * rows_per_t;
    const size_t row_end    = hex_smin(row_start + rows_per_t, n_rows_g);

    const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);  // fp16 -16.0: mask values below it are -inf
    const size_t     dual        = HMX_FP16_TILE_N_ELMS * 2 * sizeof(__fp16) / sizeof(HVX_Vector);

    for (size_t r = row_start; r < row_end; r += 4) {
        const size_t     r_vec_idx = r / 64;
        const int        r_vec_off = r % 64;
        const HVX_Vector m_prev_v  = factx->vtcm_m_vec[r_vec_idx];

        const int          r0     = r / HMX_FP16_TILE_N_ROWS;
        const int          r1     = r % HMX_FP16_TILE_N_ROWS;
        const HVX_Vector * s_base = (const HVX_Vector *) (factx->vtcm_s_tiles + r0 * HMX_FP16_TILE_N_ROWS * Bc) + r1 / 2;
        HVX_Vector *       p_base = (HVX_Vector *) (factx->vtcm_p_tiles + r0 * HMX_FP16_TILE_N_ROWS * Bc) + r1 / 2;
        const HVX_UVector * mk[4];
        for (int k = 0; k < 4; ++k) {
            mk[k] = (const HVX_UVector *) (args->mask_vtcm + (r + k) / G * args->mask_vtcm_row_stride);
        }
        const bool live1 = r + 1 < n_rows_g, live2 = r + 2 < n_rows_g, live3 = r + 3 < n_rows_g;

#define FA_ROWS4_MASKED(ci)                                                                                             \
    const HVX_Vector *   sp  = s_base + (ci) * dual;                                                                  \
    const HVX_VectorPair mab = Q6_W_vshuff_VVR(live1 ? mk[1][ci] : v_neg_inf, mk[0][ci], -2);                        \
    const HVX_VectorPair mcd = Q6_W_vshuff_VVR(live3 ? mk[3][ci] : v_neg_inf, live2 ? mk[2][ci] : v_neg_inf, -2);    \
    const HVX_Vector     sa  = fa_rows4_mask(sp[0], Q6_V_lo_W(mab), v_threshold, v_neg_inf);                          \
    const HVX_Vector     sb  = fa_rows4_mask(sp[16], Q6_V_hi_W(mab), v_threshold, v_neg_inf);                         \
    const HVX_Vector     sc  = fa_rows4_mask(sp[1], Q6_V_lo_W(mcd), v_threshold, v_neg_inf);                          \
    const HVX_Vector     sd  = fa_rows4_mask(sp[17], Q6_V_hi_W(mcd), v_threshold, v_neg_inf);

        // rows r, r + 1 in the even, odd lanes of mxa; rows r + 2, r + 3 in mxb
        HVX_Vector mxa = v_neg_inf, mxb = v_neg_inf;
        for (size_t ci = 0; ci < n_vec; ++ci) {
            FA_ROWS4_MASKED(ci)
            mxa = Q6_Vhf_vmax_VhfVhf(mxa, Q6_Vhf_vmax_VhfVhf(sa, sb));
            mxb = Q6_Vhf_vmax_VhfVhf(mxb, Q6_Vhf_vmax_VhfVhf(sc, sd));
        }
        for (int w = 4; w < 128; w <<= 1) {
            mxa = Q6_Vhf_vmax_VhfVhf(mxa, Q6_V_vror_VR(mxa, w));
            mxb = Q6_Vhf_vmax_VhfVhf(mxb, Q6_V_vror_VR(mxb, w));
        }
        const HVX_Vector m0  = Q6_Vhf_vmax_VhfVhf(hvx_vec_repl_f16(Q6_V_vror_VR(m_prev_v, (r_vec_off + 0) * 2)), hvx_vec_repl_f16(mxa));
        const HVX_Vector m1  = Q6_Vhf_vmax_VhfVhf(hvx_vec_repl_f16(Q6_V_vror_VR(m_prev_v, (r_vec_off + 1) * 2)), hvx_vec_repl_f16(Q6_V_vror_VR(mxa, 2)));
        const HVX_Vector m2  = Q6_Vhf_vmax_VhfVhf(hvx_vec_repl_f16(Q6_V_vror_VR(m_prev_v, (r_vec_off + 2) * 2)), hvx_vec_repl_f16(mxb));
        const HVX_Vector m3  = Q6_Vhf_vmax_VhfVhf(hvx_vec_repl_f16(Q6_V_vror_VR(m_prev_v, (r_vec_off + 3) * 2)), hvx_vec_repl_f16(Q6_V_vror_VR(mxb, 2)));
        const HVX_Vector m01 = Q6_V_lo_W(Q6_W_vshuff_VVR(m1, m0, -2));
        const HVX_Vector m23 = Q6_V_lo_W(Q6_W_vshuff_VVR(m3, m2, -2));

        HVX_Vector sum0 = Q6_V_vzero(), sum1 = Q6_V_vzero(), sum2 = Q6_V_vzero(), sum3 = Q6_V_vzero();
        for (size_t ci = 0; ci < n_vec; ++ci) {
            FA_ROWS4_MASKED(ci)
            HVX_Vector *     pp = p_base + ci * dual;
            // one exp at a time: with the four interleaved, the compiler output gave wrong P (inf for s - m = 0)
            const HVX_Vector sv4[4] = { sa, sb, sc, sd };
            HVX_Vector       pv4[4];
#pragma unroll(1)
            for (int q = 0; q < 4; ++q) {
                pv4[q] = fa_rows4_exp(sv4[q], q < 2 ? m01 : m23);
            }
            const HVX_Vector pa = pv4[0], pb = pv4[1], pc = pv4[2], pd = pv4[3];
            pp[0]  = pa;
            pp[16] = pb;
            pp[1]  = pc;
            pp[17] = pd;
            // lo: the first row of the pair, hi: the second; columns 0..31 (a, c) and 32..63 (b, d)
            const HVX_VectorPair fa = hvx_vec_f16_to_f32_shuff(pa);
            const HVX_VectorPair fb = hvx_vec_f16_to_f32_shuff(pb);
            const HVX_VectorPair fc = hvx_vec_f16_to_f32_shuff(pc);
            const HVX_VectorPair fd = hvx_vec_f16_to_f32_shuff(pd);
            // per row: lo = columns 2j, hi = columns 2j + 1 (the lanes of hvx_vec_f16_to_f32_shuff of the whole row)
            const HVX_VectorPair e0 = Q6_W_vdeal_VVR(Q6_V_lo_W(fb), Q6_V_lo_W(fa), -4);
            const HVX_VectorPair e1 = Q6_W_vdeal_VVR(Q6_V_hi_W(fb), Q6_V_hi_W(fa), -4);
            const HVX_VectorPair e2 = Q6_W_vdeal_VVR(Q6_V_lo_W(fd), Q6_V_lo_W(fc), -4);
            const HVX_VectorPair e3 = Q6_W_vdeal_VVR(Q6_V_hi_W(fd), Q6_V_hi_W(fc), -4);
            sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(e0), Q6_V_hi_W(e0)));
            sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(e1), Q6_V_hi_W(e1)));
            sum2 = Q6_Vqf32_vadd_Vqf32Vqf32(sum2, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(e2), Q6_V_hi_W(e2)));
            sum3 = Q6_Vqf32_vadd_Vqf32Vqf32(sum3, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(e3), Q6_V_hi_W(e3)));
        }
#undef FA_ROWS4_MASKED
        const HVX_Vector l0 = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum0));
        const HVX_Vector l1 = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum1));
        const HVX_Vector l2 = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum2));
        const HVX_Vector l3 = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum3));

        // lanes r_vec_off .. r_vec_off + 3 of the row max and row sum vectors
        const HVX_Vector     rowmax = Q6_V_lo_W(Q6_W_vshuff_VVR(m23, m01, -4));
        // the row sum of row r_vec_off + k from lane r_vec_off + k of hvx_vec_f32_to_f16(l_k, l_k), as in fa_softmax_thread
        // (the reduction leaves the sum in every lane, with a different association per lane)
        HVX_Vector rowsum = hvx_vec_f32_to_f16(l0, l0);
        rowsum = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R((r_vec_off + 2) * 2), Q6_Q_vsetq_R((r_vec_off + 1) * 2)),
                               hvx_vec_f32_to_f16(l1, l1), rowsum);
        rowsum = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R((r_vec_off + 3) * 2), Q6_Q_vsetq_R((r_vec_off + 2) * 2)),
                               hvx_vec_f32_to_f16(l2, l2), rowsum);
        rowsum = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R((r_vec_off + 4) * 2), Q6_Q_vsetq_R((r_vec_off + 3) * 2)),
                               hvx_vec_f32_to_f16(l3, l3), rowsum);
        const HVX_VectorPred q_lanes = Q6_Q_and_QQn(Q6_Q_vsetq2_R((r_vec_off + 4) * 2), Q6_Q_vsetq_R(r_vec_off * 2));
        Q6_vmem_QRIV(q_lanes, &factx->vtcm_s_rowmax[r_vec_idx], rowmax);
        Q6_vmem_QRIV(q_lanes, &factx->vtcm_p_rowsum[r_vec_idx], rowsum);
        // the lanes past the row pairs: -65504 and 0, as fa_softmax_thread writes them
        const size_t n_pair_lanes = hex_align_up(n_rows_g, 2) % 64;
        if (r + 4 >= n_rows_g && n_pair_lanes != 0) {
            const HVX_VectorPred q_tail = Q6_Q_not_Q(Q6_Q_vsetq_R(n_pair_lanes * 2));
            Q6_vmem_QRIV(q_tail, &factx->vtcm_s_rowmax[r_vec_idx], v_neg_inf);
            Q6_vmem_QRIV(q_tail, &factx->vtcm_p_rowsum[r_vec_idx], Q6_V_vzero());
        }
    }
}

// m/l update and D = diag(exp2(m_prev - m_new)) of the rows [row_start, row_end) of a softmax thread, per 64-row
// group (the other threads write the other lanes). noinline: keeps its constants out of the softmax loop's registers.
static __attribute__((noinline)) void fa_ml_update_rows_exp2(struct hmx_fa_context * factx, size_t row_start, size_t row_end) {
    for (size_t r = row_start; r < row_end;) {
        const size_t         g      = r / 64;
        const size_t         r_ge   = hex_smin((g + 1) * 64, row_end);
        const HVX_VectorPred q_rows = Q6_Q_and_QQn(Q6_Q_vsetq2_R((r_ge - g * 64) * 2), Q6_Q_vsetq_R((r - g * 64) * 2));
        const HVX_Vector     m_prev = factx->vtcm_m_vec[g];
        const HVX_Vector     m_new  = Q6_Vhf_vmax_VhfVhf(m_prev, factx->vtcm_s_rowmax[g]);
        const HVX_Vector     e      = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(m_prev, m_new)));
        const HVX_Vector     l_new  = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(factx->vtcm_l_vec[g], e), factx->vtcm_p_rowsum[g]);
        Q6_vmem_QRIV(q_rows, &factx->vtcm_m_vec[g], m_new);
        Q6_vmem_QRIV(q_rows, &factx->vtcm_l_vec[g], l_new);
        // an odd row_end (the last row) pairs with a padding row: its D entry is 0
        fa_d_diag_store(factx->vtcm_d_tiles, Q6_V_vmux_QVV(q_rows, e, Q6_V_vzero()), g, r, r_ge);
        r = r_ge;
    }
}

// Softmax for the FP16 exp2 path without mask, softcap or ALiBi (the vision encoder). Four rows per step
// give the exp2 chains independent work; S is read from its tiles twice (max pass, exp pass) instead of
// going through row buffers, and the row sums stay in qf16.
static void fa_softmax_thread_exp2(unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g = args->n_rows_g;
    const size_t kv_rows  = args->kv_rows;
    const size_t Bc       = args->Bc;

    // rows are split across the threads in units of 4; each 4-row step writes its 4 lanes of the 64-lane row
    // max and row sum vectors with a byte-predicated store, so a 64-row group can span two threads
    const size_t rows_per_t = hex_align_up(hmx_ceil_div(n_rows_g, n), 4);
    const size_t row_start  = i * rows_per_t;
    const size_t row_end    = hex_smin(row_start + rows_per_t, n_rows_g);

    const HVX_Vector     v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const size_t         n_full    = kv_rows / 64;                       // 64-column vectors without padding
    const size_t         n_tail    = kv_rows % 64;
    // the columns < n_tail of the tail chunk: lanes 2c, 2c+1 of s[0] (c < 32) and of s[16] (32 + c)
    const HVX_VectorPred q_tail0   = Q6_Q_vsetq2_R(hex_smin(n_tail, 32) * 2 * sizeof(__fp16));
    const HVX_VectorPred q_tail1   = Q6_Q_vsetq_R((n_tail > 32 ? n_tail - 32 : 0) * 2 * sizeof(__fp16));

    for (size_t r = row_start; r < row_end; r += 4) {
        const size_t     r_vec_idx    = r / 64;
        const int        r_vec_off    = r % 64;
        const HVX_Vector m_prev_v     = factx->vtcm_m_vec[r_vec_idx];

        // rows r .. r+3 are the vector pairs r1/2 and r1/2+1 of the dual tiles of row block r / 32
        const int          r0     = r / HMX_FP16_TILE_N_ROWS;
        const int          r1     = r % HMX_FP16_TILE_N_ROWS;
        const HVX_Vector * s_base = (const HVX_Vector *) (factx->vtcm_s_tiles + r0 * HMX_FP16_TILE_N_ROWS * Bc) + r1 / 2;
        HVX_Vector *       p_base = (HVX_Vector *) (factx->vtcm_p_tiles + r0 * HMX_FP16_TILE_N_ROWS * Bc) + r1 / 2;
        const size_t       dual   = HMX_FP16_TILE_N_ELMS * 2 * sizeof(__fp16) / sizeof(HVX_Vector);

        // S and P vectors hold a row pair, interleaved per column (the HMX tile layout): s[0] / s[16] are rows
        // r, r+1 of columns 0-31 / 32-63 of a 64-column chunk, s[1] / s[17] rows r+2, r+3. The max and the
        // exp work on that layout directly; m is interleaved to match, the reductions keep the lane parity.
        HVX_Vector mxa = v_neg_inf, mxb = v_neg_inf;
        for (size_t ci = 0; ci < n_full; ++ci) {
            const HVX_Vector * sp = s_base + ci * dual;
            mxa = Q6_Vhf_vmax_VhfVhf(mxa, Q6_Vhf_vmax_VhfVhf(sp[0], sp[16]));
            mxb = Q6_Vhf_vmax_VhfVhf(mxb, Q6_Vhf_vmax_VhfVhf(sp[1], sp[17]));
        }
        if (n_tail) {
            const HVX_Vector * sp = s_base + n_full * dual;
            mxa = Q6_Vhf_vmax_VhfVhf(mxa, Q6_Vhf_vmax_VhfVhf(Q6_V_vmux_QVV(q_tail0, sp[0], v_neg_inf), Q6_V_vmux_QVV(q_tail1, sp[16], v_neg_inf)));
            mxb = Q6_Vhf_vmax_VhfVhf(mxb, Q6_Vhf_vmax_VhfVhf(Q6_V_vmux_QVV(q_tail0, sp[1], v_neg_inf), Q6_V_vmux_QVV(q_tail1, sp[17], v_neg_inf)));
        }
        for (int w = 4; w < 128; w <<= 1) {
            mxa = Q6_Vhf_vmax_VhfVhf(mxa, Q6_V_vror_VR(mxa, w));
            mxb = Q6_Vhf_vmax_VhfVhf(mxb, Q6_V_vror_VR(mxb, w));
        }

        // m_new = max(m_prev, rowmax), as splats
        const HVX_Vector m0 = Q6_Vhf_vmax_VhfVhf(hvx_vec_repl_f16(Q6_V_vror_VR(m_prev_v, (r_vec_off + 0) * 2)), hvx_vec_repl_f16(mxa));
        const HVX_Vector m1 = Q6_Vhf_vmax_VhfVhf(hvx_vec_repl_f16(Q6_V_vror_VR(m_prev_v, (r_vec_off + 1) * 2)), hvx_vec_repl_f16(Q6_V_vror_VR(mxa, 2)));
        const HVX_Vector m2 = Q6_Vhf_vmax_VhfVhf(hvx_vec_repl_f16(Q6_V_vror_VR(m_prev_v, (r_vec_off + 2) * 2)), hvx_vec_repl_f16(mxb));
        const HVX_Vector m3 = Q6_Vhf_vmax_VhfVhf(hvx_vec_repl_f16(Q6_V_vror_VR(m_prev_v, (r_vec_off + 3) * 2)), hvx_vec_repl_f16(Q6_V_vror_VR(mxb, 2)));
        const HVX_Vector m01 = Q6_V_lo_W(Q6_W_vshuff_VVR(m1, m0, -2));
        const HVX_Vector m23 = Q6_V_lo_W(Q6_W_vshuff_VVR(m3, m2, -2));

        // P = exp2(S - m_new) into the P tiles, row sums in qf16
        HVX_Vector suma = Q6_V_vzero(), sumb = Q6_V_vzero(), sumc = Q6_V_vzero(), sumd = Q6_V_vzero();
        for (size_t ci = 0; ci < n_full + (n_tail ? 1 : 0); ++ci) {
            const HVX_Vector * sp = s_base + ci * dual;
            HVX_Vector         sa = sp[0], sb = sp[16], sc = sp[1], sd = sp[17];
            if (ci == n_full) {
                sa = Q6_V_vmux_QVV(q_tail0, sa, v_neg_inf);
                sb = Q6_V_vmux_QVV(q_tail1, sb, v_neg_inf);
                sc = Q6_V_vmux_QVV(q_tail0, sc, v_neg_inf);
                sd = Q6_V_vmux_QVV(q_tail1, sd, v_neg_inf);
            }
            const HVX_Vector pa = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sa, m01)));
            const HVX_Vector pb = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sb, m01)));
            const HVX_Vector pc = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sc, m23)));
            const HVX_Vector pd = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sd, m23)));

            HVX_Vector * p_out = p_base + ci * dual;
            p_out[0]           = pa;
            p_out[16]          = pb;
            p_out[1]           = pc;
            p_out[17]          = pd;

            suma = Q6_Vqf16_vadd_Vqf16Vhf(suma, pa);
            sumb = Q6_Vqf16_vadd_Vqf16Vhf(sumb, pb);
            sumc = Q6_Vqf16_vadd_Vqf16Vhf(sumc, pc);
            sumd = Q6_Vqf16_vadd_Vqf16Vhf(sumd, pd);
        }
        // even lanes are rows r, r+2, odd lanes rows r+1, r+3: the widening conversion splits them
        const HVX_VectorPair s01 = hvx_vec_f16_to_f32_shuff(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(suma, sumb)));
        const HVX_VectorPair s23 = hvx_vec_f16_to_f32_shuff(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(sumc, sumd)));
        const HVX_Vector     l0  = hvx_vec_reduce_sum_f32(Q6_V_lo_W(s01));
        const HVX_Vector     l1  = hvx_vec_reduce_sum_f32(Q6_V_hi_W(s01));
        const HVX_Vector     l2  = hvx_vec_reduce_sum_f32(Q6_V_lo_W(s23));
        const HVX_Vector     l3  = hvx_vec_reduce_sum_f32(Q6_V_hi_W(s23));

        // lane j of [x0, x1, x2, x3, x0, ...] is x(j % 4): lanes r_vec_off .. r_vec_off + 3 are rows r .. r+3
        const HVX_Vector rowmax_acc_v = Q6_V_lo_W(Q6_W_vshuff_VVR(m23, m01, -4));
        const HVX_Vector l01 = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vec_f32_to_f16(l1, l1), hvx_vec_f32_to_f16(l0, l0), -2));
        const HVX_Vector l23 = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vec_f32_to_f16(l3, l3), hvx_vec_f32_to_f16(l2, l2), -2));
        const HVX_Vector rowsum_acc_v = Q6_V_lo_W(Q6_W_vshuff_VVR(l23, l01, -4));

        const HVX_VectorPred q_lanes = Q6_Q_and_QQn(Q6_Q_vsetq2_R((r_vec_off + 4) * 2), Q6_Q_vsetq_R(r_vec_off * 2));
        Q6_vmem_QRIV(q_lanes, &factx->vtcm_s_rowmax[r_vec_idx], rowmax_acc_v);
        Q6_vmem_QRIV(q_lanes, &factx->vtcm_p_rowsum[r_vec_idx], rowsum_acc_v);
    }

    fa_ml_update_rows_exp2(factx, row_start, row_end);
}

// Serial m/l update + build_D.  Must run after softmax barrier (s_rowmax written by all threads).
//
// noinline: function boundary acts as a hard compiler barrier so the (size_t)addr scatter
// intrinsics inside cannot be hoisted past the call site.  Mirrors the structural protection
// matmul gets for free via worker_pool function-pointer dispatch.  Without this, the compiler
// can reorder the scatter past the subsequent hmx_queue_push and the HMX-queue worker thread
// reads stale VTCM (PPL → ~vocab-size).
static __attribute__((noinline)) void fa_ml_update_and_build_d(struct hmx_fa_context * factx,
                                                               size_t                  n_rows_g,
                                                               size_t                  n_row_tiles,
                                                               size_t                  n_row_tiles_g_br) {
    // Reuse s_rowmax buffer for exp(m_diff) — safe because softmax is fully complete
    HVX_Vector * const mvec_exp_m_diff = factx->vtcm_s_rowmax;

    const size_t n_row_vec_cnt = hmx_ceil_div(n_rows_g, 64);
    for (size_t i = 0; i < n_row_vec_cnt; ++i) {
        HVX_Vector v_m_prev = factx->vtcm_m_vec[i];
        HVX_Vector v_m_curr = Q6_Vhf_vmax_VhfVhf(v_m_prev, factx->vtcm_s_rowmax[i]);
        HVX_Vector v_m_diff = Q6_Vqf16_vsub_VhfVhf(v_m_prev, v_m_curr);

        HVX_Vector v_exp_m_diff;
        if (factx->exp2_hf) {
            // Base-2 path: must match P = exp2(S - m_new) in fa_softmax_thread.
            v_exp_m_diff = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(v_m_diff));
        } else {
            HVX_VectorPair vp_diff = hvx_vec_f16_to_f32_shuff(Q6_Vhf_equals_Vqf16(v_m_diff));
            HVX_Vector     exp_lo  = hvx_vec_exp_f32(Q6_V_lo_W(vp_diff));
            HVX_Vector     exp_hi  = hvx_vec_exp_f32(Q6_V_hi_W(vp_diff));
            v_exp_m_diff           = hvx_vec_f32_to_f16_shuff(exp_lo, exp_hi);
        }

        HVX_Vector v_l_curr = Q6_Vqf16_vmpy_Vqf16Vhf(factx->vtcm_l_vec[i], v_exp_m_diff);
        v_l_curr            = Q6_Vqf16_vadd_Vqf16Vhf(v_l_curr, factx->vtcm_p_rowsum[i]);

        factx->vtcm_m_vec[i] = v_m_curr;
        factx->vtcm_l_vec[i] = v_l_curr;
        mvec_exp_m_diff[i]   = v_exp_m_diff;
    }

    // Build diagonal tile D = diag(exp(m_diff))
    const HVX_Vector     v_offsets = *(const HVX_Vector *) d_tile_scatter_offsets;
    const HVX_VectorPred q_32_mask = Q6_Q_vsetq_R(32 * sizeof(__fp16));
    for (size_t i = 0; i < n_row_tiles; ++i) {
        const HVX_Vector v_content = Q6_V_vror_VR(mvec_exp_m_diff[i / 2], (i % 2) * 64);
        __fp16 *         out_base  = factx->vtcm_d_tiles + i * HMX_FP16_TILE_N_ELMS;
        Q6_vscatter_QRMVhV(q_32_mask, (size_t) out_base, HMX_FP16_TILE_SIZE - 1, v_offsets, v_content);
        // Compiler barrier — Q6_vscatter takes (size_t)addr; without this the
        // compiler may not recognize the volatile read below as aliasing and
        // could reorder it before the scatter, defeating the HW drain.
        __asm__ __volatile__("" ::: "memory");
        // Per-tile drain: scatter regions are disjoint (stride > tile size),
        // so a single drain at tile 0 does NOT retire later tiles' entries.
        (void) *(volatile HVX_Vector *) out_base;
    }
}

// Build D = diag(1/l) tile for the final O = D @ O normalization.
//
// noinline: same rationale as fa_ml_update_and_build_d — keeps Q6_vscatter from
// being hoisted past the subsequent hmx_queue_push at the o_norm call site.
static __attribute__((noinline)) void fa_build_d_diag_inv_l(struct hmx_fa_context * factx,
                                                            size_t                  n_row_tiles,
                                                            size_t                  n_row_tiles_g_br) {
    const HVX_Vector     v_offsets = *(const HVX_Vector *) d_tile_scatter_offsets;
    const HVX_VectorPred q_32_mask = Q6_Q_vsetq_R(32 * sizeof(__fp16));
    const HVX_Vector     one       = hvx_vec_splat_f32(1.0f);

    HVX_Vector v_content = Q6_V_vzero();
    for (size_t i = 0; i < n_row_tiles; ++i) {
        if ((i % 2) == 0) {
            HVX_Vector     v_l_hf = Q6_Vhf_equals_Vqf16(factx->vtcm_l_vec[i / 2]);
            HVX_VectorPair vp_l   = hvx_vec_f16_to_f32_shuff(v_l_hf);
            HVX_Vector     inv_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(one, hvx_vec_inverse_f32(Q6_V_lo_W(vp_l))));
            HVX_Vector     inv_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(one, hvx_vec_inverse_f32(Q6_V_hi_W(vp_l))));
            v_content = hvx_vec_f32_to_f16_shuff(inv_lo, inv_hi);
        } else {
            v_content = Q6_V_vror_VR(v_content, 64);
        }

        __fp16 * out_base = factx->vtcm_d_tiles + i * HMX_FP16_TILE_N_ELMS;
        Q6_vscatter_QRMVhV(q_32_mask, (size_t) out_base, HMX_FP16_TILE_SIZE - 1, v_offsets, v_content);
        // Compiler barrier — see fa_ml_update_and_build_d for rationale.
        __asm__ __volatile__("" ::: "memory");
        (void) *(volatile HVX_Vector *) out_base;
    }
}

// Combined: multi-thread softmax -> barrier -> serial m/l update + build_D
static void fa_phase_softmax_and_build_d(struct hmx_fa_context * factx,
                                         fa_softmax_args_t *     sargs,
                                         size_t                  n_row_tiles,
                                         size_t                  n_row_tiles_g_br) {
    worker_pool_context_t wp = factx->octx->ctx->worker_pool;
    const size_t n_row_vec_cnt = hmx_ceil_div(sargs->n_rows_g, 64);

    const bool fast = factx->exp2_hf && !sargs->mask && !sargs->has_alibi && factx->logit_softcap == 0.0f;
    // the masked F32 softmax with the mask in VTCM and whole 64-column vectors (the LLM attention)
    const bool rows4 = !factx->exp2_hf && sargs->mask_vtcm && sargs->kv_rows % 64 == 0 && !sargs->has_alibi &&
                       factx->logit_softcap == 0.0f;
    worker_callback_t fn = fast ? fa_softmax_thread_exp2 : rows4 ? fa_softmax_thread_rows4 : fa_softmax_thread;
    const size_t n_units = fast || rows4 ? hmx_ceil_div(sargs->n_rows_g, 4) : n_row_vec_cnt;
    if (factx->n_threads > 1 && n_units >= 2) {
        uint32_t n_use = (uint32_t) hex_smin((size_t) factx->n_threads, n_units);
        worker_pool_run_func(wp, fn, sargs, n_use);
    } else {
        fn(1, 0, sargs);
    }
    // barrier implicit in worker_pool_run_func return

    if (!fast) {  // the exp2 threads update m/l and build D for their rows
        fa_ml_update_and_build_d(factx, sargs->n_rows_g, n_row_tiles, n_row_tiles_g_br);
    }
}

// ============================================================================
// HMX job structs and worker functions
// ============================================================================

typedef struct {
    const __fp16 * q_tiles;
    const __fp16 * k_tiles;
    __fp16 *       s_tiles;
    size_t         n_row_tiles;
    size_t         n_col_tiles;
    size_t         n_dot_tiles;  // DK / 32
    size_t         n_tiles_per_bc;
    uint8_t *      hmx_scales;
} hmx_fa_qk_job_t;

static void hmx_fa_qk_dot_worker(void * data) {
    hmx_fa_qk_job_t * job            = (hmx_fa_qk_job_t *) data;
    const size_t      n_row_tiles    = job->n_row_tiles;
    const size_t      n_col_tiles    = job->n_col_tiles;
    const size_t      n_dot_tiles    = job->n_dot_tiles;
    const size_t      n_tiles_per_bc = job->n_tiles_per_bc;
    const __fp16 * restrict q_tiles  = job->q_tiles;
    const __fp16 * restrict k_tiles  = job->k_tiles;
    __fp16 * restrict s_tiles        = job->s_tiles;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);

    Q6_bias_mxmem2_A((void *) job->hmx_scales);
    for (size_t r = 0; r < n_row_tiles; ++r) {
        for (size_t c = 0; c < n_col_tiles; ++c) {
            const __fp16 * row_tiles = q_tiles + r * HMX_FP16_TILE_N_ROWS * n_dot_tiles * HMX_FP16_TILE_N_COLS;
            const __fp16 * col_tiles = k_tiles + c * HMX_FP16_TILE_N_COLS * n_dot_tiles * HMX_FP16_TILE_N_COLS;
            __fp16 *       out_tile  = s_tiles + (r * n_tiles_per_bc + c) * HMX_FP16_TILE_N_ELMS;

            for (size_t k = 0; k < n_dot_tiles; ++k) {
                Q6_activation_hf_mxmem_RR((unsigned int) row_tiles, 2047);
                Q6_weight_hf_mxmem_RR((unsigned int) col_tiles, 2047);
                row_tiles += HMX_FP16_TILE_N_ELMS;
                col_tiles += HMX_FP16_TILE_N_ELMS;
            }
            Q6_mxmem_AR_after_hf(out_tile, 0);
        }
    }
}

typedef struct {
    __fp16 *       o_curr;
    const __fp16 * o_prev;
    const __fp16 * p_tiles;
    const __fp16 * v_tiles;
    const __fp16 * d_tiles;
    uint8_t *      hmx_scales;
    size_t         n_row_tiles;
    size_t         n_col_tiles;
    size_t         n_row_tiles_g_br;
    size_t         n_tiles_per_bc;
    size_t         DV;
} hmx_fa_o_update_job_t;

static void hmx_fa_o_update_worker(void * data) {
    hmx_fa_o_update_job_t * job              = (hmx_fa_o_update_job_t *) data;
    const size_t            n_row_tiles      = job->n_row_tiles;
    const size_t            n_col_tiles      = job->n_col_tiles;
    const size_t            n_row_tiles_g_br = job->n_row_tiles_g_br;
    const size_t            n_tiles_per_bc   = job->n_tiles_per_bc;
    const size_t            DV_tiles         = job->DV / 32;
    const __fp16 * restrict d_tiles          = job->d_tiles;
    const __fp16 * restrict p_tiles          = job->p_tiles;
    const __fp16 * restrict v_tiles          = job->v_tiles;
    const __fp16 * restrict o_prev           = job->o_prev;
    __fp16 * restrict o_curr                 = job->o_curr;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(DV_tiles > 0);

    Q6_bias_mxmem2_A((void *) job->hmx_scales);
    for (size_t r = 0; r < n_row_tiles; ++r) {
        for (size_t c = 0; c < DV_tiles; ++c) {
            // D[r,r] @ O_prev[r,c] — only the diagonal tile; none for the first KV block (o_prev NULL)
            if (o_prev) {
                const __fp16 * d_diag = d_tiles + r * HMX_FP16_TILE_N_ELMS;
                const __fp16 * o_rc   = o_prev + (c * n_row_tiles_g_br + r) * HMX_FP16_TILE_N_ELMS;
                Q6_activation_hf_mxmem_RR((unsigned int) d_diag, 2047);
                Q6_weight_hf_mxmem_RR((unsigned int) o_rc, 2047);
            }

            // P @ V (accumulate on same accumulator)
            const __fp16 * p_tile_in = p_tiles + (r * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
            const __fp16 * v_tile_in = v_tiles + (c * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
            for (size_t k = 0; k < n_col_tiles; ++k) {
                Q6_activation_hf_mxmem_RR((unsigned int) p_tile_in, 2047);
                Q6_weight_hf_mxmem_RR((unsigned int) v_tile_in, 2047);
                p_tile_in += HMX_FP16_TILE_N_ELMS;
                v_tile_in += HMX_FP16_TILE_N_ELMS;
            }

            __fp16 * o_tile_out = o_curr + (c * n_row_tiles_g_br + r) * HMX_FP16_TILE_N_ELMS;
            Q6_mxmem_AR_after_hf(o_tile_out, 0);
        }
    }
}

typedef struct {
    __fp16 *       o_curr;   // output (row-major tile layout)
    const __fp16 * o_prev;   // input (column-major tile layout)
    const __fp16 * d_tiles;  // diag(1/l) tiles
    uint8_t *      hmx_scales;
    size_t         n_row_tiles;
    size_t         n_row_tiles_g_br;
    size_t         DV;
} hmx_fa_o_norm_job_t;

static void hmx_fa_o_norm_worker(void * data) {
    hmx_fa_o_norm_job_t * job              = (hmx_fa_o_norm_job_t *) data;
    const size_t          n_row_tiles      = job->n_row_tiles;
    const size_t          n_row_tiles_g_br = job->n_row_tiles_g_br;
    const size_t          DV_tiles         = job->DV / 32;
    const __fp16 * restrict d_tiles        = job->d_tiles;
    const __fp16 * restrict o_prev         = job->o_prev;
    __fp16 * restrict o_curr               = job->o_curr;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(DV_tiles > 0);

    Q6_bias_mxmem2_A((void *) job->hmx_scales);
    for (size_t r = 0; r < n_row_tiles; ++r) {
        for (size_t c = 0; c < DV_tiles; ++c) {
            const __fp16 * d_diag = d_tiles + r * HMX_FP16_TILE_N_ELMS;
            const __fp16 * o_rc   = o_prev + (c * n_row_tiles_g_br + r) * HMX_FP16_TILE_N_ELMS;
            __fp16 *       o_out  = o_curr + (r * DV_tiles + c) * HMX_FP16_TILE_N_ELMS;

            Q6_activation_hf_mxmem_RR((unsigned int) d_diag, 2047);
            Q6_weight_hf_mxmem_RR((unsigned int) o_rc, 2047);
            Q6_mxmem_AR_after_hf(o_out, 0);
        }
    }
}

// Populate per-GQA-row ALiBi slopes for a given KV head.
// Row r in the GQA-merged block maps to Q head h = kv_head * G + r % G.
// slope(h) = m0^(h+1) when h < n_head_log2, else m1^(2*(h-n_head_log2)+1).
// When max_bias == 0, all slopes are 1.0 (no ALiBi).
static __attribute__((noinline)) void fa_compute_slopes(fa_softmax_args_t * sargs,
                              const struct hmx_fa_context * factx,
                              uint32_t                      kv_head,
                              size_t                        n_rows_g) {
    if (factx->max_bias == 0.0f) {
        for (size_t r = 0; r < n_rows_g; ++r) {
            sargs->slopes[r] = 1.0f;
        }
        return;
    }

    const uint32_t G           = factx->G;
    const uint32_t n_head_log2 = factx->n_head_log2;
    const float    m0          = factx->m0;
    const float    m1          = factx->m1;

    for (size_t r = 0; r < n_rows_g; ++r) {
        const uint32_t h = kv_head * G + r % G;
        sargs->slopes[r] = (h < n_head_log2) ? powf(m0, h + 1) : powf(m1, 2 * (h - n_head_log2) + 1);
    }
}

// ============================================================================
// Core HMX flash attention algorithm (GQA-merged)
// ============================================================================


// The KV length that the Q rows attend to: the end of the last 64 KV columns with a mask value above -inf in one of the
// n_rows mask rows (of any mask head and sequence). The KV columns after it (the padding of an LLM KV cache, < 256
// columns: those are prefetched) add nothing to the softmax. n_kv is a multiple of 64.
static uint32_t hmx_fa_mask_kv_len(const struct htp_tensor * mask, uint32_t n_rows, uint32_t n_kv) {
    const uint32_t tail = hex_smin(n_kv, 256);
    uint32_t       end  = 64;
    for (uint32_t i3 = 0; i3 < mask->ne[3]; ++i3) {
        for (uint32_t i2 = 0; i2 < mask->ne[2]; ++i2) {
            const uint8_t * m = (const uint8_t *) mask->data + i2 * mask->nb[2] + i3 * mask->nb[3];
            hex_l2fetch(m + (n_kv - tail) * sizeof(__fp16), tail * sizeof(__fp16), mask->nb[1], n_rows);
            for (uint32_t c = n_kv; c > end; c -= 64) {
                HVX_Vector mx = Q6_Vh_vsplat_R(0xfc00);
                for (uint32_t r = 0; r < n_rows; ++r) {
                    mx = Q6_Vhf_vmax_VhfVhf(mx, hvx_vmemu(m + r * mask->nb[1] + (c - 64) * sizeof(__fp16)));
                }
                if (hvx_vec_get_f16(hvx_vec_reduce_max_f16(mx)) != (_Float16) -INFINITY) {
                    end = c;
                    break;
                }
            }
        }
    }
    return end;
}

// ============================================================================
// Fast multi-head pipelined 1-block path for short unmasked FA (e.g. DiT:
// D=64, G=1, n_q<=64, n_kv<=384, F32 Q/dst, F16 K/V, 16 heads in 2x8 batches).
// Keeps 2 batches of up to 8 heads in VTCM so DMA, HVX and HMX overlap with
// 6 worker dispatches total, no D tiles, and F32 1/l normalization in O store.
// ============================================================================

typedef struct {
    const float *  q_dma;
    __fp16 *       k_dma;
    __fp16 *       v_dma;
    __fp16 *       q_tiles;
    __fp16 *       k_tiles;
    __fp16 *       v_tiles;
    uint32_t       bh;
    uint32_t       n_q;
    uint32_t       n_kv;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_tiles_per_bc;
    uint32_t       Bc;
} fa_short_prep_args_t;

static void fa_short_prep_thread(unsigned int n, unsigned int i, void * data) {
    const fa_short_prep_args_t * a = (const fa_short_prep_args_t *) data;
    const uint32_t n_col_rows = a->n_col_tiles * HMX_FP16_TILE_N_ROWS;
    const size_t   q_t_elms   = (size_t) a->n_row_tiles * 2 * HMX_FP16_TILE_N_ELMS;
    const size_t   k_t_elms   = (size_t) a->n_col_tiles * 2 * HMX_FP16_TILE_N_ELMS;
    const size_t   v_t_elms   = (size_t) 2 * a->n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
    const HVX_Vector vzero    = Q6_V_vzero();

    // Split across heads (and if n > bh, still works cleanly by head)
    const uint32_t h_start = (uint32_t) ((size_t) a->bh * i / n);
    const uint32_t h_end   = (uint32_t) ((size_t) a->bh * (i + 1) / n);
    for (uint32_t h = h_start; h < h_end; ++h) {
        // 1. Q F32 -> F16 tiles (DK = 64 -> 2 tiles/row_tile)
        const float * q_src = a->q_dma + (size_t) h * a->n_q * 64;
        __fp16 *      q_dst = a->q_tiles + (size_t) h * q_t_elms;
        const uint32_t n_q_pad = a->n_row_tiles * HMX_FP16_TILE_N_ROWS;
        for (uint32_t r = 0; r < n_q_pad; r += 2) {
            const uint32_t r0 = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t r1 = (r % HMX_FP16_TILE_N_ROWS) / 2;
            HVX_Vector *   t0 = (HVX_Vector *) (q_dst + (r0 * 2 + 0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector *   t1 = (HVX_Vector *) (q_dst + (r0 * 2 + 1) * HMX_FP16_TILE_N_ELMS);
            if (r + 1 < a->n_q) {
                const HVX_Vector * p0 = (const HVX_Vector *) (q_src + (size_t) r * 64);
                const HVX_Vector * p1 = (const HVX_Vector *) (q_src + (size_t) (r + 1) * 64);
                t0[r1] = hvx_vec_f32_to_f16_shuff(p0[0], p1[0]);
                t1[r1] = hvx_vec_f32_to_f16_shuff(p0[1], p1[1]);
            } else if (r < a->n_q) {
                const HVX_Vector * p0 = (const HVX_Vector *) (q_src + (size_t) r * 64);
                t0[r1] = hvx_vec_f32_to_f16_shuff(p0[0], vzero);
                t1[r1] = hvx_vec_f32_to_f16_shuff(p0[1], vzero);
            } else {
                t0[r1] = vzero;
                t1[r1] = vzero;
            }
        }

        // 2. K F16 -> K tiles (zero padding rows n_kv .. n_col_rows - 1 in k_dma)
        __fp16 * k_src = a->k_dma + (size_t) h * a->Bc * 64;
        __fp16 * k_dst = a->k_tiles + (size_t) h * k_t_elms;
        for (uint32_t r = a->n_kv; r < n_col_rows; ++r) {
            *(HVX_Vector *) (k_src + (size_t) r * 64) = vzero;
        }
        hmx_interleave_rows_to_tiles(k_dst, k_src, (int) n_col_rows, 64, 64, 0, (int) n_col_rows);
        __asm__ __volatile__("" ::: "memory");
        for (uint32_t ct = 0; ct < a->n_col_tiles; ++ct) {
            (void) *(volatile HVX_Vector *) (k_dst + (size_t) ct * 2 * HMX_FP16_TILE_N_ELMS);
        }

        // 3. V F16 -> V tiles (zero padding rows n_kv .. n_col_rows - 1 in v_dma)
        __fp16 * v_src = a->v_dma + (size_t) h * a->Bc * 64;
        __fp16 * v_dst = a->v_tiles + (size_t) h * v_t_elms;
        for (uint32_t r = a->n_kv; r < n_col_rows; ++r) {
            *(HVX_Vector *) (v_src + (size_t) r * 64) = vzero;
        }
        hmx_interleave_cols_to_tiles(v_dst, v_src, (int) n_col_rows, 64, 64, (int) a->n_tiles_per_bc, 0, (int) n_col_rows);
    }
}

typedef struct {
    const __fp16 * q_tiles;
    const __fp16 * k_tiles;
    __fp16 *       sp_tiles;
    const __fp16 * scales;
    uint32_t       bh;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_tiles_per_bc;
} fa_short_qk_job_t;

static void fa_short_qk_worker(void * data) {
    const fa_short_qk_job_t * j = (const fa_short_qk_job_t *) data;
    const size_t q_elms  = (size_t) j->n_row_tiles * 2 * HMX_FP16_TILE_N_ELMS;
    const size_t k_elms  = (size_t) j->n_col_tiles * 2 * HMX_FP16_TILE_N_ELMS;
    const size_t sp_elms = (size_t) j->n_row_tiles * j->n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;

    Q6_bias_mxmem2_A((void *) j->scales);
    for (uint32_t h = 0; h < j->bh; ++h) {
        const __fp16 * q_h  = j->q_tiles + h * q_elms;
        const __fp16 * k_h  = j->k_tiles + h * k_elms;
        __fp16 *       sp_h = j->sp_tiles + h * sp_elms;
        for (uint32_t r = 0; r < j->n_row_tiles; ++r) {
            const __fp16 * rt = q_h + r * 2 * HMX_FP16_TILE_N_ELMS;
            for (uint32_t c = 0; c < j->n_col_tiles; ++c) {
                Q6_mxclracc_hf();
                const __fp16 * ct = k_h + c * 2 * HMX_FP16_TILE_N_ELMS;
                Q6_activation_hf_mxmem_RR_deep((unsigned int) rt, 4095);
                Q6_weight_hf_mxmem_RR((unsigned int) ct, 4095);
                Q6_mxmem_AR_after_hf(sp_h + (r * j->n_tiles_per_bc + c) * HMX_FP16_TILE_N_ELMS, 0);
            }
        }
    }
}

typedef struct {
    const __fp16 * sp_tiles;
    const __fp16 * v_tiles;
    __fp16 *       o_tiles;
    const __fp16 * scales;
    uint32_t       bh;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_tiles_per_bc;
} fa_short_pv_job_t;

static void fa_short_pv_worker(void * data) {
    const fa_short_pv_job_t * j = (const fa_short_pv_job_t *) data;
    const size_t   sp_elms = (size_t) j->n_row_tiles * j->n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
    const size_t   v_elms  = (size_t) 2 * j->n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
    const size_t   o_elms  = (size_t) j->n_row_tiles * 2 * HMX_FP16_TILE_N_ELMS;
    const uint32_t range   = 2048u * j->n_col_tiles - 1;

    Q6_bias_mxmem2_A((void *) j->scales);
    for (uint32_t h = 0; h < j->bh; ++h) {
        const __fp16 * p_h = j->sp_tiles + h * sp_elms;
        const __fp16 * v_h = j->v_tiles + h * v_elms;
        __fp16 *       o_h = j->o_tiles + h * o_elms;
        for (uint32_t r = 0; r < j->n_row_tiles; ++r) {
            const __fp16 * pt = p_h + r * j->n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
            for (uint32_t c = 0; c < 2; ++c) {
                Q6_mxclracc_hf();
                const __fp16 * vt = v_h + c * j->n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
                Q6_activation_hf_mxmem_RR_deep((unsigned int) pt, range);
                Q6_weight_hf_mxmem_RR((unsigned int) vt, range);
                Q6_mxmem_AR_after_hf(o_h + (r * 2 + c) * HMX_FP16_TILE_N_ELMS, 0);
            }
        }
    }
}

typedef struct {
    __fp16 * sp_tiles;
    float *  inv_l;  // [bh][64]
    uint32_t bh;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t n_row_tiles;
    uint32_t n_tiles_per_bc;
    uint32_t Bc;
} fa_short_sm_args_t;

static void fa_short_sm_thread(unsigned int n, unsigned int i, void * data) {
    const fa_short_sm_args_t * a = (const fa_short_sm_args_t *) data;
    const uint32_t n_rg      = (a->n_q + 3) / 4;  // 4-row groups per head
    const uint32_t tot_units = a->bh * n_rg;
    const uint32_t u_start   = (uint32_t) ((size_t) tot_units * i / n);
    const uint32_t u_end     = (uint32_t) ((size_t) tot_units * (i + 1) / n);

    const size_t         sp_elms   = (size_t) a->n_row_tiles * a->n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
    const size_t         dual      = HMX_FP16_TILE_N_ELMS * 2 * sizeof(__fp16) / sizeof(HVX_Vector);
    const HVX_Vector     v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const size_t         n_full    = a->n_kv / 64;
    const size_t         n_tail    = a->n_kv % 64;
    const HVX_VectorPred q_tail0   = Q6_Q_vsetq2_R(hex_smin(n_tail, 32) * 2 * sizeof(__fp16));
    const HVX_VectorPred q_tail1   = Q6_Q_vsetq_R((n_tail > 32 ? n_tail - 32 : 0) * 2 * sizeof(__fp16));
    const bool           has_t1    = n_tail > 32;

    for (uint32_t u = u_start; u < u_end; ++u) {
        const uint32_t h  = u / n_rg;
        const uint32_t r  = (u % n_rg) * 4;
        const uint32_t r0 = r / HMX_FP16_TILE_N_ROWS;
        const uint32_t r1 = r % HMX_FP16_TILE_N_ROWS;

        HVX_Vector * sp_base = (HVX_Vector *) (a->sp_tiles + h * sp_elms + r0 * HMX_FP16_TILE_N_ROWS * a->Bc) + r1 / 2;

        HVX_Vector mxa = v_neg_inf, mxb = v_neg_inf;
        for (size_t ci = 0; ci < n_full; ++ci) {
            const HVX_Vector * sp = sp_base + ci * dual;
            mxa = Q6_Vhf_vmax_VhfVhf(mxa, Q6_Vhf_vmax_VhfVhf(sp[0], sp[16]));
            mxb = Q6_Vhf_vmax_VhfVhf(mxb, Q6_Vhf_vmax_VhfVhf(sp[1], sp[17]));
        }
        if (n_tail) {
            const HVX_Vector * sp = sp_base + n_full * dual;
            HVX_Vector ta0 = Q6_V_vmux_QVV(q_tail0, sp[0], v_neg_inf);
            HVX_Vector tb0 = Q6_V_vmux_QVV(q_tail0, sp[1], v_neg_inf);
            mxa = Q6_Vhf_vmax_VhfVhf(mxa, has_t1 ? Q6_Vhf_vmax_VhfVhf(ta0, Q6_V_vmux_QVV(q_tail1, sp[16], v_neg_inf)) : ta0);
            mxb = Q6_Vhf_vmax_VhfVhf(mxb, has_t1 ? Q6_Vhf_vmax_VhfVhf(tb0, Q6_V_vmux_QVV(q_tail1, sp[17], v_neg_inf)) : tb0);
        }
        for (int w = 4; w < 128; w <<= 1) {
            mxa = Q6_Vhf_vmax_VhfVhf(mxa, Q6_V_vror_VR(mxa, w));
            mxb = Q6_Vhf_vmax_VhfVhf(mxb, Q6_V_vror_VR(mxb, w));
        }

        const HVX_Vector m0  = hvx_vec_repl_f16(mxa);
        const HVX_Vector m1  = hvx_vec_repl_f16(Q6_V_vror_VR(mxa, 2));
        const HVX_Vector m2  = hvx_vec_repl_f16(mxb);
        const HVX_Vector m3  = hvx_vec_repl_f16(Q6_V_vror_VR(mxb, 2));
        const HVX_Vector m01 = Q6_V_lo_W(Q6_W_vshuff_VVR(m1, m0, -2));
        const HVX_Vector m23 = Q6_V_lo_W(Q6_W_vshuff_VVR(m3, m2, -2));

        HVX_Vector suma = Q6_V_vzero(), sumb = Q6_V_vzero(), sumc = Q6_V_vzero(), sumd = Q6_V_vzero();
        for (size_t ci = 0; ci < n_full; ++ci) {
            HVX_Vector * sp = sp_base + ci * dual;
            const HVX_Vector pa = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sp[0], m01)));
            const HVX_Vector pb = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sp[16], m01)));
            const HVX_Vector pc = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sp[1], m23)));
            const HVX_Vector pd = hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sp[17], m23)));
            sp[0]  = pa;
            sp[16] = pb;
            sp[1]  = pc;
            sp[17] = pd;
            suma = Q6_Vqf16_vadd_Vqf16Vhf(suma, pa);
            sumb = Q6_Vqf16_vadd_Vqf16Vhf(sumb, pb);
            sumc = Q6_Vqf16_vadd_Vqf16Vhf(sumc, pc);
            sumd = Q6_Vqf16_vadd_Vqf16Vhf(sumd, pd);
        }
        if (n_tail) {
            HVX_Vector * sp = sp_base + n_full * dual;
            const HVX_Vector sa = Q6_V_vmux_QVV(q_tail0, sp[0], v_neg_inf);
            const HVX_Vector sc = Q6_V_vmux_QVV(q_tail0, sp[1], v_neg_inf);
            const HVX_Vector pa = Q6_V_vmux_QVV(q_tail0, hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sa, m01))), Q6_V_vzero());
            const HVX_Vector pc = Q6_V_vmux_QVV(q_tail0, hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sc, m23))), Q6_V_vzero());
            sp[0] = pa;
            sp[1] = pc;
            suma  = Q6_Vqf16_vadd_Vqf16Vhf(suma, pa);
            sumc  = Q6_Vqf16_vadd_Vqf16Vhf(sumc, pc);
            if (has_t1) {
                const HVX_Vector sb = Q6_V_vmux_QVV(q_tail1, sp[16], v_neg_inf);
                const HVX_Vector sd = Q6_V_vmux_QVV(q_tail1, sp[17], v_neg_inf);
                const HVX_Vector pb = Q6_V_vmux_QVV(q_tail1, hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sb, m01))), Q6_V_vzero());
                const HVX_Vector pd = Q6_V_vmux_QVV(q_tail1, hvx_exp2_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(sd, m23))), Q6_V_vzero());
                sp[16] = pb;
                sp[17] = pd;
                sumb   = Q6_Vqf16_vadd_Vqf16Vhf(sumb, pb);
                sumd   = Q6_Vqf16_vadd_Vqf16Vhf(sumd, pd);
            }
        }

        const HVX_VectorPair s01 = hvx_vec_f16_to_f32_shuff(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(suma, sumb)));
        const HVX_VectorPair s23 = hvx_vec_f16_to_f32_shuff(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(sumc, sumd)));
        float * inv = a->inv_l + (size_t) h * 64 + r;
        inv[0] = 1.0f / hvx_vec_get_f32(hvx_vec_reduce_sum_f32(Q6_V_lo_W(s01)));
        inv[1] = 1.0f / hvx_vec_get_f32(hvx_vec_reduce_sum_f32(Q6_V_hi_W(s01)));
        inv[2] = 1.0f / hvx_vec_get_f32(hvx_vec_reduce_sum_f32(Q6_V_lo_W(s23)));
        inv[3] = 1.0f / hvx_vec_get_f32(hvx_vec_reduce_sum_f32(Q6_V_hi_W(s23)));
    }
}

typedef struct {
    const __fp16 * o_tiles;
    const float *  inv_l;
    float *        o_stage;  // [n_q][bh][64]
    uint32_t       bh;
    uint32_t       n_q;
    uint32_t       n_row_tiles;
} fa_short_ostore_args_t;

static void fa_short_ostore_thread(unsigned int n, unsigned int i, void * data) {
    const fa_short_ostore_args_t * a = (const fa_short_ostore_args_t *) data;
    const uint32_t n_pairs   = (a->n_q + 1) / 2;
    const uint32_t tot_units = a->bh * n_pairs;
    const uint32_t u_start   = (uint32_t) ((size_t) tot_units * i / n);
    const uint32_t u_end     = (uint32_t) ((size_t) tot_units * (i + 1) / n);
    const size_t   o_elms    = (size_t) a->n_row_tiles * 2 * HMX_FP16_TILE_N_ELMS;

    for (uint32_t u = u_start; u < u_end; ++u) {
        const uint32_t h  = u / n_pairs;
        const uint32_t r  = (u % n_pairs) * 2;
        const uint32_t r0 = r / HMX_FP16_TILE_N_ROWS;
        const uint32_t r1 = (r % HMX_FP16_TILE_N_ROWS) / 2;

        const __fp16 *     tbase = a->o_tiles + h * o_elms + r0 * 2 * HMX_FP16_TILE_N_ELMS;
        const HVX_Vector * t0    = (const HVX_Vector *) (tbase + 0 * HMX_FP16_TILE_N_ELMS);
        const HVX_Vector * t1    = (const HVX_Vector *) (tbase + 1 * HMX_FP16_TILE_N_ELMS);
        const HVX_Vector   inv0  = hvx_vec_splat_f32(a->inv_l[(size_t) h * 64 + r]);
        const HVX_Vector   inv1  = hvx_vec_splat_f32(a->inv_l[(size_t) h * 64 + r + 1]);

        const HVX_VectorPair vp0 = hvx_vec_f16_to_f32_shuff(t0[r1]);
        const HVX_VectorPair vp1 = hvx_vec_f16_to_f32_shuff(t1[r1]);

        HVX_Vector * out0 = (HVX_Vector *) (a->o_stage + ((size_t) r * a->bh + h) * 64);
        out0[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp0), inv0));
        out0[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp1), inv0));
        if (r + 1 < a->n_q) {
            HVX_Vector * out1 = (HVX_Vector *) (a->o_stage + ((size_t) (r + 1) * a->bh + h) * 64);
            out1[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp0), inv1));
            out1[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp1), inv1));
        }
    }
}

static int hmx_fa_short_unmasked(struct htp_ops_context * octx, float scale) {
    struct htp_context *      ctx = octx->ctx;
    const struct htp_tensor * q   = octx->src[0];
    const struct htp_tensor * k   = octx->src[1];
    const struct htp_tensor * v   = octx->src[2];
    const struct htp_tensor * dst = octx->dst;

    const uint32_t n_q         = q->ne[1];
    const uint32_t n_heads     = q->ne[2];
    const uint32_t n_kv        = k->ne[1];
    const uint32_t n_row_tiles = (uint32_t) hmx_ceil_div(n_q, HMX_FP16_TILE_N_ROWS);
    const uint32_t n_col_tiles = (uint32_t) hmx_ceil_div(n_kv, HMX_FP16_TILE_N_COLS);
    const uint32_t Bc          = (uint32_t) hex_align_up(n_kv, 64);
    const uint32_t n_t_bc      = Bc / HMX_FP16_TILE_N_COLS;
    const uint32_t n_threads   = octx->n_threads;

    const uint32_t bh_max = hex_smin(8u, (n_heads + 1) / 2);

    const size_t q_dma_bytes  = hex_align_up((size_t) bh_max * n_q * 64 * sizeof(float), 4096);
    const size_t kv_dma_bytes = hex_align_up((size_t) bh_max * Bc * 64 * sizeof(__fp16), 4096);
    const size_t q_t_bytes    = hex_align_up((size_t) bh_max * n_row_tiles * 2 * HMX_FP16_TILE_SIZE, 4096);
    const size_t k_t_bytes    = hex_align_up((size_t) bh_max * n_col_tiles * 2 * HMX_FP16_TILE_SIZE, 4096);
    const size_t v_t_bytes    = hex_align_up((size_t) bh_max * 2 * n_t_bc * HMX_FP16_TILE_SIZE, 4096);
    const size_t sp_t_bytes   = hex_align_up((size_t) bh_max * n_row_tiles * n_t_bc * HMX_FP16_TILE_SIZE, 4096);
    const size_t o_t_bytes    = hex_align_up((size_t) bh_max * n_row_tiles * 2 * HMX_FP16_TILE_SIZE, 4096);
    const size_t o_st_bytes   = hex_align_up((size_t) n_q * bh_max * 64 * sizeof(float), 4096);
    const size_t inv_l_bytes  = hex_align_up((size_t) bh_max * 64 * sizeof(float), 128);

    uint8_t * cur = ctx->vtcm_base;
    float *   q_dma[2]   = { (float *) vtcm_seq_alloc(&cur, q_dma_bytes), (float *) vtcm_seq_alloc(&cur, q_dma_bytes) };
    __fp16 *  k_dma[2]   = { (__fp16 *) vtcm_seq_alloc(&cur, kv_dma_bytes), (__fp16 *) vtcm_seq_alloc(&cur, kv_dma_bytes) };
    __fp16 *  v_dma[2]   = { (__fp16 *) vtcm_seq_alloc(&cur, kv_dma_bytes), (__fp16 *) vtcm_seq_alloc(&cur, kv_dma_bytes) };
    __fp16 *  q_tiles[2] = { (__fp16 *) vtcm_seq_alloc(&cur, q_t_bytes), (__fp16 *) vtcm_seq_alloc(&cur, q_t_bytes) };
    __fp16 *  k_tiles[2] = { (__fp16 *) vtcm_seq_alloc(&cur, k_t_bytes), (__fp16 *) vtcm_seq_alloc(&cur, k_t_bytes) };
    __fp16 *  v_tiles[2] = { (__fp16 *) vtcm_seq_alloc(&cur, v_t_bytes), (__fp16 *) vtcm_seq_alloc(&cur, v_t_bytes) };
    __fp16 *  sp_tiles[2]= { (__fp16 *) vtcm_seq_alloc(&cur, sp_t_bytes), (__fp16 *) vtcm_seq_alloc(&cur, sp_t_bytes) };
    __fp16 *  o_tiles[2] = { (__fp16 *) vtcm_seq_alloc(&cur, o_t_bytes), (__fp16 *) vtcm_seq_alloc(&cur, o_t_bytes) };
    float *   o_stage[2] = { (float *) vtcm_seq_alloc(&cur, o_st_bytes), (float *) vtcm_seq_alloc(&cur, o_st_bytes) };
    float *   inv_l[2]   = { (float *) vtcm_seq_alloc(&cur, inv_l_bytes), (float *) vtcm_seq_alloc(&cur, inv_l_bytes) };
    __fp16 *  scales_id  = (__fp16 *) vtcm_seq_alloc(&cur, 256);
    __fp16 *  scales_qk  = (__fp16 *) vtcm_seq_alloc(&cur, 256);

    if ((size_t) (cur - ctx->vtcm_base) > ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    hmx_init_column_scales(scales_id, Q6_V_vsplat_R(0x3c00));
    hmx_init_column_scales(scales_qk, hvx_vec_splat_f16(scale * 1.4426950408889634f));

    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return HTP_STATUS_OK;
    }

    dma_queue * const        dma   = ctx->dma[0];
    struct hmx_queue * const hmx_q = ctx->hmx_queue;
    worker_pool_context_t    wp    = ctx->worker_pool;

    #define SHORT_DMA_PUSH(slot_, h0_, bh_)                                                                           \
        do {                                                                                                          \
            dma_queue_push(dma, dma_make_ptr(q_dma[(slot_)], (const uint8_t *) q->data + (h0_) * q->nb[2]),           \
                           n_q * 64 * sizeof(float), q->nb[2], n_q * 64 * sizeof(float), (bh_));                      \
            dma_queue_push(dma, dma_make_ptr(k_dma[(slot_)], (const uint8_t *) k->data + (h0_) * k->nb[2]),           \
                           Bc * 64 * sizeof(__fp16), k->nb[2], n_kv * 64 * sizeof(__fp16), (bh_));                    \
            dma_queue_push(dma, dma_make_ptr(v_dma[(slot_)], (const uint8_t *) v->data + (h0_) * v->nb[2]),           \
                           Bc * 64 * sizeof(__fp16), v->nb[2], n_kv * 64 * sizeof(__fp16), (bh_));                    \
        } while (0)

    fa_short_qk_job_t qk_jobs[2];
    fa_short_pv_job_t pv_jobs[2];

    for (uint32_t h_base = 0; h_base < n_heads; ) {
        const uint32_t bh0 = hex_smin(bh_max, n_heads - h_base);
        const uint32_t h1  = h_base + bh0;
        const uint32_t bh1 = hex_smin(bh_max, n_heads - h1);

        SHORT_DMA_PUSH(0, h_base, bh0);
        dma_queue_pop(dma);
        dma_queue_pop(dma);
        dma_queue_pop(dma);

        if (bh1 > 0) {
            SHORT_DMA_PUSH(1, h1, bh1);
        }

        // Prep 0
        fa_short_prep_args_t prep0 = { q_dma[0], k_dma[0], v_dma[0], q_tiles[0], k_tiles[0], v_tiles[0],
                                       bh0, n_q, n_kv, n_row_tiles, n_col_tiles, n_t_bc, Bc };
        worker_pool_run_func(wp, fa_short_prep_thread, &prep0, hex_smin(n_threads, bh0));

        // Submit QK 0
        qk_jobs[0] = (fa_short_qk_job_t) { q_tiles[0], k_tiles[0], sp_tiles[0], scales_qk, bh0, n_row_tiles, n_col_tiles, n_t_bc };
        hmx_queue_push(hmx_q, hmx_queue_make_desc(fa_short_qk_worker, &qk_jobs[0]));

        if (bh1 > 0) {
            dma_queue_pop(dma);
            dma_queue_pop(dma);
            dma_queue_pop(dma);
            // Prep 1 overlaps QK 0
            fa_short_prep_args_t prep1 = { q_dma[1], k_dma[1], v_dma[1], q_tiles[1], k_tiles[1], v_tiles[1],
                                           bh1, n_q, n_kv, n_row_tiles, n_col_tiles, n_t_bc, Bc };
            worker_pool_run_func(wp, fa_short_prep_thread, &prep1, hex_smin(n_threads, bh1));
        }

        // Wait QK 0, submit QK 1
        hmx_queue_pop(hmx_q);
        if (bh1 > 0) {
            qk_jobs[1] = (fa_short_qk_job_t) { q_tiles[1], k_tiles[1], sp_tiles[1], scales_qk, bh1, n_row_tiles, n_col_tiles, n_t_bc };
            hmx_queue_push(hmx_q, hmx_queue_make_desc(fa_short_qk_worker, &qk_jobs[1]));
        }

        // Softmax 0 overlaps QK 1
        fa_short_sm_args_t sm0 = { sp_tiles[0], inv_l[0], bh0, n_q, n_kv, n_row_tiles, n_t_bc, Bc };
        worker_pool_run_func(wp, fa_short_sm_thread, &sm0, n_threads);

        if (bh1 > 0) {
            hmx_queue_pop(hmx_q);  // QK 1
        }

        // Submit PV 0
        pv_jobs[0] = (fa_short_pv_job_t) { sp_tiles[0], v_tiles[0], o_tiles[0], scales_id, bh0, n_row_tiles, n_col_tiles, n_t_bc };
        hmx_queue_push(hmx_q, hmx_queue_make_desc(fa_short_pv_worker, &pv_jobs[0]));

        if (bh1 > 0) {
            // Softmax 1 overlaps PV 0
            fa_short_sm_args_t sm1 = { sp_tiles[1], inv_l[1], bh1, n_q, n_kv, n_row_tiles, n_t_bc, Bc };
            worker_pool_run_func(wp, fa_short_sm_thread, &sm1, n_threads);
        }

        // Wait PV 0, submit PV 1
        hmx_queue_pop(hmx_q);
        if (bh1 > 0) {
            pv_jobs[1] = (fa_short_pv_job_t) { sp_tiles[1], v_tiles[1], o_tiles[1], scales_id, bh1, n_row_tiles, n_col_tiles, n_t_bc };
            hmx_queue_push(hmx_q, hmx_queue_make_desc(fa_short_pv_worker, &pv_jobs[1]));
        }

        // O store 0 + DMA O 0 overlaps PV 1
        fa_short_ostore_args_t os0 = { o_tiles[0], inv_l[0], o_stage[0], bh0, n_q, n_row_tiles };
        worker_pool_run_func(wp, fa_short_ostore_thread, &os0, n_threads);
        dma_queue_push(dma, dma_make_ptr((uint8_t *) dst->data + h_base * dst->nb[1], o_stage[0]),
                       dst->nb[2], bh0 * 64 * sizeof(float), bh0 * 64 * sizeof(float), n_q);

        if (bh1 > 0) {
            hmx_queue_pop(hmx_q);  // PV 1
            fa_short_ostore_args_t os1 = { o_tiles[1], inv_l[1], o_stage[1], bh1, n_q, n_row_tiles };
            worker_pool_run_func(wp, fa_short_ostore_thread, &os1, n_threads);
            dma_queue_push(dma, dma_make_ptr((uint8_t *) dst->data + h1 * dst->nb[1], o_stage[1]),
                           dst->nb[2], bh1 * 64 * sizeof(float), bh1 * 64 * sizeof(float), n_q);
            dma_queue_pop(dma);
        }
        dma_queue_pop(dma);

        h_base += bh0 + bh1;
    }
    #undef SHORT_DMA_PUSH

    octx->dst_dma_written = true;
    return HTP_STATUS_OK;
}

int hmx_flash_attn_ext(struct htp_ops_context * octx) {
    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * mask = (octx->src[3] && octx->src[3]->data) ? octx->src[3] : NULL;
    const struct htp_tensor * dst  = octx->dst;

    struct htp_context * const ctx = octx->ctx;

    // no sinks here: the HVX flash attention applies them
    if (!ctx->hmx_enabled || octx->src[4]) {
        return HTP_STATUS_NO_SUPPORT;
    }

    // Dimensions
    const uint32_t neq0 = q->ne[0];  // head_dim (DK)
    const uint32_t neq1 = q->ne[1];  // n_tokens
    const uint32_t neq2 = q->ne[2];  // n_heads
    const uint32_t neq3 = q->ne[3];  // n_seqs

    const uint32_t nek0 = k->ne[0];  // head_dim
    const uint32_t nek1 = k->ne[1];  // kv_len

    const uint32_t nev0 = v->ne[0];  // head_dim (DV)

    // HMX tiles the head dims in units of 32. Other head dims (72) are zero-padded to a multiple of 32 in VTCM:
    // zero Q/K columns add nothing to QK^T, and zero V columns only add O columns that the O store drops.
    const uint32_t DK = neq0 % 32 ? hex_round_up(neq0, 32) : neq0;
    const uint32_t DV = nev0 % 32 ? hex_round_up(nev0, 32) : nev0;

    // GQA factor
    const uint32_t n_kv_heads = k->ne[2];
    const uint32_t G          = neq2 / n_kv_heads;

    // padded rows need one Q head per DMA row (untransposed Q, G == 1) and the F32 O store
    if ((DK != neq0 || DV != nev0) && (G != 1 || q->nb[1] < q->nb[2] || dst->type != HTP_TYPE_F32)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    // Extract op parameters (mutable during softcap adjustment, then stored as const in factx)
    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale, (float *) octx->op_params + 0, sizeof(float));
    memcpy(&max_bias, (float *) octx->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) octx->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    // The FP16 exp2 softmax: with HMX_FA_USE_EXP2_HF, and for unmasked attention (the vision and audio encoders,
    // the DiT). The masked LLM attention keeps the F32 exp.
#ifdef HMX_FA_USE_EXP2_HF
    const bool exp2_hf = true;
#else
    const bool exp2_hf = mask == NULL && max_bias == 0.0f && logit_softcap == 0.0f;
#endif

    // Thread count for multi-thread HVX phases
    const uint32_t n_threads = octx->n_threads;

    // Compute dynamic block sizes (GQA-aware, accounting for per-thread row bufs)
    size_t       Br, Bc;
    const size_t vtcm_budget = ctx->vtcm_size;
    // unmasked attention with a padded head dim (the vision encoder): fewer, larger KV blocks and two S buffers (the
    // pipeline runs QK(b+1) during softmax(b)); the masked LLM attention and the other encoders keep theirs
    const bool vpm_blocks = mask == NULL && DK != neq0;
    // a short unmasked KV (the DiT, 352): the pipeline blocks would be shorter than 128 rows, and their per-block cost
    // is larger than the overlap; one block
    const bool one_block = mask == NULL && nek1 < FA_MIN_KV_BLOCKS * 128;
    if (one_block && exp2_hf && max_bias == 0.0f && logit_softcap == 0.0f && G == 1 && neq3 == 1 && n_kv_heads >= 2 &&
        DK == 64 && DV == 64 && neq0 == 64 && nev0 == 64 && neq1 <= 64 && nek1 <= 384 &&
        q->type == HTP_TYPE_F32 && dst->type == HTP_TYPE_F32 &&
        q->nb[1] == 64 * sizeof(float) && q->nb[2] >= neq1 * 64 * sizeof(float) &&
        k->nb[1] == 64 * sizeof(__fp16) && k->nb[2] >= nek1 * 64 * sizeof(__fp16) &&
        v->nb[1] == 64 * sizeof(__fp16) && v->nb[2] >= nek1 * 64 * sizeof(__fp16) &&
        dst->nb[1] == 64 * sizeof(float)) {
        return hmx_fa_short_unmasked(octx, scale);
    }
    if (hmx_fa_find_chunk_size(&Br, &Bc, G, DK, DV, neq1, nek1, vtcm_budget, n_threads,
                               q->type == HTP_TYPE_F32 ? sizeof(float) : sizeof(__fp16), vpm_blocks, one_block) != 0) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const size_t g_br = hex_align_up(G * Br, HMX_FP16_TILE_N_ROWS);

    // the KV blocks in which every column is masked add exactly zero: skip them; the other blocks keep their width
    if (mask && (mask->flags & HTP_TENSOR_COMPUTE)) {
        hex_l2flush((void *) mask->data, mask->size);
    }
    const uint32_t n_kv         = nek1;
    const uint32_t kv_attended  = mask && nek1 % 64 == 0 ? hmx_fa_mask_kv_len(mask, neq1, nek1) : nek1;
    const uint32_t n_kv_blocks  = (kv_attended + Bc - 1) / Bc;
    const bool     use_pipeline = (n_kv_blocks >= FA_MIN_KV_BLOCKS && n_threads >= 2);

    FARF(HIGH, "hmx-fa: neq1=%u nek1=%u DK=%u DV=%u G=%u Br=%zu Bc=%zu g_br=%zu n_kv_blocks=%u pipeline=%d vtcm=%zu",
         neq1, nek1, DK, DV, G, Br, Bc, g_br, n_kv_blocks, use_pipeline, vtcm_budget);

    // ======== Build context ========
    struct hmx_fa_context factx;
    memset(&factx, 0, sizeof(factx));
    factx.octx           = octx;
    factx.n_threads      = n_threads;
    factx.DK             = DK;
    factx.DV             = DV;
    factx.DV_src         = nev0;
    factx.n_kv           = n_kv;
    factx.n_kv_heads     = n_kv_heads;
    factx.n_heads        = neq2;
    factx.G              = G;
    factx.neq1           = neq1;
    factx.Br             = (uint32_t) Br;
    factx.Bc             = (uint32_t) Bc;
    factx.g_br           = (uint32_t) g_br;
    factx.n_kv_blocks    = n_kv_blocks;
    factx.is_q_fp32      = (q->type == HTP_TYPE_F32);
    factx.is_dst_fp32    = (dst->type == HTP_TYPE_F32);
    factx.use_pipeline   = use_pipeline;
    factx.mask_broadcast = (mask != NULL && mask->ne[2] == 1);

    factx.exp2_hf = exp2_hf;
    // the softmax of fa_softmax_thread_exp2 (see fa_phase_softmax_and_build_d)
    const bool sm_exp2_rows = factx.exp2_hf && !mask && max_bias == 0.0f && logit_softcap == 0.0f;

    // Pre-bake log2(e) into qk_scale so HMX-produced S tiles are in log2(e)-scaled
    // space.  Then exp2(S - m) in the softmax equals base-e exp((S - m) / log2(e)),
    // preserving ggml's base-e softmax semantics.  Matches htp-ops-lib flash_attn.c.
    //
    // When softcap is active we cannot pre-bake log2(e) here — it would land inside
    // the tanh argument and shift the softcap knee from x≈c to x≈c/log2(e), giving
    // numerically wrong softcapped values.  Instead fold log2(e) into the post-tanh
    // multiplier (see softcap block: v_cap absorbs log2(e)).
    if (factx.exp2_hf && logit_softcap == 0.0f) {
        scale *= 1.44269504f;  // log2(e)
    }

    factx.scale         = scale;
    factx.max_bias      = max_bias;
    factx.logit_softcap = logit_softcap;

    factx.n_head_log2 = 1u << (uint32_t) floor(log2(neq2));
    factx.m0          = powf(2.0f, -(max_bias) / factx.n_head_log2);
    factx.m1          = powf(2.0f, -(max_bias / 2.0f) / factx.n_head_log2);

    // ======== VTCM allocation (GQA-aware) ========
    const size_t size_k_row        = nek0 * sizeof(__fp16);  // bytes per K/V row in DDR
    const size_t size_v_row        = nev0 * sizeof(__fp16);
    const size_t size_k_row_padded = hex_round_up(DK * sizeof(__fp16), 128);
    const size_t size_v_row_padded = hex_round_up(DV * sizeof(__fp16), 128);

    const size_t q_tile_bytes  = hex_align_up(g_br * DK * sizeof(__fp16), 4096);
    const size_t o_tile_bytes  = hex_align_up(g_br * DV * sizeof(__fp16), 4096);
    const size_t k_dma_bytes   = hex_align_up(Bc * size_k_row_padded, 4096);
    const size_t v_dma_bytes   = hex_align_up(Bc * size_v_row_padded, 4096);
    const size_t k_tile_bytes  = hex_align_up(Bc * DK * sizeof(__fp16), 4096);
    const size_t v_tile_bytes  = hex_align_up(Bc * DV * sizeof(__fp16), 4096);
    const size_t s_tile_bytes  = hex_align_up(g_br * Bc * sizeof(__fp16), 4096);
    const size_t d_tile_bytes  = hex_align_up(g_br * HMX_FP16_TILE_N_COLS * sizeof(__fp16), 4096);
    const size_t col_vec_bytes = hex_align_up(g_br * sizeof(__fp16), 256);
    const size_t row_vec_bytes = hex_align_up(Bc * sizeof(__fp16), 256);
    const size_t m_line_bytes  = hex_align_up(Bc * sizeof(__fp16), 128);
    const size_t m_buf_bytes   = hex_align_up(Br * m_line_bytes, 4096);
    const size_t slopes_bytes  = hex_align_up(g_br * sizeof(__fp16), 128);
    const size_t q_dma_bytes   = hex_align_up(g_br * DK * (factx.is_q_fp32 ? sizeof(float) : sizeof(__fp16)), 4096);

    uint8_t * vtcm_cur = ctx->vtcm_base;

    factx.vtcm_q_tiles        = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, q_tile_bytes);
    factx.vtcm_o_tiles[0]     = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, o_tile_bytes);
    factx.vtcm_o_tiles[1]     = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, o_tile_bytes);
    factx.vtcm_k_fp16[0]      = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, k_dma_bytes);
    factx.vtcm_k_fp16[1]      = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, k_dma_bytes);
    factx.vtcm_v_fp16[0]      = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, v_dma_bytes);
    factx.vtcm_v_fp16[1]      = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, v_dma_bytes);
    __fp16 * k_tile_buf[2], * v_tile_buf[3], * p_tile_buf[2], * d_tile_buf[2];  // for the pipeline
    k_tile_buf[0]             = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, k_tile_bytes);
    k_tile_buf[1]             = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, k_tile_bytes);
    v_tile_buf[0]             = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, v_tile_bytes);
    v_tile_buf[1]             = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, v_tile_bytes);
    v_tile_buf[2]             = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, v_tile_bytes);
    factx.vtcm_k_tiles        = k_tile_buf[0];
    factx.vtcm_v_tiles        = v_tile_buf[0];
    __fp16 * s_tile_buf[2];
    s_tile_buf[0]             = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, s_tile_bytes);
    s_tile_buf[1]             = vpm_blocks ? (__fp16 *) vtcm_seq_alloc(&vtcm_cur, s_tile_bytes) : s_tile_buf[0];
    factx.vtcm_s_tiles        = s_tile_buf[0];
    p_tile_buf[0]             = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, s_tile_bytes);
    p_tile_buf[1]             = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, s_tile_bytes);
    factx.vtcm_p_tiles        = p_tile_buf[0];
    d_tile_buf[0]             = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, d_tile_bytes);
    d_tile_buf[1]             = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, d_tile_bytes);
    factx.vtcm_d_tiles        = d_tile_buf[0];
    factx.vtcm_m_vec          = (HVX_Vector *) vtcm_seq_alloc(&vtcm_cur, col_vec_bytes);
    factx.vtcm_l_vec          = (HVX_Vector *) vtcm_seq_alloc(&vtcm_cur, col_vec_bytes);
    factx.vtcm_s_rowmax       = (HVX_Vector *) vtcm_seq_alloc(&vtcm_cur, col_vec_bytes);
    factx.vtcm_p_rowsum       = (HVX_Vector *) vtcm_seq_alloc(&vtcm_cur, col_vec_bytes);
    factx.vtcm_row_bufs       = (HVX_Vector *) vtcm_seq_alloc(&vtcm_cur, row_vec_bytes * 2 * n_threads);
    factx.row_buf_stride      = row_vec_bytes / sizeof(HVX_Vector);
    factx.vtcm_hmx_scales_id  = vtcm_seq_alloc(&vtcm_cur, 256);
    factx.vtcm_hmx_scales_qk  = vtcm_seq_alloc(&vtcm_cur, 256);
    factx.vtcm_mask_buf       = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, m_buf_bytes);
    factx.mask_buf_row_stride = m_line_bytes / sizeof(__fp16);
    factx.vtcm_slopes         = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, slopes_bytes);
    __fp16 * vtcm_q_dma_buf[2];
    vtcm_q_dma_buf[0]         = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, q_dma_bytes);
    vtcm_q_dma_buf[1]         = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, q_dma_bytes);

    if ((size_t) (vtcm_cur - ctx->vtcm_base) > ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    // the Q and K/V DMAs fill only the first neq0 / nev0 columns of each row: the padding stays zero
    if (DK != neq0 || DV != nev0) {
        hvx_splat_u8_a(vtcm_q_dma_buf[0], 0, q_dma_bytes);
        hvx_splat_u8_a(vtcm_q_dma_buf[1], 0, q_dma_bytes);
        hvx_splat_u8_a(factx.vtcm_k_fp16[0], 0, k_dma_bytes);
        hvx_splat_u8_a(factx.vtcm_k_fp16[1], 0, k_dma_bytes);
        hvx_splat_u8_a(factx.vtcm_v_fp16[0], 0, v_dma_bytes);
        hvx_splat_u8_a(factx.vtcm_v_fp16[1], 0, v_dma_bytes);
    }

    // ======== Initialize HMX output scales ========
    // Identity scale (1.0) for O updates and normalization
    hmx_init_column_scales(factx.vtcm_hmx_scales_id, Q6_V_vsplat_R(0x3c00)); // 1.0

    // QK scale embedded in HMX output
    hmx_init_column_scales(factx.vtcm_hmx_scales_qk, hvx_vec_splat_f16(factx.scale));

    // ======== Skip compute if profiling ========
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return HTP_STATUS_OK;
    }

    // Profiling timers
    TIMER_DEFINE(total);
    TIMER_DEFINE(q_load);
    TIMER_DEFINE(kv_dma);
    TIMER_DEFINE(k_interleave);
    TIMER_DEFINE(v_interleave);
    TIMER_DEFINE(qk_dot);
    TIMER_DEFINE(softmax);
    TIMER_DEFINE(o_update);
    TIMER_DEFINE(o_norm);
    TIMER_DEFINE(o_store);

    TIMER_START(total);

    // ======== DMA setup ========
    dma_queue * const dma = ctx->dma[0];

    // Padded row sizes for DMA (defined in outer scope)

    const size_t n_row_tiles_g_br = g_br / HMX_FP16_TILE_N_ROWS;
    const size_t n_tiles_per_bc   = Bc / HMX_FP16_TILE_N_COLS;

    // Q/O element size for Q load and O store
    const size_t qo_element_size = factx.is_q_fp32 ? sizeof(float) : sizeof(__fp16);

    // Q DMA: one 2D transfer per Q block into vtcm_q_dma.  Untransposed Q (the G heads of a token
    // are contiguous): n_q_rows rows of G * DK elements.  Transposed Q (the tokens of a head are
    // contiguous): G rows of n_q_rows * DK elements.
    const bool   q_transposed             = q->nb[1] < q->nb[2];
    const size_t q_src_stride             = q_transposed ? q->nb[2] : q->nb[1];
    const size_t q_row_bytes_untransposed = G * DK * qo_element_size;
    const size_t q_copy_bytes_untransposed = G * neq0 * qo_element_size;  // bytes per row in DDR
    const size_t q_row_bytes_trans_factor = DK * qo_element_size;

    // The Q DMA of the next Q block is pushed when the KV loop of the current one is done (the DMA queue is
    // empty then) and popped at the start of the next block, so it overlaps the O normalization and store.
    #define Q_DMA_PUSH(buf_, ib3_, kv_head_, q_start_)                                                                \
        do {                                                                                                     \
            const uint32_t  _nq = hex_smin(Br, neq1 - (q_start_));                                               \
            const uint8_t * _qp = (const uint8_t *) q->data + (q_start_) * q->nb[1] + ((kv_head_) * G) * q->nb[2] + \
                                  (ib3_) * q->nb[3];                                                             \
            const size_t _rb = q_transposed ? _nq * q_row_bytes_trans_factor : q_row_bytes_untransposed;          \
            const size_t _cb = q_transposed ? _rb : q_copy_bytes_untransposed;                                   \
            dma_queue_push(dma, dma_make_ptr((buf_), _qp), _rb, hex_smax(q_src_stride, _cb), _cb,               \
                           q_transposed ? G : _nq);                                                             \
        } while (0)

    size_t q_buf          = 0;
    bool   o_dma_pending  = false;
    bool   kv0_prefetched = false;
    bool   kv1_prefetched = false;  // the pipeline: K/V block 1 too, before the O DMA
    bool   next_started   = false;  // the pipeline: Q and K/V block 0 of this Q block are in their tiles
    bool              o_deferred = false;  // the pipeline: the O store of the previous Q block is still to do
    fa_o_store_args_t o_def;
    dma_ptr           o_def_dma;
    uint32_t          o_def_rows = 0;
    Q_DMA_PUSH(vtcm_q_dma_buf[0], 0, 0, 0);

    // ======== HMX lock strategy ========
    // Pipeline: queue thread auto-acquires HMX lock on first push; released by suspend.
    // Fallback: main thread holds the lock (original behavior).
    if (!factx.use_pipeline) {
        hmx_queue_suspend(ctx->hmx_queue);
        HAP_compute_res_hmx_lock(ctx->vtcm_rctx);
    }

    // ======== Reusable job descriptors for pipeline ========
    hmx_fa_qk_job_t       qk_job;
    hmx_fa_o_update_job_t ou_job;
    hmx_fa_o_norm_job_t   on_job;

    // ======== Main loop: per batch, per KV head, per Q block ========
    for (uint32_t ib3 = 0; ib3 < neq3; ++ib3) {
        for (uint32_t kv_head = 0; kv_head < n_kv_heads; ++kv_head) {
            const uint32_t ik2 = kv_head;
            const uint32_t ik3 = ib3 / (neq3 / k->ne[3]);
            const uint32_t iv2 = kv_head;
            const uint32_t iv3 = ib3 / (neq3 / v->ne[3]);

            for (uint32_t q_start = 0; q_start < neq1; q_start += Br) {
                const uint32_t n_q_rows    = hex_smin(Br, neq1 - q_start);
                const size_t   n_rows_g    = n_q_rows * G;
                const size_t   g_br_actual = hex_align_up(n_rows_g, HMX_FP16_TILE_N_ROWS);
                const size_t   n_row_tiles = g_br_actual / HMX_FP16_TILE_N_ROWS;

                // ---- Load Q block [g_br, D] -> tiles, interleaving G heads ----
                // the next Q block
                uint32_t nq = q_start + Br, nh = kv_head, nb = ib3;
                if (nq >= neq1) {
                    nq = 0;
                    if (++nh >= n_kv_heads) {
                        nh = 0;
                        ++nb;
                    }
                }

                TIMER_START(q_load);
                if (!next_started) {  // else the pipeline did it in the O normalization of the previous Q block
                    dma_queue_pop(dma);  // blocks until Q is loaded (pushed by the previous Q block)
                    factx.vtcm_q_dma = vtcm_q_dma_buf[q_buf];
                    if (n_rows_g % HMX_FP16_TILE_N_ROWS) {  // padding rows of the last row tile
                        hvx_splat_u8_a(factx.vtcm_q_tiles + (n_rows_g / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ROWS * DK, 0,
                                       HMX_FP16_TILE_N_ROWS * DK * sizeof(__fp16));
                    }
                    if (!factx.use_pipeline) {  // the pipeline converts Q together with the K/V interleave of block 0
                        fa_phase_q_load(&factx, q, q_start, kv_head, ib3, n_rows_g);
                    }
                }
                TIMER_STOP(q_load);

                // ---- Initialize per-block state ----
                hvx_splat_u8_a(factx.vtcm_l_vec,   0,      col_vec_bytes);
                if (sm_exp2_rows) {
                    // the exp2 softmax threads store whole row pairs of D: only the padding row pairs need zeros
                    const size_t r_pad = hex_align_up(n_rows_g, 2);
                    const size_t off   = (r_pad / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ELMS + (r_pad % HMX_FP16_TILE_N_ROWS) / 2 * 64;
                    const size_t bytes = (n_row_tiles * HMX_FP16_TILE_N_ROWS - r_pad) / 2 * sizeof(HVX_Vector);
                    if (bytes) {
                        hvx_splat_u8_a(d_tile_buf[0] + off, 0, bytes);
                        hvx_splat_u8_a(d_tile_buf[1] + off, 0, bytes);
                    }
                } else {
                    hvx_splat_u8_a(d_tile_buf[0], 0, n_row_tiles * HMX_FP16_TILE_SIZE);
                    hvx_splat_u8_a(d_tile_buf[1], 0, n_row_tiles * HMX_FP16_TILE_SIZE);
                }
                hvx_splat_u16_a(factx.vtcm_m_vec,  0xfbff, col_vec_bytes/2);

                __fp16 * o_tile_prev = factx.vtcm_o_tiles[0];
                __fp16 * o_tile_curr = factx.vtcm_o_tiles[1];
                if (!factx.use_pipeline) {  // the pipeline's first O update has no D @ O_prev term
                    hvx_splat_u8_a(o_tile_prev, 0, o_tile_bytes);
                }

                // ---- KV block loop with DMA double-buffering ----
                size_t buf_idx = 0;

                // Prefetch first KV block (the pipeline pushed it already during the last block of the previous Q block)
                if (factx.n_kv_blocks > 0 && !kv0_prefetched) {
                    const uint32_t kv_rows0 = hex_smin(Bc, n_kv);

                    const uint8_t * k_src = (const uint8_t *) k->data + ik2 * k->nb[2] + ik3 * k->nb[3];
                    dma_queue_push(dma, dma_make_ptr(factx.vtcm_k_fp16[0], k_src), size_k_row_padded, k->nb[1],
                                   size_k_row, kv_rows0);

                    const uint8_t * v_src = (const uint8_t *) v->data + iv2 * v->nb[2] + iv3 * v->nb[3];
                    dma_queue_push(dma, dma_make_ptr(factx.vtcm_v_fp16[0], v_src), size_v_row_padded, v->nb[1],
                                   size_v_row, kv_rows0);
                }
                if (o_dma_pending && !kv0_prefetched) {
                    dma_queue_pop(dma);  // O of the previous Q block
                    o_dma_pending = false;
                }
                kv0_prefetched = false;

                // Mask DMA: single 2D transfer of n_q_rows unique mask rows into VTCM buffer.
                // Only when mask is head-broadcast (ne[2]==1); otherwise softmax reads DDR directly.
                #define MASK_DMA_PUSH(kv_start_val, kv_rows_val, has_mask_dma_var)                                             \
                    do {                                                                                                       \
                        has_mask_dma_var = false;                                                                              \
                        if (mask && factx.mask_broadcast) {                                                                    \
                            const uint32_t  _im3 = ib3 % mask->ne[3];                                                          \
                            const uint8_t * _ms  = (const uint8_t *) mask->data + q_start * mask->nb[1] + _im3 * mask->nb[3] + \
                                                  (kv_start_val) * sizeof(__fp16);                                             \
                            dma_queue_push(dma, dma_make_ptr(factx.vtcm_mask_buf, _ms), m_line_bytes, mask->nb[1],             \
                                           (kv_rows_val) * sizeof(__fp16), n_q_rows);                                          \
                            has_mask_dma_var = true;                                                                           \
                        }                                                                                                      \
                    } while (0)

                // Prefetch the Q block that comes next, after the mask DMA of the last KV block (the DMA queue is
                // empty then), so it overlaps the last softmax, the O normalization and the O store.
                #define Q_DMA_PREFETCH_NEXT(kv_blk_val)                                \
                    do {                                                               \
                        if ((kv_blk_val) + 1 == factx.n_kv_blocks) {                   \
                            uint32_t _pq = q_start + Br, _ph = kv_head, _pb = ib3;     \
                            if (_pq >= neq1) {                                         \
                                _pq = 0;                                               \
                                if (++_ph >= n_kv_heads) {                             \
                                    _ph = 0;                                           \
                                    ++_pb;                                             \
                                }                                                      \
                            }                                                          \
                            q_buf = 1 - q_buf;                                         \
                            if (_pb < neq3) {                                          \
                                Q_DMA_PUSH(vtcm_q_dma_buf[q_buf], _pb, _ph, _pq);      \
                            }                                                          \
                        }                                                              \
                    } while (0)

                #define MASK_DMA_POP(has_mask_dma_var) \
                    do {                               \
                        if (has_mask_dma_var) {        \
                            dma_queue_pop(dma);        \
                        }                              \
                    } while (0)

                #define DMA_PREFETCH_KV(blk_val)                                                                                          \
                    do {                                                                                                                  \
                        if ((blk_val) < factx.n_kv_blocks) {                                                                              \
                            const uint32_t  _ns = (blk_val) * Bc;                                                                         \
                            const uint32_t  _nr = hex_smin(Bc, n_kv - _ns);                                                               \
                            size_t          _nb = 1 - buf_idx;                                                                            \
                            const uint8_t * _ks = (const uint8_t *) k->data + _ns * k->nb[1] + ik2 * k->nb[2] + ik3 * k->nb[3];           \
                            dma_queue_push(dma, dma_make_ptr(factx.vtcm_k_fp16[_nb], _ks), size_k_row_padded, k->nb[1], size_k_row, _nr); \
                            const uint8_t * _vs = (const uint8_t *) v->data + _ns * v->nb[1] + iv2 * v->nb[2] + iv3 * v->nb[3];           \
                            dma_queue_push(dma, dma_make_ptr(factx.vtcm_v_fp16[_nb], _vs), size_v_row_padded, v->nb[1], size_v_row, _nr); \
                        }                                                                                                                 \
                    } while (0)

                const size_t k_src_stride = size_k_row_padded / sizeof(__fp16);
                const size_t v_src_stride = size_v_row_padded / sizeof(__fp16);

                if (factx.use_pipeline) {
                    // ==================================================================
                    // Pipeline path: HVX phases ‖ HMX queue worker
                    // ==================================================================
                    // Software pipeline over the KV blocks, with two buffers for the K tiles, S, P and D and three for
                    // the V tiles (O_update(b-1) reads V(b-1) while V(b+1) is interleaved):
                    //   HMX: O_update(b-1), QK(b+1)   HVX: K/V interleave of b+1, then softmax(b) + build_D(b)
                    // QK(b+1) is pushed when its K tiles are ready and runs during softmax(b), like O_update(b-1).
                    // DMA order: K/V(b+1), mask(b), K/V(b+2).
                    struct hmx_queue * hmx_q = ctx->hmx_queue;

                    #define KV_ROWS(blk_val) hex_smin(Bc, n_kv - (blk_val) * Bc)

                    // block 0: pop its K/V, push block 1's (unless the previous Q block pushed it), interleave block 0.
                    // The O DMA of the previous Q block (pushed after K/V 0 and 1) runs until after QK(0): it is
                    // popped before anything pushed after it (the mask DMA of block 0, K/V 2).
                    buf_idx            = 0;
                    factx.vtcm_k_tiles = k_tile_buf[0];
                    factx.vtcm_v_tiles = v_tile_buf[0];
                    if (!next_started) {
                        TIMER_START(kv_dma);
                        dma_queue_pop(dma);  // K
                        dma_queue_pop(dma);  // V
                        TIMER_STOP(kv_dma);
                        if (!kv1_prefetched) {
                            DMA_PREFETCH_KV(1);
                        }
                        TIMER_START(k_interleave);
                        fa_phase_q_kv_interleave(&factx, q, q_start, kv_head, ib3, n_rows_g, KV_ROWS(0), k_src_stride,
                                                 v_src_stride, n_tiles_per_bc);
                        TIMER_STOP(k_interleave);
                        if (kv1_prefetched) {
                            dma_queue_pop(dma);  // K of block 1, before the O DMA in the queue
                            dma_queue_pop(dma);  // V
                        }
                    }
                    next_started = false;

                    #define QK_PUSH(blk_val)                                                                   \
                        do {                                                                                   \
                            qk_job.q_tiles        = factx.vtcm_q_tiles;                                        \
                            qk_job.k_tiles        = k_tile_buf[(blk_val) % 2];                                 \
                            qk_job.s_tiles        = s_tile_buf[(blk_val) % 2];                                 \
                            qk_job.n_row_tiles    = n_row_tiles;                                               \
                            qk_job.n_col_tiles    = hmx_ceil_div(KV_ROWS(blk_val), HMX_FP16_TILE_N_COLS);      \
                            qk_job.n_dot_tiles    = DK / 32;                                                   \
                            qk_job.n_tiles_per_bc = n_tiles_per_bc;                                            \
                            qk_job.hmx_scales     = factx.vtcm_hmx_scales_qk;                                  \
                            hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job));         \
                        } while (0)

                    // with one S buffer QK(b) is pushed in block b and runs during the K/V interleave of b+1
                    const bool qk_ahead = vpm_blocks;
                    if (qk_ahead) {
                        QK_PUSH(0);
                    }

                    for (uint32_t kv_blk = 0; kv_blk < factx.n_kv_blocks; ++kv_blk) {
                        const uint32_t kv_start    = kv_blk * Bc;
                        const uint32_t kv_rows     = KV_ROWS(kv_blk);
                        const size_t   n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
                        const size_t   cur         = kv_blk % 2;

                        // O of the previous Q block (staged in P buffer 1, which softmax(1) writes): before the first
                        // pop of a later DMA, the K/V of block 2 in block 1
                        if (o_dma_pending && kv_blk > 0) {
                            dma_queue_pop(dma);
                            o_dma_pending = false;
                        }

                        bool has_mask_dma = false;
                        MASK_DMA_PUSH(kv_start, kv_rows, has_mask_dma);

                        // HMX: QK(b) (unless queued already), O_update(b-1)
                        TIMER_START(qk_dot);
                        if (!qk_ahead) {
                            QK_PUSH(kv_blk);
                        }
                        if (kv_blk > 0) {
                            ou_job.o_curr           = o_tile_curr;
                            ou_job.o_prev           = kv_blk > 1 ? o_tile_prev : NULL;
                            ou_job.p_tiles          = p_tile_buf[1 - cur];
                            ou_job.v_tiles          = v_tile_buf[(kv_blk - 1) % 3];
                            ou_job.d_tiles          = d_tile_buf[1 - cur];
                            ou_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                            ou_job.n_row_tiles      = n_row_tiles;
                            ou_job.n_col_tiles      = hmx_ceil_div(KV_ROWS(kv_blk - 1), HMX_FP16_TILE_N_COLS);
                            ou_job.n_row_tiles_g_br = n_row_tiles_g_br;
                            ou_job.n_tiles_per_bc   = n_tiles_per_bc;
                            ou_job.DV               = DV;
                            hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job));
                        }

                        // HVX: interleave block b+1 into the other tile buffers
                        if (kv_blk + 1 < factx.n_kv_blocks) {
                            TIMER_START(kv_dma);
                            if (kv_blk > 0 || !kv1_prefetched) {  // else popped before the O DMA
                                dma_queue_pop(dma);  // K
                                dma_queue_pop(dma);  // V
                            }
                            TIMER_STOP(kv_dma);
                            buf_idx = 1 - cur;   // DMA buffer of block b+1; block b+2 goes to the other one
                            factx.vtcm_k_tiles = k_tile_buf[1 - cur];
                            factx.vtcm_v_tiles = v_tile_buf[(kv_blk + 1) % 3];
                            TIMER_START(k_interleave);
                            if (o_deferred) {
                                // with the O store of the previous Q block (its O DMA goes before K/V(b+2))
                                fa_kv_o_args_t kvo = { { { &factx, KV_ROWS(kv_blk + 1), k_src_stride, 1 - cur },
                                                         { &factx, KV_ROWS(kv_blk + 1), v_src_stride, 1 - cur, n_tiles_per_bc } },
                                                       o_def };
                                worker_pool_run_func(ctx->worker_pool, fa_kv_o_thread, &kvo, factx.n_threads);
                                dma_queue_push(dma, o_def_dma, dst->nb[2], hex_round_up(factx.DV_src * sizeof(float), 128),
                                               factx.DV_src * sizeof(float), o_def_rows);
                                o_dma_pending = true;
                                o_deferred    = false;
                                DMA_PREFETCH_KV(kv_blk + 2);
                            } else {
                                DMA_PREFETCH_KV(kv_blk + 2);
                                fa_phase_kv_interleave(&factx, KV_ROWS(kv_blk + 1), k_src_stride, v_src_stride, 1 - cur,
                                                       n_tiles_per_bc);
                            }
                            TIMER_STOP(k_interleave);
                        }

                        hmx_queue_pop(hmx_q);  // QK(b)
                        TIMER_STOP(qk_dot);
                        if (qk_ahead && kv_blk + 1 < factx.n_kv_blocks) {
                            QK_PUSH(kv_blk + 1);  // into the other S buffer: runs during softmax(b)
                        }
                        if (o_dma_pending && has_mask_dma) {  // the mask DMA of block 0 was pushed after O
                            dma_queue_pop(dma);  // O of the previous Q block
                            o_dma_pending = false;
                        }

                        MASK_DMA_POP(has_mask_dma);
                        Q_DMA_PREFETCH_NEXT(kv_blk);
                        // and K/V blocks 0 and 1 of the next Q block (both K/V DMA buffers are free in the last block)
                        kv1_prefetched = false;
                        if (kv_blk + 1 == factx.n_kv_blocks) {
                            if (nb < neq3) {
                                const uint32_t  r0  = hex_smin(Bc, n_kv);
                                const uint8_t * ks  = (const uint8_t *) k->data + nh * k->nb[2] + (nb / (neq3 / k->ne[3])) * k->nb[3];
                                const uint8_t * vs  = (const uint8_t *) v->data + nh * v->nb[2] + (nb / (neq3 / v->ne[3])) * v->nb[3];
                                dma_queue_push(dma, dma_make_ptr(factx.vtcm_k_fp16[0], ks), size_k_row_padded, k->nb[1], size_k_row, r0);
                                dma_queue_push(dma, dma_make_ptr(factx.vtcm_v_fp16[0], vs), size_v_row_padded, v->nb[1], size_v_row, r0);
                                kv0_prefetched = true;
                                const uint32_t r1 = hex_smin(Bc, n_kv - Bc);
                                dma_queue_push(dma, dma_make_ptr(factx.vtcm_k_fp16[1], ks + Bc * k->nb[1]), size_k_row_padded, k->nb[1], size_k_row, r1);
                                dma_queue_push(dma, dma_make_ptr(factx.vtcm_v_fp16[1], vs + Bc * v->nb[1]), size_v_row_padded, v->nb[1], size_v_row, r1);
                                kv1_prefetched = true;
                            }
                        }

                        // HVX: softmax(b) from S[b] into P[b], build_D(b) into D[b]
                        factx.vtcm_s_tiles = s_tile_buf[cur];
                        factx.vtcm_p_tiles = p_tile_buf[cur];
                        factx.vtcm_d_tiles = d_tile_buf[cur];

                        fa_softmax_args_t sargs;
                        memset(&sargs, 0, sizeof(sargs));
                        sargs.factx                = &factx;
                        sargs.kv_rows              = kv_rows;
                        sargs.n_rows_g             = n_rows_g;
                        sargs.n_col_tiles          = n_col_tiles;
                        sargs.n_tiles_per_bc       = n_tiles_per_bc;
                        sargs.n_row_tiles          = n_row_tiles;
                        sargs.n_row_tiles_g_br     = n_row_tiles_g_br;
                        sargs.Bc                   = Bc;
                        sargs.G                    = G;
                        sargs.kv_head              = kv_head;
                        sargs.kv_start             = kv_start;
                        sargs.q_start              = q_start;
                        sargs.ib3                  = ib3;
                        sargs.has_alibi            = (factx.max_bias != 0.0f);
                        sargs.mask                 = mask;
                        sargs.mask_vtcm            = has_mask_dma ? (const __fp16 *) factx.vtcm_mask_buf : NULL;
                        sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                        sargs.slopes               = factx.vtcm_slopes;
                        fa_compute_slopes(&sargs, &factx, kv_head, n_rows_g);

                        TIMER_START(softmax);
                        fa_phase_softmax_and_build_d(&factx, &sargs, n_row_tiles, n_row_tiles_g_br);
                        TIMER_STOP(softmax);

                        if (kv_blk > 0) {
                            hmx_queue_pop(hmx_q);  // O_update(b-1)
                            hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                        }
                    }  // end KV block loop (pipeline)

                    // Epilogue: O_update for the last block
                    {
                        const uint32_t last_blk = factx.n_kv_blocks - 1;
                        ou_job.o_curr           = o_tile_curr;
                        ou_job.o_prev           = last_blk ? o_tile_prev : NULL;
                        ou_job.p_tiles          = p_tile_buf[last_blk % 2];
                        ou_job.v_tiles          = v_tile_buf[last_blk % 3];
                        ou_job.d_tiles          = d_tile_buf[last_blk % 2];
                        ou_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                        ou_job.n_row_tiles      = n_row_tiles;
                        ou_job.n_col_tiles      = hmx_ceil_div(KV_ROWS(last_blk), HMX_FP16_TILE_N_COLS);
                        ou_job.n_row_tiles_g_br = n_row_tiles_g_br;
                        ou_job.n_tiles_per_bc   = n_tiles_per_bc;
                        ou_job.DV               = DV;

                        // popped after the push of the O normalization: HMX runs both while HVX builds diag(1/l)
                        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job));
                        hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                        // the O update still reads this D buffer: the 1/l diagonal goes to the other one
                        factx.vtcm_d_tiles = d_tile_buf[1 - last_blk % 2];
                    }
                    #undef QK_PUSH
                    #undef KV_ROWS

                } else {
                    // ==================================================================
                    // Fallback path: sequential with multi-thread HVX phases
                    // Main thread holds HMX lock, runs HMX inline.
                    // ==================================================================

                    for (uint32_t kv_blk = 0; kv_blk < factx.n_kv_blocks; ++kv_blk) {
                        const uint32_t kv_start    = kv_blk * Bc;
                        const uint32_t kv_rows     = hex_smin(Bc, n_kv - kv_start);
                        const size_t   n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);

                        TIMER_START(kv_dma);
                        dma_queue_pop(dma);  // K
                        dma_queue_pop(dma);  // V
                        TIMER_STOP(kv_dma);

                        bool has_mask_dma = false;
                        MASK_DMA_PUSH(kv_start, kv_rows, has_mask_dma);
                        DMA_PREFETCH_KV(kv_blk + 1);

                        // K interleave (multi-thread HVX)
                        TIMER_START(k_interleave);
                        fa_phase_k_interleave(&factx, kv_rows, k_src_stride, buf_idx);
                        TIMER_STOP(k_interleave);

                        // QK dot (inline HMX on main thread)
                        TIMER_START(qk_dot);
                        {
                            const size_t n_dot_tiles       = (size_t) (DK / 32);
                            const __fp16 * restrict q_base = factx.vtcm_q_tiles;
                            const __fp16 * restrict k_base = factx.vtcm_k_tiles;
                            __fp16 * restrict s_base       = factx.vtcm_s_tiles;
                            __builtin_assume(n_row_tiles > 0);
                            __builtin_assume(n_col_tiles > 0);
                            __builtin_assume(n_dot_tiles > 0);

                            Q6_bias_mxmem2_A((void *) factx.vtcm_hmx_scales_qk);
                            for (size_t r = 0; r < n_row_tiles; ++r) {
                                for (size_t c = 0; c < n_col_tiles; ++c) {
                                    const __fp16 * row_tiles = q_base + r * HMX_FP16_TILE_N_ROWS * DK;
                                    const __fp16 * col_tiles = k_base + c * HMX_FP16_TILE_N_COLS * DK;
                                    __fp16 *       out_tile  = s_base + (r * n_tiles_per_bc + c) * HMX_FP16_TILE_N_ELMS;
                                    for (size_t k = 0; k < n_dot_tiles; ++k) {
                                        Q6_activation_hf_mxmem_RR((unsigned int) row_tiles, 2047);
                                        Q6_weight_hf_mxmem_RR((unsigned int) col_tiles, 2047);
                                        row_tiles += HMX_FP16_TILE_N_ELMS;
                                        col_tiles += HMX_FP16_TILE_N_ELMS;
                                    }
                                    Q6_mxmem_AR_after_hf(out_tile, 0);
                                }
                            }
                        }
                        TIMER_STOP(qk_dot);

                        // Pop mask DMA
                        MASK_DMA_POP(has_mask_dma);
                        Q_DMA_PREFETCH_NEXT(kv_blk);

                        // Softmax + build_D (multi-thread HVX + serial m/l update)
                        fa_softmax_args_t sargs;
                        memset(&sargs, 0, sizeof(sargs));
                        sargs.factx                = &factx;
                        sargs.kv_rows              = kv_rows;
                        sargs.n_rows_g             = n_rows_g;
                        sargs.n_col_tiles          = n_col_tiles;
                        sargs.n_tiles_per_bc       = n_tiles_per_bc;
                        sargs.n_row_tiles          = n_row_tiles;
                        sargs.n_row_tiles_g_br     = n_row_tiles_g_br;
                        sargs.Bc                   = Bc;
                        sargs.G                    = G;
                        sargs.kv_head              = kv_head;
                        sargs.kv_start             = kv_start;
                        sargs.q_start              = q_start;
                        sargs.ib3                  = ib3;
                        sargs.has_alibi            = (factx.max_bias != 0.0f);
                        sargs.mask                 = mask;
                        sargs.mask_vtcm            = has_mask_dma ? (const __fp16 *) factx.vtcm_mask_buf : NULL;
                        sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                        sargs.slopes               = factx.vtcm_slopes;
                        fa_compute_slopes(&sargs, &factx, kv_head, n_rows_g);

                        TIMER_START(softmax);
                        fa_phase_softmax_and_build_d(&factx, &sargs, n_row_tiles, n_row_tiles_g_br);
                        TIMER_STOP(softmax);

                        // V interleave (multi-thread HVX)
                        TIMER_START(v_interleave);
                        // FIX(v-stride): use n_tiles_per_bc (block-invariant) as V tile layout
                        // stride to match o_update's v_tile access.  Using per-block n_col_tiles
                        // misplaces DV_tile 1..3 in the last partial KV block.
                        fa_phase_v_interleave(&factx, kv_rows, v_src_stride, buf_idx, n_tiles_per_bc);
                        TIMER_STOP(v_interleave);

                        // O update (inline HMX on main thread)
                        TIMER_START(o_update);
                        {
                            const size_t DV_tiles           = (size_t) (DV / 32);
                            const __fp16 * restrict d_base  = factx.vtcm_d_tiles;
                            const __fp16 * restrict p_base  = factx.vtcm_p_tiles;
                            const __fp16 * restrict v_base  = factx.vtcm_v_tiles;
                            const __fp16 * restrict op_base = o_tile_prev;
                            __fp16 * restrict oc_base       = o_tile_curr;
                            __builtin_assume(n_row_tiles > 0);
                            __builtin_assume(n_col_tiles > 0);
                            __builtin_assume(DV_tiles > 0);

                            Q6_bias_mxmem2_A((void *) factx.vtcm_hmx_scales_id);
                            for (size_t r = 0; r < n_row_tiles; ++r) {
                                for (size_t c = 0; c < DV_tiles; ++c) {
                                    const __fp16 * d_diag = d_base  + r * HMX_FP16_TILE_N_ELMS;
                                    const __fp16 * o_rc   = op_base + (c * n_row_tiles_g_br + r) * HMX_FP16_TILE_N_ELMS;
                                    Q6_activation_hf_mxmem_RR((unsigned int) d_diag, 2047);
                                    Q6_weight_hf_mxmem_RR((unsigned int) o_rc, 2047);

                                    const __fp16 * p_tile_in = p_base + (r * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
                                    const __fp16 * v_tile_in = v_base + (c * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
                                    for (size_t k = 0; k < n_col_tiles; ++k) {
                                        Q6_activation_hf_mxmem_RR((unsigned int) p_tile_in, 2047);
                                        Q6_weight_hf_mxmem_RR((unsigned int) v_tile_in, 2047);
                                        p_tile_in += HMX_FP16_TILE_N_ELMS;
                                        v_tile_in += HMX_FP16_TILE_N_ELMS;
                                    }

                                    __fp16 * o_tile_out = oc_base + (c * n_row_tiles_g_br + r) * HMX_FP16_TILE_N_ELMS;
                                    Q6_mxmem_AR_after_hf(o_tile_out, 0);
                                }
                            }
                            hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                        }
                        TIMER_STOP(o_update);

                        buf_idx = 1 - buf_idx;
                    }  // end KV block loop (fallback)
                }

                // ---- Final normalization: O = diag(1/l) @ O ----
                TIMER_START(o_norm);
                {
                    fa_build_d_diag_inv_l(&factx, n_row_tiles, n_row_tiles_g_br);

                    // HMX: O_final = diag(1/l) @ O_prev
                    if (factx.use_pipeline) {
                        on_job.o_curr           = o_tile_curr;
                        on_job.o_prev           = o_tile_prev;
                        on_job.d_tiles          = factx.vtcm_d_tiles;
                        on_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                        on_job.n_row_tiles      = n_row_tiles;
                        on_job.n_row_tiles_g_br = n_row_tiles_g_br;
                        on_job.DV               = DV;
                        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_o_norm_worker, &on_job));

                        // HVX: the start of the next Q block (Q and the K/V interleave of its block 0, DMAs pushed in
                        // the last KV block) while HMX finishes O; not when the last O update reads V tiles 0
                        if (nb < neq3 && (factx.n_kv_blocks - 1) % 3 != 0) {
                            dma_queue_pop(dma);  // Q
                            factx.vtcm_q_dma           = vtcm_q_dma_buf[q_buf];
                            const size_t n_rows_g_next = hex_smin(Br, neq1 - nq) * G;
                            if (n_rows_g_next % HMX_FP16_TILE_N_ROWS) {
                                hvx_splat_u8_a(factx.vtcm_q_tiles + (n_rows_g_next / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ROWS * DK,
                                               0, HMX_FP16_TILE_N_ROWS * DK * sizeof(__fp16));
                            }
                            dma_queue_pop(dma);  // K of block 0
                            dma_queue_pop(dma);  // V
                            factx.vtcm_k_tiles = k_tile_buf[0];
                            factx.vtcm_v_tiles = v_tile_buf[0];
                            fa_phase_q_kv_interleave(&factx, q, nq, nh, nb, n_rows_g_next, hex_smin(Bc, n_kv), k_src_stride,
                                                     v_src_stride, n_tiles_per_bc);
                            dma_queue_pop(dma);  // K of block 1
                            dma_queue_pop(dma);  // V
                            next_started = true;
                        }

                        hmx_queue_pop(ctx->hmx_queue);  // O update of the last block
                        hmx_queue_pop(ctx->hmx_queue);  // O normalization
                    } else {
                        const size_t DV_tiles           = (size_t) (DV / 32);
                        const __fp16 * restrict d_base  = factx.vtcm_d_tiles;
                        const __fp16 * restrict op_base = o_tile_prev;
                        __fp16 * restrict oc_base       = o_tile_curr;
                        __builtin_assume(n_row_tiles > 0);
                        __builtin_assume(DV_tiles > 0);

                        Q6_bias_mxmem2_A((void *) factx.vtcm_hmx_scales_id);
                        for (size_t r = 0; r < n_row_tiles; ++r) {
                            for (size_t c = 0; c < DV_tiles; ++c) {
                                const __fp16 * d_diag = d_base  + r * HMX_FP16_TILE_N_ELMS;
                                const __fp16 * o_rc   = op_base + (c * n_row_tiles_g_br + r) * HMX_FP16_TILE_N_ELMS;
                                __fp16 *       o_out  = oc_base + (r * DV_tiles + c) * HMX_FP16_TILE_N_ELMS;

                                Q6_activation_hf_mxmem_RR((unsigned int) d_diag, 2047);
                                Q6_weight_hf_mxmem_RR((unsigned int) o_rc, 2047);
                                Q6_mxmem_AR_after_hf(o_out, 0);
                            }
                        }
                    }
                }
                TIMER_STOP(o_norm);

                // ---- Store O block ----
                TIMER_START(o_store);
                // One head per row: O goes through a free VTCM buffer and one 2D DMA, popped before the first pop of
                // a DMA pushed after it (the DMA queue is FIFO).
                const size_t o_row = factx.DV_src * sizeof(float);
                const bool   o_dma = G == 1 && factx.is_dst_fp32 && hex_align_up(n_rows_g, 2) * hex_round_up(o_row, 128) <= s_tile_bytes;
                // the pipeline stages O in P buffer 1, written next by the softmax of KV block 1 of the next Q block
                uint8_t * const o_stage = (uint8_t *) (factx.use_pipeline ? p_tile_buf[1] : factx.vtcm_s_tiles);
                if (o_dma && vpm_blocks && next_started) {
                    // with the K/V interleave of block 1 of the next Q block, which has started (its O updates
                    // write the O tiles only from block 1 on)
                    o_def      = (fa_o_store_args_t) { &factx, dst, o_tile_curr, q_start, kv_head, ib3, n_rows_g, o_stage };
                    o_def_dma  = dma_make_ptr((uint8_t *) dst->data + kv_head * dst->nb[1] + q_start * dst->nb[2] + ib3 * dst->nb[3], o_stage);
                    o_def_rows = n_q_rows;
                    o_deferred = true;
                } else {
                    fa_phase_o_store(&factx, dst, o_tile_curr, q_start, kv_head, ib3, n_rows_g, o_dma ? o_stage : NULL);
                    if (o_dma) {
                        uint8_t * o_dst = (uint8_t *) dst->data + kv_head * dst->nb[1] + q_start * dst->nb[2] + ib3 * dst->nb[3];
                        dma_queue_push(dma, dma_make_ptr(o_dst, o_stage), dst->nb[2], hex_round_up(o_row, 128), o_row,
                                       n_q_rows);
                        o_dma_pending = true;
                    }
                }
                TIMER_STOP(o_store);

#undef MASK_DMA_PUSH
#undef Q_DMA_PREFETCH_NEXT
#undef Q_DMA_PUSH
#undef MASK_DMA_POP
#undef DMA_PREFETCH_KV

            }  // end Q block loop
        }  // end KV head loop
    }  // end batch loop

    if (o_dma_pending) {
        dma_queue_pop(dma);
    }

    if (factx.use_pipeline) {
        hmx_queue_flush(ctx->hmx_queue);
    } else {
        HAP_compute_res_hmx_unlock(ctx->vtcm_rctx);
    }

    TIMER_STOP(total);

#if defined(ENABLE_PROFILE_TIMERS)
    FARF(HIGH, "hmx-fa: %lld us, q_load=%lld kv_dma=%lld k_interleave=%lld v_interleave=%lld", TIMER_US(total),
         TIMER_US(q_load), TIMER_US(kv_dma), TIMER_US(k_interleave), TIMER_US(v_interleave));
    FARF(HIGH, "  qk_dot=%lld softmax=%lld o_update=%lld o_norm=%lld o_store=%lld", TIMER_US(qk_dot), TIMER_US(softmax),
         TIMER_US(o_update), TIMER_US(o_norm), TIMER_US(o_store));
#endif

    return HTP_STATUS_OK;
}
