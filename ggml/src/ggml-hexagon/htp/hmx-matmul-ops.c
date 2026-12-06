#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <HAP_farf.h>
#include <HAP_compute_res.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "hex-dma.h"
#include "hex-fastdiv.h"
#include "worker-pool.h"

#include "hvx-utils.h"
#include "hvx-sigmoid.h"
#include "hvx-dump.h"
#include "htp-ctx.h"
#include "htp-ops.h"

#include "hmx-ops.h"
#include "hmx-utils.h"
#include "hmx-queue.h"
#include "hmx-profile.h"

#include "vtcm-utils.h"

static const __fp16 q4_0_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    -8, 0, -7, 0, -6, 0, -5, 0, -4, 0, -3, 0, -2, 0, -1, 0, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0,
};

static const __fp16 q4_1_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 9, 0, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 15, 0,
};

// MXFP4 dequantization LUT: maps 4-bit index to fp16 mantissa value
// kvalues: 0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6
static const __fp16 mxfp4_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    0, 0, 0.5, 0, 1, 0, 1.5, 0, 2, 0, 3, 0, 4, 0, 6, 0, 0, 0, -0.5, 0, -1, 0, -1.5, 0, -2, 0, -3, 0, -4, 0, -6, 0,
};

static const __fp16 iq4_nl_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    -127, 0, -104, 0, -83, 0, -65, 0, -49, 0, -35, 0, -22, 0, -10, 0,
    1,    0, 13,   0, 25,  0, 38,  0, 53,  0, 69,  0, 89,  0, 113, 0,
};

// Scales per x4x2 logical block: 8 × sizeof(__fp16) = 16 bytes
#define HMX_X4X2_SCALES_PER_BLK  8
#define HMX_X4X2_DBLK_SIZE       16  // 8 * 2 bytes (fp16 scales for Q4_0/Q8_0/IQ4_NL)
#define HMX_X4X2_MXFP4_EBLK_SIZE 8   // 8 * 1 byte  (E8M0 scales for MXFP4)

// Compute the byte stride of one row in x4x2 format.
// Numerically equals ggml_row_size(type, k) when k is 256-aligned, because
// x4x2 packing has the same density as block_q4_0 / block_q8_0.
// Layout per row: [quants: nb*128 (Q4) or nb*256 (Q8)][scales: nb*16 bytes]
// Total per row = nb * (128+16) = 144*nb (Q4) or nb * (256+16) = 272*nb (Q8).
// Callers must ensure k is a multiple of 256 (enforced by proc_hmx_matmul_req).
static inline size_t get_x4x2_row_stride(int weight_type, int k) {
    int nb = (k + QK_Q4_0x4x2 - 1) / QK_Q4_0x4x2;
    switch (weight_type) {
        case HTP_TYPE_Q4_0:
        case HTP_TYPE_IQ4_NL:
            return (size_t) nb * (QK_Q4_0x4x2 / 2 + HMX_X4X2_DBLK_SIZE);         // 144 * nb
        case HTP_TYPE_Q4_1:
            return (size_t) nb * (QK_Q4_0x4x2 / 2 + 32);                         // 160 * nb
        case HTP_TYPE_Q8_0:
            return (size_t) nb * (QK_Q8_0x4x2 + HMX_X4X2_DBLK_SIZE);             // 272 * nb
        case HTP_TYPE_MXFP4:
            return (size_t) nb * (QK_MXFP4x4x2 / 2 + HMX_X4X2_MXFP4_EBLK_SIZE);  // 136 * nb
        default:
            return 0;
    }
}

// --- Overflow-safe arithmetic for VTCM budget calculation ---

static inline bool hmx_mul_overflow(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return true;
    *out = a * b;
    return false;
}

static inline bool hmx_add_overflow(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b) return true;
    *out = a + b;
    return false;
}

// Search for optimal (mc, nc) chunk sizes within VTCM budget.
//
// VTCM model: nc * per_n_cost + mc * per_m_cost + mc * nc * per_mn_cost + overhead
//
// Minimize ceil(m/mc) * m_block_cost + ceil(n/nc) * n_block_cost.
// All matmul paths repeat weight processing per M-block and activation loading
// per N-block, so discrete block counts drive total overhead.
// Tie-break: when cost is equal, prefer larger mc * nc.
//
// Caller-provided coefficients:
//   m_block_cost: penalty per extra M-block (weight redundancy, scales with n).
//   n_block_cost: penalty per extra N-block (activation redundancy, scales with m).
//
// Algorithm: nc sweeps from n_max down by 32, analytically solving for mc_max.
// Returns 0 on success, -1 if VTCM is insufficient.
static int hmx_compute_chunks(size_t   vtcm_total,
                              size_t   overhead,
                              size_t   per_n_cost,
                              size_t   per_m_cost,
                              size_t   per_mn_cost,
                              int      m,
                              int      n,
                              size_t   m_block_cost,
                              size_t   n_block_cost,
                              size_t * m_chunk_out,
                              size_t * n_chunk_out,
                              size_t * total_out) {
    if (m <= 0 || n <= 0) return -1;
    if (vtcm_total <= overhead) return -1;
    if (per_n_cost == 0 || per_m_cost == 0 || per_mn_cost == 0) return -1;

    const size_t usable = vtcm_total - overhead;

    size_t best_cost = SIZE_MAX;
    size_t best_mn   = 0;
    size_t best_m = 0, best_n = 0;

    const size_t n_max = hex_align_down((size_t)n, HMX_FP16_TILE_N_COLS);
    for (size_t nc = n_max; nc >= HMX_FP16_TILE_N_COLS; nc -= HMX_FP16_TILE_N_COLS) {
        size_t n_fixed = 0, ncmn = 0, mc_denom = 0;
        if (hmx_mul_overflow(nc, per_n_cost, &n_fixed)) continue;
        if (n_fixed >= usable) goto next_nc;

        if (hmx_mul_overflow(nc, per_mn_cost, &ncmn)) goto next_nc;
        if (hmx_add_overflow(per_m_cost, ncmn, &mc_denom) || mc_denom == 0) goto next_nc;

        {
            size_t remain = usable - n_fixed;
            size_t mc = remain / mc_denom;
            mc = hex_align_down(mc, HMX_FP16_TILE_N_ROWS);
            mc = hex_smin(mc, (size_t)m);

            if (mc == 0) {
                goto next_nc;
            }

            size_t mblocks = ((size_t) m + mc - 1) / mc;
            size_t nblocks = ((size_t) n + nc - 1) / nc;
            size_t cost    = mblocks * m_block_cost + nblocks * n_block_cost;
            size_t mn      = mc * nc;
            if (cost < best_cost || (cost == best_cost && mn > best_mn)) {
                best_cost = cost;
                best_mn   = mn;
                best_m    = mc;
                best_n    = nc;
            }
        }

next_nc:
        if (nc == HMX_FP16_TILE_N_COLS) break;  // avoid size_t underflow
    }

    if (best_m == 0 || best_n == 0) return -1;

    // Compute exact total (with overflow checks)
    size_t t0 = 0, t1 = 0, t2 = 0, mn = 0, total = 0;
    if (hmx_mul_overflow(best_n, per_n_cost, &t0)) return -1;
    if (hmx_mul_overflow(best_m, per_m_cost, &t1)) return -1;
    if (hmx_mul_overflow(best_m, best_n, &mn)) return -1;
    if (hmx_mul_overflow(mn, per_mn_cost, &t2)) return -1;
    if (hmx_add_overflow(t0, t1, &total)) return -1;
    if (hmx_add_overflow(total, t2, &total)) return -1;
    if (hmx_add_overflow(total, overhead, &total)) return -1;

    *m_chunk_out = best_m;
    *n_chunk_out = best_n;
    *total_out   = total;
    return 0;
}

// --- x4x2 format dequantizers ---

// Dequantize one x4x2 Q4_0 group (32 elements from 32 packed bytes) -> 32 FP16 in first 64 bytes.
// In x4x2, sub-blocks 0..3 use lower nibbles, sub-blocks 4..7 use upper nibbles
// of the same 32 packed bytes.
static inline HVX_Vector dequantize_x4x2_q4_0_group_hvx(const uint8_t *packed_32, bool upper_nibbles, const __fp16 *scale, const HVX_Vector vlut_cvt) {
    (void)vlut_cvt;
    HVX_Vector vq = hvx_vmemu(packed_32);
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector i8 = Q6_Vb_vsplat_R(8);
    HVX_Vector v_scales = hvx_vec_repl_f16(hvx_vmemu(scale));

    HVX_Vector v_quants = Q6_Vub_vlsr_VubR(vq, 4 * upper_nibbles);
    v_quants = Q6_V_vand_VV(v_quants, mask_h4);

    HVX_Vector v_int8 = Q6_Vb_vsub_VbVb(v_quants, i8);
    HVX_Vector v0     = Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_int8));
    HVX_Vector v_hf   = Q6_Vhf_equals_Vh(v0);

    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_hf, v_scales));
}

static inline HVX_Vector dequantize_x4x2_q4_1_group_hvx(const uint8_t *packed_32, bool upper_nibbles, const __fp16 *scale_offset, const HVX_Vector vlut_cvt) {
    (void)vlut_cvt;
    HVX_Vector vq = hvx_vmemu(packed_32);
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_dm = hvx_vmemu(scale_offset);
    HVX_Vector v_scales = hvx_vec_repl_f16(v_dm);
    HVX_Vector v_offsets = hvx_vec_repl_f16(Q6_V_vror_VR(v_dm, 2));

    HVX_Vector v_quants =  Q6_Vub_vlsr_VubR(vq, 4 * upper_nibbles);
    v_quants = Q6_V_vand_VV(v_quants, mask_h4);

    HVX_Vector v0   = Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_quants));
    HVX_Vector v_hf = Q6_Vhf_equals_Vh(v0);

    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(v_hf, v_scales), v_offsets));
}

static inline HVX_Vector_x2 dequantize_x4x2_q4_1_x4groups_hvx(
            const uint8_t *packed_128, bool upper_nibbles,
            const __fp16 *scales_offsets_4, const HVX_Vector vlut_cvt) {
    (void)vlut_cvt;
    HVX_Vector vq = hvx_vmemu(packed_128);
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_quants = Q6_Vub_vlsr_VubR(vq, 4 * upper_nibbles);
    v_quants = Q6_V_vand_VV(v_quants, mask_h4);

    HVX_VectorPair vp_int16 = Q6_Wh_vunpack_Vb(v_quants);
    HVX_Vector v_lo = Q6_V_lo_W(vp_int16);
    HVX_Vector v_hi = Q6_V_hi_W(vp_int16);

    v_lo = Q6_Vhf_equals_Vh(v_lo);
    v_hi = Q6_Vhf_equals_Vh(v_hi);

    HVX_Vector vscale_offset = hvx_vmemu(scales_offsets_4);
    HVX_VectorPair dm_deal = Q6_W_vdeal_VVR(vscale_offset, vscale_offset, -2);
    HVX_Vector vd = Q6_V_lo_W(dm_deal);
    HVX_Vector vm = Q6_V_hi_W(dm_deal);

    HVX_Vector v_sc01 = hvx_vec_repl_2x_f16(vd);
    HVX_Vector v_sc23 = hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd, 4));

    HVX_Vector v_os01 = hvx_vec_repl_2x_f16(vm);
    HVX_Vector v_os23 = hvx_vec_repl_2x_f16(Q6_V_vror_VR(vm, 4));

    v_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(v_lo, v_sc01), v_os01));
    v_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(v_hi, v_sc23), v_os23));

    HVX_Vector_x2 r = { v_lo, v_hi };
    return r;
}

// LUT-based dequantizers for non-linear IQ4_NL format.
static inline HVX_Vector dequantize_x4x2_iq4_nl_group_hvx(const uint8_t *packed_32, bool upper_nibbles, const __fp16 *scale, const HVX_Vector vlut_cvt) {
    HVX_Vector vq = hvx_vmemu(packed_32);
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_scales = hvx_vec_repl_f16(hvx_vmemu(scale));
    HVX_Vector v_quants =  Q6_Vub_vlsr_VubR(vq, 4 * upper_nibbles);
    v_quants = Q6_V_vand_VV(v_quants, mask_h4);
    v_quants = Q6_Vb_vshuff_Vb(v_quants);
    HVX_VectorPair vp = Q6_Wh_vlut16_VbVhR(v_quants, vlut_cvt, 0);
    HVX_Vector v_hf = Q6_V_lo_W(vp);

    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_hf, v_scales));
}

static inline HVX_Vector_x2 dequantize_x4x2_iq4_nl_x4groups_hvx(
            const uint8_t *packed_128, bool upper_nibbles,
            const __fp16 *scales_4, const HVX_Vector vlut_cvt) {
    HVX_Vector vq = hvx_vmemu(packed_128);
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_quants = Q6_Vub_vlsr_VubR(vq, 4 * upper_nibbles);
    v_quants = Q6_V_vand_VV(v_quants, mask_h4);

    v_quants = Q6_Vb_vshuff_Vb(v_quants);

    HVX_VectorPair vp = Q6_Wh_vlut16_VbVhR(v_quants, vlut_cvt, 0);
    HVX_Vector v_lo = Q6_V_lo_W(vp);
    HVX_Vector v_hi = Q6_V_hi_W(vp);

    HVX_Vector vscale = hvx_vmemu(scales_4);
    HVX_Vector v_sc01 = hvx_vec_repl_2x_f16(vscale);
    HVX_Vector v_sc23 = hvx_vec_repl_2x_f16(Q6_V_vror_VR(vscale, 4));

    v_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_lo, v_sc01));
    v_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_hi, v_sc23));

    HVX_Vector_x2 r = { v_lo, v_hi };
    return r;
}

// Dequantize one x4x2 Q8_0 group (32 int8 quants) -> 32 FP16 in first 64 bytes.
static inline HVX_Vector dequantize_x4x2_q8_0_group_hvx(const int8_t *quants_32, const __fp16 *scale) {
    HVX_Vector vq       = hvx_vmemu(quants_32);
    HVX_Vector v_scales = hvx_vec_repl_f16(hvx_vmemu(scale));
    HVX_Vector v0       = Q6_V_lo_W(Q6_Wh_vunpack_Vb(vq));
    HVX_Vector v_hf     = Q6_Vhf_equals_Vh(v0);
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_hf, v_scales));
}

// --- MXFP4 E8M0 scale conversion and dequantization ---
//
// HVX batch-convert 8 E8M0 bytes (one x4x2 block's scales) to __fp16[8] on stack.
// Scalar loads from the stack array execute on the scalar pipeline, in parallel
// with HVX vlut16/vmpy/vscatter — freeing HVX slots in the hot loop.
// Arithmetic: fp16_bits = clamp(e - 112, 0, 30) << 10
// e=0..112 -> 0 (underflow), e=113..142 -> valid fp16, e>=143 -> clamped to 2^15.

typedef struct {
    __fp16 v[8] __attribute__((aligned(16)));
} mxfp4_scales_t;

static inline mxfp4_scales_t mxfp4_convert_scales(const uint8_t * e8m0_8) {
    mxfp4_scales_t s;
    HVX_Vector     v  = hvx_vmemu(e8m0_8);
    HVX_Vector     vh = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v));
    vh                = Q6_Vh_vsub_VhVh(vh, Q6_Vh_vsplat_R(112));
    vh                = Q6_Vh_vmax_VhVh(vh, Q6_V_vzero());
    vh                = Q6_Vh_vmin_VhVh(vh, Q6_Vh_vsplat_R(30));
    vh                = Q6_Vh_vasl_VhR(vh, 10);
    hvx_vec_store_u(s.v, 16, vh);
    return s;
}

static inline HVX_Vector mxfp4_extract_splat(mxfp4_scales_t scales, int idx) {
    return hvx_vec_splat_f16(scales.v[idx]);
}

// Dequantize one x4x2 MXFP4 group (32 elements from 32 packed bytes) -> 32 FP16.
static inline HVX_Vector dequantize_x4x2_mxfp4_group_hvx(const uint8_t *  packed_32,
                                                         bool             upper_nibbles,
                                                         int              sub_blk,
                                                         const HVX_Vector vlut_cvt,
                                                         mxfp4_scales_t   scales) {
    HVX_Vector       vq       = hvx_vmemu(packed_32);
    const HVX_Vector mask_h4  = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector       v_quants = upper_nibbles ? Q6_Vub_vlsr_VubR(vq, 4) : vq;
    v_quants                  = Q6_V_vand_VV(v_quants, mask_h4);

    HVX_Vector v_sc = mxfp4_extract_splat(scales, sub_blk);

    v_quants            = Q6_Vb_vshuff_Vb(v_quants);
    HVX_VectorPair vp   = Q6_Wh_vlut16_VbVhR(v_quants, vlut_cvt, 0);
    HVX_Vector     v_hf = Q6_V_lo_W(vp);

    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_hf, v_sc));
}

// Batch-dequantize 4 contiguous x4x2 MXFP4 groups (4x32 = 128 packed bytes).
static inline HVX_Vector_x4 dequantize_x4x2_mxfp4_x4groups_hvx(const uint8_t *  packed_128,
                                                      bool             upper_nibbles,
                                                      int              sub_blk_base,
                                                      const HVX_Vector vlut_cvt,
                                                      mxfp4_scales_t   scales) {
    HVX_Vector       vq       = hvx_vmemu(packed_128);
    const HVX_Vector mask_h4  = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector       v_quants = upper_nibbles ? Q6_Vub_vlsr_VubR(vq, 4) : vq;
    v_quants                  = Q6_V_vand_VV(v_quants, mask_h4);

    v_quants = Q6_Vb_vshuff_Vb(v_quants);

    HVX_VectorPair vp   = Q6_Wh_vlut16_VbVhR(v_quants, vlut_cvt, 0);
    HVX_Vector     v_lo = Q6_V_lo_W(vp);
    HVX_Vector     v_hi = Q6_V_hi_W(vp);

    HVX_VectorPred q64    = Q6_Q_vsetq_R(64);
    HVX_Vector     v_sc01 = Q6_V_vmux_QVV(q64, mxfp4_extract_splat(scales, sub_blk_base + 0),
                                          mxfp4_extract_splat(scales, sub_blk_base + 1));
    HVX_Vector     v_sc23 = Q6_V_vmux_QVV(q64, mxfp4_extract_splat(scales, sub_blk_base + 2),
                                          mxfp4_extract_splat(scales, sub_blk_base + 3));

    v_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_lo, v_sc01));
    v_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_hi, v_sc23));

    HVX_Vector_x4 r = { v_lo, Q6_V_vror_VR(v_lo, 64), v_hi, Q6_V_vror_VR(v_hi, 64) };
    return r;
}

typedef struct {
    __fp16                  *dst;
    const uint8_t           *src;
    int                      n_cols;
    int                      k_block;
    size_t                   row_stride;
    int                      weight_type;
    int                      n_tot_tiles;
    int                      n_tiles_per_task;
    int                      n_tasks;
    int                      n_k_tiles;
    struct fastdiv_values    n_k_tiles_div;
} x4x2_dequantize_state_t;

// Dequantize a tile range from x4x2 weight data (already in VTCM) to tile-major FP16.
// Input:  vtcm_src has n_cols rows of x4x2 data, each row_stride bytes.
// Output: vtcm_dst in tile-major FP16 layout, the weight rows as HMX activation rows (row pairs interleaved per k):
// HMX computes W x A^T, so no transpose of the weights is needed.

// batch-4 step: 4 k tiles of 32 rows, the row pairs interleaved per k; restrict lets the compiler overlap the
// loads of a row pair with the tile stores of the previous one
#define DEFINE_DEQUANTIZE_Q4_X4_ROWS(helper_prefix)                                                            \
static inline void dequantize_x4x2_##helper_prefix##_x4_rows(                                                  \
        const uint8_t *restrict src, size_t row_stride, unsigned packed_off, unsigned scale_off, bool upper,   \
        const HVX_Vector vlut_cvt, HVX_Vector *restrict t0, HVX_Vector *restrict t1, HVX_Vector *restrict t2,  \
        HVX_Vector *restrict t3) {                                                                             \
    for (int r = 0; r < HMX_FP16_TILE_N_ROWS / 2; ++r) {                                                       \
        const uint8_t *r0 = src + 2 * r * row_stride;                                                          \
        const uint8_t *r1 = r0 + row_stride;                                                                   \
                                                                                                               \
        HVX_Vector_x2 dv0 = dequantize_x4x2_##helper_prefix##_x4groups_hvx(                                    \
            r0 + packed_off, upper, (const __fp16 *)(r0 + scale_off), vlut_cvt);                               \
        HVX_Vector_x2 dv1 = dequantize_x4x2_##helper_prefix##_x4groups_hvx(                                    \
            r1 + packed_off, upper, (const __fp16 *)(r1 + scale_off), vlut_cvt);                               \
        HVX_VectorPair p0 = Q6_W_vshuff_VVR(dv1.v[0], dv0.v[0], -2);                                           \
        HVX_VectorPair p1 = Q6_W_vshuff_VVR(dv1.v[1], dv0.v[1], -2);                                           \
        t0[r] = Q6_V_lo_W(p0);                                                                                 \
        t1[r] = Q6_V_hi_W(p0);                                                                                 \
        t2[r] = Q6_V_lo_W(p1);                                                                                 \
        t3[r] = Q6_V_hi_W(p1);                                                                                 \
    }                                                                                                          \
}                                                                                                              \
                                                                                                               \
static inline void dequantize_x4x2_##helper_prefix##_x8_rows(                                                  \
        const uint8_t *restrict src, size_t row_stride, unsigned packed_off, unsigned scale_off,               \
        unsigned scale_off_hi, const HVX_Vector vlut_cvt, HVX_Vector *restrict t) {                            \
    dequantize_x4x2_##helper_prefix##_x4_rows(src, row_stride, packed_off, scale_off, false, vlut_cvt, t,      \
                                              t + 16, t + 32, t + 48);                                         \
    dequantize_x4x2_##helper_prefix##_x4_rows(src, row_stride, packed_off, scale_off_hi, true, vlut_cvt, t + 64, \
                                              t + 80, t + 96, t + 112);                                        \
}

// Q4_0 batch-4 step: the bytes of a row pair are interleaved before the nibbles are unpacked, so each tile vector
// holds one block of each row (row pairs interleaved per k); its scale vector is word j of the interleaved row-pair
// scales, broadcast with vdelta (control of word 0 with every byte position xor-ed by 4 j)
static inline void dequantize_x4x2_q4_0_x4_rows(
        const uint8_t *restrict src, size_t row_stride, unsigned packed_off, unsigned scale_off, bool upper,
        const HVX_Vector vlut_cvt, HVX_Vector *restrict t0, HVX_Vector *restrict t1, HVX_Vector *restrict t2,
        HVX_Vector *restrict t3) {
    (void) vlut_cvt;
    static const uint8_t __attribute__((aligned(128))) repl_w0[128] = {
        0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x40, 0x40, 0x40, 0x40, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    };
    const HVX_Vector c0      = hvx_vmem(repl_w0);
    const HVX_Vector c1      = Q6_V_vdelta_VV(c0, Q6_Vb_vsplat_R(4));
    const HVX_Vector c2      = Q6_V_vdelta_VV(c0, Q6_Vb_vsplat_R(8));
    const HVX_Vector c3      = Q6_V_vdelta_VV(c0, Q6_Vb_vsplat_R(12));
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector i8      = Q6_Vb_vsplat_R(8);
    for (int r = 0; r < HMX_FP16_TILE_N_ROWS / 2; ++r) {
        const uint8_t *r0 = src + 2 * r * row_stride;
        const uint8_t *r1 = r0 + row_stride;

        HVX_VectorPair vp = Q6_W_vshuff_VVR(hvx_vmemu(r1 + packed_off), hvx_vmemu(r0 + packed_off), -1);
        HVX_Vector     a  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(Q6_V_lo_W(vp), 4 * upper), mask_h4), i8);
        HVX_Vector     b  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(Q6_V_hi_W(vp), 4 * upper), mask_h4), i8);
        HVX_VectorPair wa = Q6_Wh_vunpack_Vb(a);
        HVX_VectorPair wb = Q6_Wh_vunpack_Vb(b);
        HVX_Vector     sc = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vmemu(r1 + scale_off), hvx_vmemu(r0 + scale_off), -2));

        t0[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wa)), Q6_V_vdelta_VV(sc, c0)));
        t1[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wa)), Q6_V_vdelta_VV(sc, c1)));
        t2[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wb)), Q6_V_vdelta_VV(sc, c2)));
        t3[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wb)), Q6_V_vdelta_VV(sc, c3)));
    }
}
DEFINE_DEQUANTIZE_Q4_X4_ROWS(q4_1)
DEFINE_DEQUANTIZE_Q4_X4_ROWS(iq4_nl)

// 8 k tiles (one x4x2 block of 256) from one load per row: the lower nibbles give tiles 0-3, the upper nibbles 4-7
// (the scales of sub-blocks 4-7 are the same vector, rotated)
static inline void dequantize_x4x2_q4_0_x8_rows(const uint8_t *restrict src, size_t row_stride, unsigned packed_off,
                                                unsigned scale_off, unsigned scale_off_hi, const HVX_Vector vlut_cvt,
                                                HVX_Vector *restrict t) {
    (void) scale_off_hi;
    (void) vlut_cvt;
    static const uint8_t __attribute__((aligned(128))) repl_w0[128] = {
        0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x40, 0x40, 0x40, 0x40, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    };
    const HVX_Vector c0      = hvx_vmem(repl_w0);
    const HVX_Vector c1      = Q6_V_vdelta_VV(c0, Q6_Vb_vsplat_R(4));
    const HVX_Vector c2      = Q6_V_vdelta_VV(c0, Q6_Vb_vsplat_R(8));
    const HVX_Vector c3      = Q6_V_vdelta_VV(c0, Q6_Vb_vsplat_R(12));
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector i8      = Q6_Vb_vsplat_R(8);
    for (int r = 0; r < HMX_FP16_TILE_N_ROWS / 2; ++r) {
        const uint8_t *r0 = src + 2 * r * row_stride;
        const uint8_t *r1 = r0 + row_stride;

        HVX_VectorPair vp  = Q6_W_vshuff_VVR(hvx_vmemu(r1 + packed_off), hvx_vmemu(r0 + packed_off), -1);
        HVX_Vector     a   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_V_lo_W(vp), mask_h4), i8);
        HVX_Vector     b   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_V_hi_W(vp), mask_h4), i8);
        HVX_Vector     au  = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(Q6_V_lo_W(vp), 4), i8);
        HVX_Vector     bu  = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(Q6_V_hi_W(vp), 4), i8);
        HVX_VectorPair wa  = Q6_Wh_vunpack_Vb(a);
        HVX_VectorPair wb  = Q6_Wh_vunpack_Vb(b);
        HVX_VectorPair wau = Q6_Wh_vunpack_Vb(au);
        HVX_VectorPair wbu = Q6_Wh_vunpack_Vb(bu);
        HVX_Vector     sc  = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vmemu(r1 + scale_off), hvx_vmemu(r0 + scale_off), -2));
        HVX_Vector     su  = Q6_V_vror_VR(sc, 16);  // the scales of sub-blocks 4-7

        t[0 * 16 + r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wa)), Q6_V_vdelta_VV(sc, c0)));
        t[1 * 16 + r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wa)), Q6_V_vdelta_VV(sc, c1)));
        t[2 * 16 + r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wb)), Q6_V_vdelta_VV(sc, c2)));
        t[3 * 16 + r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wb)), Q6_V_vdelta_VV(sc, c3)));
        t[4 * 16 + r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wau)), Q6_V_vdelta_VV(su, c0)));
        t[5 * 16 + r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wau)), Q6_V_vdelta_VV(su, c1)));
        t[6 * 16 + r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wbu)), Q6_V_vdelta_VV(su, c2)));
        t[7 * 16 + r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wbu)), Q6_V_vdelta_VV(su, c3)));
    }
}

#define DEFINE_DEQUANTIZE_Q4_TASK(suffix, lut_name, helper_prefix, dblk_size, scale_step)                      \
static void dequantize_x4x2_weight_to_fp16_tiles_task_##suffix(                                                \
        const x4x2_dequantize_state_t *state,                                                                  \
        int start_tile, int end_tile) {                                                                        \
                                                                                                               \
    const int n_k_tiles = state->n_k_tiles;                                                                    \
    const int qrow_size = (unsigned)state->k_block / 2;                                                        \
    const struct fastdiv_values n_k_tiles_div = state->n_k_tiles_div;                                          \
    const HVX_Vector vlut_cvt = hvx_vmem(lut_name);                                                            \
                                                                                                               \
    unsigned ct = fastdiv((unsigned)start_tile, &n_k_tiles_div);                                               \
    unsigned kt = fastmodulo((unsigned)start_tile, n_k_tiles, &n_k_tiles_div);                                 \
                                                                                                               \
    for (unsigned t = start_tile; t < (unsigned)end_tile; ) {                                                  \
        if (kt >= (unsigned)n_k_tiles) { kt = 0; ct++; }                                                       \
                                                                                                               \
        if ((kt % 8 == 0) && (t + 8 <= (unsigned)end_tile) && (fastdiv(t + 7, &n_k_tiles_div) == ct)) {        \
            unsigned blk_idx    = ((kt * 32) / QK_Q4_0x4x2);                                                   \
            unsigned packed_off = blk_idx * (QK_Q4_0x4x2 / 2);                                                 \
            unsigned scale_off  = qrow_size + blk_idx * (dblk_size);                                           \
            dequantize_x4x2_##helper_prefix##_x8_rows(                                                         \
                state->src + ct * HMX_FP16_TILE_N_COLS * state->row_stride, state->row_stride, packed_off,     \
                scale_off, scale_off + 4 * (scale_step), vlut_cvt,                                             \
                (HVX_Vector *) (state->dst + t * HMX_FP16_TILE_N_ELMS));                                       \
            t += 8; kt += 8;                                                                                   \
            continue;                                                                                          \
        }                                                                                                      \
        if ((kt % 4 == 0) && (t + 4 <= (unsigned)end_tile) && (fastdiv(t + 3, &n_k_tiles_div) == ct)) {        \
            unsigned blk_idx      = ((kt * 32) / QK_Q4_0x4x2);                                                 \
            unsigned sub_blk_base = ((kt * 32) % QK_Q4_0x4x2) / 32;                                            \
            bool upper            = (sub_blk_base >= 4);                                                       \
            unsigned packed_off   = blk_idx * (QK_Q4_0x4x2 / 2);                                               \
            unsigned scale_off    = qrow_size + blk_idx * (dblk_size) + sub_blk_base * (scale_step);           \
                                                                                                               \
            HVX_Vector *tile_base = (HVX_Vector *) (state->dst + t * HMX_FP16_TILE_N_ELMS);                    \
            dequantize_x4x2_##helper_prefix##_x4_rows(                                                         \
                state->src + ct * HMX_FP16_TILE_N_COLS * state->row_stride, state->row_stride, packed_off,     \
                scale_off, upper, vlut_cvt, tile_base, tile_base + 16, tile_base + 32, tile_base + 48);        \
                                                                                                               \
            t += 4; kt += 4;                                                                                   \
            continue;                                                                                          \
        }                                                                                                      \
                                                                                                               \
        __fp16 *tile_base = state->dst + t * HMX_FP16_TILE_N_ELMS;                                             \
        {                                                                                                      \
            unsigned blk_idx   = (kt * 32) / QK_Q4_0x4x2;                                                      \
            unsigned sub_blk   = ((kt * 32) % QK_Q4_0x4x2) / 32;                                               \
            bool upper         = (sub_blk >= 4);                                                               \
            unsigned byte_off  = blk_idx * (QK_Q4_0x4x2 / 2) + (upper ? (sub_blk - 4) : sub_blk) * 32;         \
            unsigned scale_off = qrow_size + blk_idx * (dblk_size) + sub_blk * (scale_step);                   \
                                                                                                               \
            unsigned row_offset = ct * HMX_FP16_TILE_N_COLS * state->row_stride;                               \
            unsigned row1 = ct * HMX_FP16_TILE_N_COLS + 1;                                                     \
                                                                                                               \
            for (int r = 0; r < HMX_FP16_TILE_N_ROWS; r += 2, row1 += 2) {                                     \
                const uint8_t *r0 = state->src + row_offset; row_offset += state->row_stride;                  \
                const uint8_t *r1 = state->src + row_offset; row_offset += state->row_stride;                  \
                                                                                                               \
                HVX_Vector v0 = dequantize_x4x2_##helper_prefix##_group_hvx(                                   \
                    r0 + byte_off, upper, (const __fp16 *)(r0 + scale_off), vlut_cvt);                         \
                HVX_Vector v1 = (row1 < (unsigned)state->n_cols)                                               \
                    ? dequantize_x4x2_##helper_prefix##_group_hvx(                                             \
                        r1 + byte_off, upper, (const __fp16 *)(r1 + scale_off), vlut_cvt)                      \
                    : Q6_V_vzero();                                                                            \
                                                                                                               \
                ((HVX_Vector *) tile_base)[r / 2] = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v0, -2));                    \
            }                                                                                                  \
        }                                                                                                      \
        ++t; ++kt;                                                                                             \
    }                                                                                                          \
}                                                                                                              \
                                                                                                               \
static void dequantize_x4x2_worker_loop_##suffix(unsigned int n, unsigned int i, void *data) {                 \
    x4x2_dequantize_state_t *state = (x4x2_dequantize_state_t *)data;                                          \
    for (unsigned int task_id = i; task_id < (unsigned int)state->n_tasks; task_id += n) {                     \
        int start = task_id * state->n_tiles_per_task;                                                         \
        int end   = hex_smin(start + state->n_tiles_per_task, state->n_tot_tiles);                             \
        dequantize_x4x2_weight_to_fp16_tiles_task_##suffix(state, start, end);                                 \
    }                                                                                                          \
}

DEFINE_DEQUANTIZE_Q4_TASK(q4_0,   q4_0_to_fp16_lut,   q4_0, HMX_X4X2_DBLK_SIZE, (int)sizeof(__fp16))
DEFINE_DEQUANTIZE_Q4_TASK(q4_1,   q4_1_to_fp16_lut,   q4_1, 32, 4)
DEFINE_DEQUANTIZE_Q4_TASK(iq4_nl, iq4_nl_to_fp16_lut, iq4_nl, HMX_X4X2_DBLK_SIZE, (int)sizeof(__fp16))

static void dequantize_x4x2_weight_to_fp16_tiles_task_mxfp4(
        const x4x2_dequantize_state_t *state,
        int start_tile, int end_tile) {

    const int n_k_tiles = state->n_k_tiles;
    const int qrow_size = state->k_block;
    const struct fastdiv_values n_k_tiles_div = state->n_k_tiles_div;
    const HVX_Vector vlut_cvt = hvx_vmem(mxfp4_to_fp16_lut);

    unsigned ct = fastdiv((unsigned)start_tile, &n_k_tiles_div);
    unsigned kt = fastmodulo((unsigned)start_tile, n_k_tiles, &n_k_tiles_div);

    for (unsigned t = start_tile; t < (unsigned)end_tile; ) {
        if (kt >= (unsigned)n_k_tiles) { kt = 0; ct++; }

        // Batch-4 fast path for MXFP4
        if ((kt % 4 == 0) && (t + 4 <= (unsigned)end_tile) && (fastdiv(t + 3, &n_k_tiles_div) == ct)) {
            int  blk_idx      = (kt * 32) / QK_MXFP4x4x2;
            int  sub_blk_base = ((kt * 32) % QK_MXFP4x4x2) / 32;
            bool upper        = (sub_blk_base >= 4);
            int  packed_off   = blk_idx * (QK_MXFP4x4x2 / 2);
            int  e8m0_blk_off = qrow_size + blk_idx * HMX_X4X2_MXFP4_EBLK_SIZE;

            __fp16 * tile_bases[4];
            for (int g = 0; g < 4; g++) {
                tile_bases[g] = state->dst + (t + g) * HMX_FP16_TILE_N_ELMS;
            }

            for (int r = 0; r < HMX_FP16_TILE_N_ROWS; r += 2) {
                int             row0 = ct * HMX_FP16_TILE_N_COLS + r;
                int             row1 = row0 + 1;
                const uint8_t * r0   = state->src + row0 * state->row_stride;
                const uint8_t * r1   = state->src + row1 * state->row_stride;

                mxfp4_scales_t r0_e8 = mxfp4_convert_scales(r0 + e8m0_blk_off);

                HVX_Vector_x4 dv0, dv1;
                dv0 = dequantize_x4x2_mxfp4_x4groups_hvx(r0 + packed_off, upper, sub_blk_base, vlut_cvt, r0_e8);
                if (row1 < state->n_cols) {
                    mxfp4_scales_t r1_e8 = mxfp4_convert_scales(r1 + e8m0_blk_off);
                    dv1 = dequantize_x4x2_mxfp4_x4groups_hvx(r1 + packed_off, upper, sub_blk_base, vlut_cvt, r1_e8);
                } else {
                    dv1.v[0] = dv1.v[1] = dv1.v[2] = dv1.v[3] = Q6_V_vzero();
                }

                for (int g = 0; g < 4; g++) {
                    ((HVX_Vector *) tile_bases[g])[r / 2] = Q6_V_lo_W(Q6_W_vshuff_VVR(dv1.v[g], dv0.v[g], -2));
                }
            }

            t += 4; kt += 4;
            continue;
        }

        // Single-tile fallback
        __fp16 *tile_base = state->dst + t * HMX_FP16_TILE_N_ELMS;
        {
            int  blk_idx      = (kt * 32) / QK_MXFP4x4x2;
            int  sub_blk      = ((kt * 32) % QK_MXFP4x4x2) / 32;
            bool upper        = (sub_blk >= 4);
            int  byte_off     = blk_idx * (QK_MXFP4x4x2 / 2) + (upper ? (sub_blk - 4) : sub_blk) * 32;
            int  e8m0_blk_off = qrow_size + blk_idx * HMX_X4X2_MXFP4_EBLK_SIZE;

            for (int r = 0; r < HMX_FP16_TILE_N_ROWS; r += 2) {
                int row0 = ct * HMX_FP16_TILE_N_COLS + r;
                int row1 = row0 + 1;

                const uint8_t * r0 = state->src + row0 * state->row_stride;
                const uint8_t * r1 = state->src + row1 * state->row_stride;

                mxfp4_scales_t r0_e8 = mxfp4_convert_scales(r0 + e8m0_blk_off);

                HVX_Vector v0 = dequantize_x4x2_mxfp4_group_hvx(r0 + byte_off, upper, sub_blk, vlut_cvt, r0_e8);
                HVX_Vector v1;
                if (row1 < state->n_cols) {
                    mxfp4_scales_t r1_e8 = mxfp4_convert_scales(r1 + e8m0_blk_off);
                    v1 = dequantize_x4x2_mxfp4_group_hvx(r1 + byte_off, upper, sub_blk, vlut_cvt, r1_e8);
                } else {
                    v1 = Q6_V_vzero();
                }

                ((HVX_Vector *) tile_base)[r / 2] = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v0, -2));
            }
        }
        ++t; ++kt;
    }
}

static void dequantize_x4x2_worker_loop_mxfp4(unsigned int n, unsigned int i, void *data) {
    x4x2_dequantize_state_t *state = (x4x2_dequantize_state_t *)data;
    for (unsigned int task_id = i; task_id < (unsigned int)state->n_tasks; task_id += n) {
        int start = task_id * state->n_tiles_per_task;
        int end   = hex_smin(start + state->n_tiles_per_task, state->n_tot_tiles);
        dequantize_x4x2_weight_to_fp16_tiles_task_mxfp4(state, start, end);
    }
}

static void dequantize_x4x2_weight_to_fp16_tiles_task_q8_0(
        const x4x2_dequantize_state_t *state,
        int start_tile, int end_tile) {

    const int n_k_tiles = state->n_k_tiles;
    const int qrow_size = state->k_block;
    const struct fastdiv_values n_k_tiles_div = state->n_k_tiles_div;

    unsigned ct = fastdiv((unsigned)start_tile, &n_k_tiles_div);
    unsigned kt = fastmodulo((unsigned)start_tile, n_k_tiles, &n_k_tiles_div);

    for (unsigned t = start_tile; t < (unsigned)end_tile; ) {
        if (kt >= (unsigned)n_k_tiles) { kt = 0; ct++; }

        __fp16 *tile_base = state->dst + t * HMX_FP16_TILE_N_ELMS;
        {
            int blk_idx  = (kt * 32) / QK_Q8_0x4x2;
            int sub_blk  = ((kt * 32) % QK_Q8_0x4x2) / 32;
            int byte_off  = blk_idx * QK_Q8_0x4x2 + sub_blk * 32;
            int scale_off = qrow_size + blk_idx * HMX_X4X2_DBLK_SIZE + sub_blk * (int)sizeof(__fp16);

            for (int r = 0; r < HMX_FP16_TILE_N_ROWS; r += 2) {
                int row0 = ct * HMX_FP16_TILE_N_COLS + r;
                int row1 = row0 + 1;

                const uint8_t *r0 = state->src + row0 * state->row_stride;
                const uint8_t *r1 = state->src + row1 * state->row_stride;

                HVX_Vector v0 = dequantize_x4x2_q8_0_group_hvx((const int8_t *)(r0 + byte_off), (const __fp16 *)(r0 + scale_off));
                HVX_Vector v1 = (row1 < state->n_cols) ? dequantize_x4x2_q8_0_group_hvx((const int8_t *)(r1 + byte_off), (const __fp16 *)(r1 + scale_off)) : Q6_V_vzero();

                ((HVX_Vector *) tile_base)[r / 2] = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v0, -2));
            }
        }
        ++t; ++kt;
    }
}

static void dequantize_x4x2_worker_loop_q8_0(unsigned int n, unsigned int i, void *data) {
    x4x2_dequantize_state_t *state = (x4x2_dequantize_state_t *)data;
    for (unsigned int task_id = i; task_id < (unsigned int)state->n_tasks; task_id += n) {
        int start = task_id * state->n_tiles_per_task;
        int end   = hex_smin(start + state->n_tiles_per_task, state->n_tot_tiles);
        dequantize_x4x2_weight_to_fp16_tiles_task_q8_0(state, start, end);
    }
}

static void dequantize_x4x2_state_init(
        x4x2_dequantize_state_t *state, struct htp_context *ctx, __fp16 *vtcm_dst,
        const void *vtcm_src, int n_cols, int k_block,
        size_t row_stride, int weight_type,
        int n_k_tiles, struct fastdiv_values n_k_tiles_div) {

    assert(n_cols  % HMX_FP16_TILE_N_COLS == 0);
    assert(k_block % HMX_FP16_TILE_N_COLS == 0);

    size_t n_col_tiles = n_cols / HMX_FP16_TILE_N_COLS;
    size_t n_tot_tiles = n_col_tiles * n_k_tiles;

    size_t n_tiles_per_task = hex_align_up(hmx_ceil_div(n_tot_tiles, ctx->n_threads), 8);

    state->n_tasks          = (n_tot_tiles + n_tiles_per_task - 1) / n_tiles_per_task;
    state->n_tot_tiles      = n_tot_tiles;
    state->n_tiles_per_task = n_tiles_per_task;
    state->dst              = vtcm_dst;
    state->src              = (const uint8_t *)vtcm_src;
    state->n_cols           = n_cols;
    state->k_block          = k_block;
    state->row_stride       = row_stride;
    state->weight_type      = weight_type;
    state->n_k_tiles        = n_k_tiles;
    state->n_k_tiles_div    = n_k_tiles_div;
}

// --- End x4x2 dequantizers ---

#pragma clang diagnostic ignored "-Wbackend-plugin" // spurios warning for hmx intrinsics

// requires external HMX lock
static void core_dot_chunk_fp16(__fp16 *restrict output, const __fp16 *restrict activation, const __fp16 *restrict weight, const __fp16 *restrict scales,
                                int n_row_tiles, int n_col_tiles, int n_dot_tiles) {
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);

    Q6_bias_mxmem2_A((void *)scales);
    for (int r = 0; r < n_row_tiles; ++r) {
        for (size_t c = 0; c < n_col_tiles; ++c) {
            Q6_mxclracc_hf();

            const __fp16 *row_tiles = activation + r * n_dot_tiles * HMX_FP16_TILE_N_ELMS;
            const __fp16 *col_tiles = weight + c * n_dot_tiles * HMX_FP16_TILE_N_ELMS;

            for (int k = 0, k_block; k < n_dot_tiles; k += k_block) {
                k_block = hex_smin(n_dot_tiles - k, 32);
                const uint32_t range = 2048u * (uint32_t)k_block - 1;
                Q6_activation_hf_mxmem_RR_deep((unsigned int)row_tiles, range);
                Q6_weight_hf_mxmem_RR((unsigned int)col_tiles, range);
                row_tiles += k_block * HMX_FP16_TILE_N_ELMS;
                col_tiles += k_block * HMX_FP16_TILE_N_ELMS;
            }

            __fp16 *out_tile = output + (r * n_col_tiles + c) * HMX_FP16_TILE_N_ELMS;
            Q6_mxmem_AR_after_hf(out_tile, 0);
        }
    }
}

// --- Async HMX matmul job (for pipeline overlap) ---

typedef struct {
    __fp16 *       output;
    const __fp16 * activation;
    const __fp16 * weight;
    const __fp16 * scales;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_dot_tiles;
} hmx_matmul_job_t;

static void hmx_matmul_worker_fn(void * data) {
    hmx_matmul_job_t * job = (hmx_matmul_job_t *) data;
    FARF(HIGH, "hmx-mm-job: n_row_tiles %u n_col_tiles %u n_dot_tiles %u", job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
    core_dot_chunk_fp16(job->output, job->activation, job->weight, job->scales, job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
}

static inline void hmx_matmul_job_init(hmx_matmul_job_t * job,
                                       __fp16 *           output,
                                       const __fp16 *     activation,
                                       const __fp16 *     weight,
                                       const __fp16 *     scales,
                                       int                n_row_tiles,
                                       int                n_col_tiles,
                                       int                n_dot_tiles) {
    job->output      = output;
    job->activation  = activation;
    job->weight      = weight;
    job->scales      = scales;
    job->n_row_tiles = n_row_tiles;
    job->n_col_tiles = n_col_tiles;
    job->n_dot_tiles = n_dot_tiles;
}

// activations : fp32 -> fp16

typedef struct {
    __fp16      *dst;
    const float *src;
    int          n_tasks;
    int          n_tot_chunks;
    int          n_chunks_per_task;
    int          k_block;
    int          k_stride;
} activation_transfer_task_state_t;

// 16 vectors as a 16 x 32 word matrix: one round moves word bit 4 into the vector index and the top bit of
// the vector index into word bit 0 (elem_bytes 4), or into word bit 4 (elem_bytes 64)
static inline __attribute__((always_inline)) void hvx_shuff_round_x16(HVX_Vector *v, int elem_bytes) {
    HVX_Vector t[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(v[i + 8], v[i], -elem_bytes);
        t[2 * i]         = Q6_V_lo_W(p);
        t[2 * i + 1]     = Q6_V_hi_W(p);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = t[i];
    }
}

// quantized path (HMX computes W x A^T): the activations as HMX weight tiles, k pairs x rows (rows past n_rows zero).
// One task is a 32 row x 32 k tile: vector i holds rows i and i + 16, four word rounds and one half-vector round
// give vector j = k pair j of the 32 rows. The rows of the next 8 tiles are prefetched into L2.
static void transfer_activation_weight_tiles_worker_fn(unsigned int n, unsigned int i, void *data) {
    activation_transfer_task_state_t *st = (activation_transfer_task_state_t *) data;

    const int n_k_tiles = st->k_block / HMX_FP16_TILE_N_COLS;
    const int n_tiles   = hmx_ceil_div(st->n_tot_chunks, HMX_FP16_TILE_N_ROWS) * n_k_tiles;
    const int t_start   = n_tiles * i / n;
    const int t_end     = n_tiles * (i + 1) / n;

    for (int t = t_start; t < t_end; ++t) {
        const int    r0  = (t / n_k_tiles) * HMX_FP16_TILE_N_ROWS;
        const int    kt  = t % n_k_tiles;
        const float *src = st->src + r0 * st->k_stride + kt * HMX_FP16_TILE_N_COLS;

        if (t == t_start || kt % 8 == 0) {
            const int tp  = t == t_start ? t : t + 8;
            const int rp  = (tp / n_k_tiles) * HMX_FP16_TILE_N_ROWS;
            const int ktp = tp % n_k_tiles;
            if (tp < t_end) {
                hex_l2fetch(st->src + rp * st->k_stride + ktp * HMX_FP16_TILE_N_COLS,
                            hex_smin(8 - ktp % 8, n_k_tiles - ktp) * HMX_FP16_TILE_N_COLS * sizeof(float),
                            st->k_stride * sizeof(float), hex_smin(HMX_FP16_TILE_N_ROWS, st->n_tot_chunks - rp));
            }
        }

        HVX_Vector v[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            HVX_Vector v0 = r0 + r < st->n_tot_chunks ? *(const HVX_Vector *) (src + r * st->k_stride) : Q6_V_vzero();
            HVX_Vector v1 = r0 + r + 16 < st->n_tot_chunks ? *(const HVX_Vector *) (src + (r + 16) * st->k_stride) :
                                                             Q6_V_vzero();
            v[r] = hvx_vec_f32_to_f16(v0, v1);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            hvx_shuff_round_x16(v, 4);
        }
        hvx_shuff_round_x16(v, 64);

        HVX_Vector *tile = (HVX_Vector *) (st->dst + t * HMX_FP16_TILE_N_ELMS);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            tile[j] = v[j];
        }
    }
}

typedef struct {
    __fp16 *     dst;
    const float *src;
    int          n_rows;
    int          k;
    int          k_stride;
    int          n_group;
    size_t       src_gstride;
    size_t       dst_gstride;
} activation_group_state_t;

static void transfer_activation_group_worker_fn(unsigned int n, unsigned int i, void *data) {
    const activation_group_state_t *st = (const activation_group_state_t *) data;

    const int n_k_tiles   = st->k / HMX_FP16_TILE_N_COLS;
    const int n_m_tiles   = hmx_ceil_div(st->n_rows, HMX_FP16_TILE_N_ROWS);
    const int tiles_per_g = n_m_tiles * n_k_tiles;
    const int tot_tiles   = st->n_group * tiles_per_g;
    const int t_start     = tot_tiles * i / n;
    const int t_end       = tot_tiles * (i + 1) / n;

    for (int tg = t_start; tg < t_end; ++tg) {
        const int    g   = tg / tiles_per_g;
        const int    t   = tg % tiles_per_g;
        const int    r0  = (t / n_k_tiles) * HMX_FP16_TILE_N_ROWS;
        const int    kt  = t % n_k_tiles;
        const float *src = st->src + (size_t) g * st->src_gstride + (size_t) r0 * st->k_stride + kt * HMX_FP16_TILE_N_COLS;

        HVX_Vector v[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            HVX_Vector v0 = r0 + r < st->n_rows ? *(const HVX_Vector *) (src + r * st->k_stride) : Q6_V_vzero();
            HVX_Vector v1 = r0 + r + 16 < st->n_rows ? *(const HVX_Vector *) (src + (r + 16) * st->k_stride) : Q6_V_vzero();
            v[r] = hvx_vec_f32_to_f16(v0, v1);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            hvx_shuff_round_x16(v, 4);
        }
        hvx_shuff_round_x16(v, 64);

        HVX_Vector *tile = (HVX_Vector *) (st->dst + (size_t) g * st->dst_gstride + t * HMX_FP16_TILE_N_ELMS);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            tile[j] = v[j];
        }
    }
}

typedef struct {
    const __fp16 *vtcm_src;    // W x A^T tiles [n tile][m tile]
    HVX_Vector   *vtcm_stage;  // per thread: row pairs x n tiles
    float        *dst;
    int           n_rows;
    int           n_cols;
    int           n;           // DDR row stride (total output columns)
    int           n_group;     // heads, src_gstride (VTCM) and dst_gstride (DDR) elements apart
    size_t        src_gstride;
    size_t        dst_gstride;
    const float  *bias;        // [n_cols] in VTCM (optional)
    const float  *gate;        // [n_group][gate_gstride] in VTCM (optional)
    size_t        gate_gstride;
    const float  *res;         // [n_group][n_rows][res_stride] in VTCM (optional)
    int           res_stride;
    size_t        res_gstride;
    bool          apply_gelu;
} output_transpose_state_t;

// quantized path output: four word rounds turn a W x A^T tile (vector j = n pair j) into vector i = rows 2i, 2i+1.
// A thread takes its n tiles of one m tile at a time and writes them as row runs, two rows at a time.
static void transfer_output_transposed_worker_fn(unsigned int nth, unsigned int ith, void *data) {
    output_transpose_state_t *st = (output_transpose_state_t *) data;

    const int   n_m_tiles = hmx_ceil_div(st->n_rows, HMX_FP16_TILE_N_ROWS);
    const int   n_n_tiles = st->n_cols / HMX_FP16_TILE_N_COLS;
    const int   n_tiles   = n_n_tiles * n_m_tiles;
    const int   t_end     = n_tiles * st->n_group * (ith + 1) / nth;
    HVX_Vector *stage     = st->vtcm_stage + ith * 16 * n_n_tiles;

#if __HVX_ARCH__ < 79
#define OT_ADD(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))
#define OT_MUL(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
#else
#define OT_ADD(a, b) Q6_Vsf_vadd_VsfVsf(a, b)
#define OT_MUL(a, b) Q6_Vsf_vmpy_VsfVsf(a, b)
#endif

    for (int t = n_tiles * st->n_group * ith / nth; t < t_end;) {
        const int     g        = t / n_tiles;
        const __fp16 *vtcm_src = st->vtcm_src + g * st->src_gstride;
        float        *dst      = st->dst + g * st->dst_gstride;
        const float  *bias     = st->bias;
        const float  *gate     = st->gate ? (st->gate + g * st->gate_gstride) : NULL;
        const float  *res      = st->res  ? (st->res  + g * st->res_gstride)  : NULL;
        const int     c        = t % n_tiles / n_n_tiles;
        const int     c0       = t % n_n_tiles;
        const int     c1       = hex_smin(n_n_tiles, c0 + t_end - t);
        const int     nr       = c1 - c0;

        for (int r = c0; r < c1; ++r) {
            HVX_Vector v[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                v[j] = ((const HVX_Vector *) (vtcm_src + (r * n_m_tiles + c) * HMX_FP16_TILE_N_ELMS))[j];
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                hvx_shuff_round_x16(v, 4);
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                stage[j * n_n_tiles + r - c0] = v[j];
            }
        }

        const int m0 = c * HMX_FP16_TILE_N_ROWS;
        for (int j = 0; j < 16 && m0 + 2 * j < st->n_rows; ++j) {
            const int  row0   = m0 + 2 * j;
            const bool has_r1 = (row0 + 1 < st->n_rows);
            float     *out    = dst + row0 * st->n + c0 * HMX_FP16_TILE_N_COLS;
            if (st->apply_gelu && bias) {
                const float *bp = bias + c0 * HMX_FP16_TILE_N_COLS;
                int r = 0;
                if (has_r1) {
                    for (; r + 1 < nr; r += 2) {
                        HVX_VectorPair vp0 = hvx_vec_f16_to_f32(stage[j * n_n_tiles + r]);
                        HVX_VectorPair vp1 = hvx_vec_f16_to_f32(stage[j * n_n_tiles + r + 1]);
                        HVX_Vector vb0 = *(const HVX_Vector *) (bp + r * HMX_FP16_TILE_N_COLS);
                        HVX_Vector vb1 = *(const HVX_Vector *) (bp + (r + 1) * HMX_FP16_TILE_N_COLS);
                        HVX_Vector a0 = OT_ADD(Q6_V_lo_W(vp0), vb0);
                        HVX_Vector a1 = OT_ADD(Q6_V_hi_W(vp0), vb0);
                        HVX_Vector a2 = OT_ADD(Q6_V_lo_W(vp1), vb1);
                        HVX_Vector a3 = OT_ADD(Q6_V_hi_W(vp1), vb1);
                        hvx_vec_gelu_f32_x4(a0, a1, a2, a3, &a0, &a1, &a2, &a3);
                        *(HVX_Vector *) (out + r * HMX_FP16_TILE_N_COLS)              = a0;
                        *(HVX_Vector *) (out + st->n + r * HMX_FP16_TILE_N_COLS)      = a1;
                        *(HVX_Vector *) (out + (r + 1) * HMX_FP16_TILE_N_COLS)        = a2;
                        *(HVX_Vector *) (out + st->n + (r + 1) * HMX_FP16_TILE_N_COLS) = a3;
                    }
                }
                for (; r < nr; ++r) {
                    HVX_VectorPair vp = hvx_vec_f16_to_f32(stage[j * n_n_tiles + r]);
                    HVX_Vector     vb = *(const HVX_Vector *) (bp + r * HMX_FP16_TILE_N_COLS);
                    *(HVX_Vector *) (out + r * HMX_FP16_TILE_N_COLS) = hvx_vec_gelu_f32(OT_ADD(Q6_V_lo_W(vp), vb));
                    if (has_r1) {
                        *(HVX_Vector *) (out + st->n + r * HMX_FP16_TILE_N_COLS) = hvx_vec_gelu_f32(OT_ADD(Q6_V_hi_W(vp), vb));
                    }
                }
            } else if (bias && gate && res) {
                const float *bp = bias + c0 * HMX_FP16_TILE_N_COLS;
                const float *gp = gate + c0 * HMX_FP16_TILE_N_COLS;
                const float *rp = res  + row0 * st->res_stride + c0 * HMX_FP16_TILE_N_COLS;
                for (int r = 0; r < nr; ++r) {
                    HVX_VectorPair vp = hvx_vec_f16_to_f32(stage[j * n_n_tiles + r]);
                    HVX_Vector     vb = *(const HVX_Vector *) (bp + r * HMX_FP16_TILE_N_COLS);
                    HVX_Vector     vg = *(const HVX_Vector *) (gp + r * HMX_FP16_TILE_N_COLS);
                    HVX_Vector     r0 = *(const HVX_Vector *) (rp + r * HMX_FP16_TILE_N_COLS);
                    *(HVX_Vector *) (out + r * HMX_FP16_TILE_N_COLS) = OT_ADD(r0, OT_MUL(OT_ADD(Q6_V_lo_W(vp), vb), vg));
                    if (has_r1) {
                        HVX_Vector r1 = *(const HVX_Vector *) (rp + st->res_stride + r * HMX_FP16_TILE_N_COLS);
                        *(HVX_Vector *) (out + st->n + r * HMX_FP16_TILE_N_COLS) = OT_ADD(r1, OT_MUL(OT_ADD(Q6_V_hi_W(vp), vb), vg));
                    }
                }
            } else if (bias) {
                const float *bp = bias + c0 * HMX_FP16_TILE_N_COLS;
                for (int r = 0; r < nr; ++r) {
                    HVX_VectorPair vp = hvx_vec_f16_to_f32(stage[j * n_n_tiles + r]);
                    HVX_Vector     vb = *(const HVX_Vector *) (bp + r * HMX_FP16_TILE_N_COLS);
                    *(HVX_Vector *) (out + r * HMX_FP16_TILE_N_COLS) = OT_ADD(Q6_V_lo_W(vp), vb);
                    if (has_r1) {
                        *(HVX_Vector *) (out + st->n + r * HMX_FP16_TILE_N_COLS) = OT_ADD(Q6_V_hi_W(vp), vb);
                    }
                }
            } else {
                for (int r = 0; r < nr; ++r) {
                    HVX_VectorPair vp = hvx_vec_f16_to_f32(stage[j * n_n_tiles + r]);
                    *(HVX_Vector *) (out + r * HMX_FP16_TILE_N_COLS) = Q6_V_lo_W(vp);
                    if (has_r1) {
                        *(HVX_Vector *) (out + st->n + r * HMX_FP16_TILE_N_COLS) = Q6_V_hi_W(vp);
                    }
                }
            }
        }
        t += nr;
    }
#undef OT_ADD
#undef OT_MUL
}

// C += AB
static void core_mma_chunk_fp16(__fp16 *restrict c, const __fp16 *restrict a, const __fp16 *restrict b,
                                const __fp16 *restrict col_scales, const __fp16 *restrict eye_tile,
                                int n_row_tiles, int n_col_tiles, int n_dot_tiles, bool zero_init) {
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);

    Q6_bias_mxmem2_A((void *)col_scales);

    const size_t dot_tile_stride = n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    for (size_t i = 0; i < n_row_tiles; ++i) {
        const __fp16 *row_base = a + i * dot_tile_stride;
        __fp16 *res_base = c + i * n_col_tiles * HMX_FP16_TILE_N_ELMS;
        for (size_t j = 0; j < n_col_tiles; ++j) {
            Q6_mxclracc_hf();

            const __fp16 *col_tiles = b + j * dot_tile_stride;
            const __fp16 *row_tiles = row_base;
            __fp16 *accum_tile = res_base + j * HMX_FP16_TILE_N_ELMS;
            if (!zero_init) {
                Q6_activation_hf_mxmem_RR((unsigned int)accum_tile, 2047);
                Q6_weight_hf_mxmem_RR((unsigned int)eye_tile, 2047);
            }

            for (int k = 0, k_block; k < n_dot_tiles; k += k_block) {
                k_block = hex_smin(n_dot_tiles - k, 32);
                const uint32_t range = 2048u * (uint32_t)k_block - 1;
                Q6_activation_hf_mxmem_RR_deep((unsigned int)row_tiles, range);
                Q6_weight_hf_mxmem_RR((unsigned int)col_tiles, range);
                row_tiles += k_block * HMX_FP16_TILE_N_ELMS;
                col_tiles += k_block * HMX_FP16_TILE_N_ELMS;
            }

            Q6_mxmem_AR_after_hf(accum_tile, 0);
        }
    }
}

// weight chunk j is loaded and dequantized in two halves (columns [0, h0) and [h0, n_cols) of the chunk)
static inline void hmx_q_chunk_half(int n, int n_chunk_n_cols, int j, int h, int *c0, int *c1) {
    const int n_cols = hex_smin(n - j * n_chunk_n_cols, n_chunk_n_cols);
    const int h0     = hex_align_up(n_cols / 2, HMX_FP16_TILE_N_COLS);
    *c0 = h ? h0 : 0;
    *c1 = h ? n_cols : h0;
}

static void hmx_q_chunk_half_dma_push(struct htp_context *ctx, uint8_t *vtcm_qweight, const uint8_t *weight,
                                      size_t row_stride, int n, int n_chunk_n_cols, int j, int h) {
    int c0, c1;
    hmx_q_chunk_half(n, n_chunk_n_cols, j, h, &c0, &c1);
    if (c1 > c0) {
        dma_queue_push(ctx->dma[0], dma_make_ptr(vtcm_qweight + c0 * row_stride, weight + (j * n_chunk_n_cols + c0) * row_stride),
                       row_stride, row_stride, row_stride, c1 - c0);
    }
}

// D of an output chunk: its tiles as F32 rows in VTCM (HVX), then by DMA to DDR
typedef struct {
    output_transpose_state_t ost;
    float                   *dst;
    size_t                   dst_stride;  // bytes
} hmx_q_out_t;

static void hmx_q_out_dma_push(struct htp_context *ctx, const hmx_q_out_t *out) {
    dma_queue_push(ctx->dma[0], dma_make_ptr(out->dst, out->ost.dst), out->dst_stride, out->ost.n * sizeof(float),
                   out->ost.n_cols * sizeof(float), out->ost.n_rows);
}

typedef struct {
    const output_transpose_state_t *ost;
    x4x2_dequantize_state_t        *dq;
    worker_callback_t               dq_fn;
} hmx_q_out_dequant_t;

static void hmx_q_out_dequant_worker_fn(unsigned int n, unsigned int i, void *data) {
    hmx_q_out_dequant_t *st = (hmx_q_out_dequant_t *) data;
    transfer_output_transposed_worker_fn(n, i, (void *) st->ost);
    st->dq_fn(n, i, st->dq);
}

// B_j: wait for and dequantize each half of weight chunk j, then load the same half of chunk j + 1 into the
// freed rows of the Q buffer, so the weight DMA overlaps the dequantization. D of an earlier output chunk (out, if
// any) shares the dispatch of the first half, and its DMA goes into the queue after the second half of chunk j.
static void hmx_q_dequant_chunk(struct htp_context *ctx, __fp16 *vtcm_dst, uint8_t *vtcm_qweight, const uint8_t *weight,
                                size_t row_stride, int n, int n_chunk_n_cols, int j, int k, int weight_type,
                                int n_k_tiles, struct fastdiv_values n_k_tiles_div, worker_callback_t dequant_worker_fn,
                                const hmx_q_out_t *out) {
    const int n_chunk_cnt = hmx_ceil_div(n, n_chunk_n_cols);
    for (int h = 0; h < 2; ++h) {
        int c0, c1;
        hmx_q_chunk_half(n, n_chunk_n_cols, j, h, &c0, &c1);
        if (c1 == c0) {
            continue;
        }
        dma_queue_pop(ctx->dma[0]);
        x4x2_dequantize_state_t state;
        dequantize_x4x2_state_init(&state, ctx, vtcm_dst + c0 * k, vtcm_qweight + c0 * row_stride, c1 - c0, k, row_stride,
                                   weight_type, n_k_tiles, n_k_tiles_div);
        if (h == 0 && out) {
            hmx_q_out_dequant_t st = { &out->ost, &state, dequant_worker_fn };
            worker_pool_run_func(ctx->worker_pool, hmx_q_out_dequant_worker_fn, &st, ctx->n_threads);
            hmx_q_out_dma_push(ctx, out);
        } else {
            worker_pool_run_func(ctx->worker_pool, dequant_worker_fn, &state, ctx->n_threads);
        }
        if (j + 1 < n_chunk_cnt) {
            hmx_q_chunk_half_dma_push(ctx, vtcm_qweight, weight, row_stride, n, n_chunk_n_cols, j + 1, h);
        }
    }
}

int hmx_matmul_q_f32(struct htp_context *ctx, float *restrict dst, const float *restrict activation,
                                     const uint8_t *restrict permuted_weight, int m, int k, int n,
                                     int weight_type) {
    if (k % 32 != 0 || n % 32 != 0) { return -1; }

    if (!hex_is_aligned(dst, VLEN) || !hex_is_aligned(activation, VLEN) || !hex_is_aligned(permuted_weight, VLEN)) {
        return -1;
    }

    size_t row_stride = get_x4x2_row_stride(weight_type, k);
    if (row_stride == 0) {
        return -1;
    }

    worker_callback_t dequant_worker_fn = NULL;
    switch (weight_type) {
        case HTP_TYPE_Q4_0:   dequant_worker_fn = dequantize_x4x2_worker_loop_q4_0; break;
        case HTP_TYPE_IQ4_NL: dequant_worker_fn = dequantize_x4x2_worker_loop_iq4_nl; break;
        case HTP_TYPE_Q4_1:   dequant_worker_fn = dequantize_x4x2_worker_loop_q4_1; break;
        case HTP_TYPE_MXFP4:  dequant_worker_fn = dequantize_x4x2_worker_loop_mxfp4; break;
        case HTP_TYPE_Q8_0:   dequant_worker_fn = dequantize_x4x2_worker_loop_q8_0; break;
        default:
            return -1;
    }

    const int n_k_tiles = k / HMX_FP16_TILE_N_COLS;
    const struct fastdiv_values n_k_tiles_div = init_fastdiv_values(n_k_tiles);

    // --- Dynamic VTCM layout ---
    const size_t vec_dot_size = k * sizeof(__fp16);
    const size_t vtcm_budget  = ctx->vtcm_size;
    size_t vtcm_used = 0;

    // Pipeline = 4-stage DMA→dequant→HMX→store with HMX worker overlap.
    const size_t size_per_n  = row_stride + 2 * vec_dot_size + ctx->n_threads * HMX_FP16_TILE_N_ROWS * sizeof(__fp16);  // Q + S0 + S1 (dequant bufs) + output stage
    const size_t size_per_mn = 2 * sizeof(__fp16) + sizeof(float);  // O x 2 (output double buffer) + F32 output rows

    size_t m_chunk_n_rows = 0, n_chunk_n_cols = 0;
    if (hmx_compute_chunks(vtcm_budget, /*overhead=*/256 + 7 * HMX_FP16_TILE_SIZE, size_per_n, /*per_m=*/vec_dot_size, size_per_mn,
                           hex_align_up(m, HMX_FP16_TILE_N_ROWS), n,
                           /*m_block_cost=*/(size_t) n * 3,
                           /*n_block_cost=*/(size_t) m * 2, &m_chunk_n_rows, &n_chunk_n_cols, &vtcm_used)) {
        FARF(HIGH, "hmx-mm-q: VTCM too small : m %d k %d n %d budget %zu", m, k, n, vtcm_budget);
        return -1;
    }

    const size_t weight_area_size = hex_align_up(n_chunk_n_cols * row_stride,   HMX_FP16_TILE_SIZE);
    const size_t act_area_size    = hex_align_up(m_chunk_n_rows * vec_dot_size, HMX_FP16_TILE_SIZE);
    const size_t output_area_size = hex_align_up(m_chunk_n_rows * n_chunk_n_cols * sizeof(__fp16), HMX_FP16_TILE_SIZE);

    size_t scratch0_size, scratch1_size, scratch2_size;
    scratch0_size = hex_align_up(n_chunk_n_cols * vec_dot_size, HMX_FP16_TILE_SIZE);  // dequant buf 0
    scratch1_size = scratch0_size;                                                    // dequant buf 1
    scratch2_size = output_area_size;                                                 // output  buf 1

    uint8_t *vtcm_ptr        = (uint8_t *) ctx->vtcm_base;
    __fp16  *vtcm_weight     = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, weight_area_size);
    __fp16  *vtcm_activation = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, act_area_size);
    __fp16  *vtcm_output     = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, output_area_size);
    void    *vtcm_scratch0   = vtcm_seq_alloc(&vtcm_ptr, scratch0_size);
    void    *vtcm_scratch1   = vtcm_seq_alloc(&vtcm_ptr, scratch1_size);
    void    *vtcm_scratch2   = scratch2_size ? vtcm_seq_alloc(&vtcm_ptr, scratch2_size) : NULL;
    __fp16  *vtcm_scales     = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, 256);
    void    *vtcm_out_stage  = vtcm_seq_alloc(&vtcm_ptr, ctx->n_threads * n_chunk_n_cols * HMX_FP16_TILE_N_ROWS * sizeof(__fp16));
    float   *vtcm_out_rows   = (float *) vtcm_seq_alloc(&vtcm_ptr, m_chunk_n_rows * n_chunk_n_cols * sizeof(float));

    vtcm_used = vtcm_ptr - (uint8_t *) ctx->vtcm_base;
    if (vtcm_used > vtcm_budget) {
        FARF(ERROR, "hmx-mm-q: VTCM overflow: used %zu budget %zu", vtcm_used, vtcm_budget);
        return -1;
    }

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));  // scale: 1.0, bias: 0.0 in FP16

    FARF(HIGH, "hmx-mm-q: standard : m %d k %d n %d wtype %d mc %zu nc %zu vtcm %zu/%zu",
         m, k, n, weight_type, m_chunk_n_rows, n_chunk_n_cols, vtcm_used, vtcm_budget);

    TIMER_DEFINE(activation_load);
    TIMER_DEFINE(weight_load);
    TIMER_DEFINE(hmx_core);
    TIMER_DEFINE(output_store);

    TIMER_DEFINE(total);
    TIMER_START(total);

    // 4-stage pipeline: DMA load (A), dequantize (B), HMX matmul (C), store (D)
    // HMX compute (C) runs on dedicated worker thread, overlapping with HVX stages (B, D).

    // A --> B: vtcm_qweight, 1 buffer
    // B --> C: vtcm_weight0/vtcm_weight1, 2 buffers
    // C --> D: vtcm_output0/vtcm_output1, 2 buffers

    // Async timeline (C overlaps B+D):
    //   main+HVX:   [A0][Act][B0][A1][sub C0][B1‖C0][A2][wait,sub C1][D0+B2‖C1][wait,sub C2][D1‖C2][wait][D2]
    //   HMX queue:                   [████ C0 ████████][████ C1 ████████████][████ C2 ████████]

    int n_chunk_cnt = hmx_ceil_div(n, n_chunk_n_cols);
    hmx_matmul_job_t job_slots[2];  // persistent double-buffered job descriptors

    for (size_t mr = 0; mr < m; mr += m_chunk_n_rows) {
        const size_t n_rows = hex_smin(m - mr, m_chunk_n_rows);

        void *vtcm_qweight        = vtcm_weight;
        void *vtcm_weight_bufs[2] = { vtcm_scratch0, vtcm_scratch1 };
        void *vtcm_output_bufs[2] = { vtcm_output,   vtcm_scratch2 };

        // The F32 rows go by DMA into the dequant buffers, idle until B_0, when they fit there: HVX converts them from
        // VTCM instead of DDR, and A_0 (pushed after them, the queue is shared) overlaps the conversion
        const float *activation_chunk = activation + mr * k;
        const size_t f32_row_bytes    = (size_t) k * sizeof(float);
        const bool   act_in_vtcm      = n_rows * f32_row_bytes <= scratch0_size + scratch1_size;
        if (act_in_vtcm) {
            dma_queue_push(ctx->dma[0], dma_make_ptr(vtcm_scratch0, activation_chunk), f32_row_bytes, f32_row_bytes,
                           f32_row_bytes, n_rows);
        }

        // prologue: A0
        const size_t n_cols_A0 = hex_smin(n - 0 * n_chunk_n_cols, n_chunk_n_cols);
        hmx_q_chunk_half_dma_push(ctx, vtcm_qweight, permuted_weight, row_stride, n, n_chunk_n_cols, 0, 0);
        hmx_q_chunk_half_dma_push(ctx, vtcm_qweight, permuted_weight, row_stride, n, n_chunk_n_cols, 0, 1);

        if (act_in_vtcm) {
            dma_queue_pop(ctx->dma[0]);
            activation_chunk = (const float *) vtcm_scratch0;
        } else {
            hex_l2flush((void *) activation_chunk, n_rows * f32_row_bytes);
        }
        {
            activation_transfer_task_state_t st = { vtcm_activation, activation_chunk, 0, (int) n_rows, 0, k, k };
            worker_pool_run_func(ctx->worker_pool, transfer_activation_weight_tiles_worker_fn, &st, ctx->n_threads);
        }

        // prologue: B0 (with A1), submit C0 (async), B1 (with A2, overlaps C0)
        {
            hmx_q_dequant_chunk(ctx, vtcm_weight_bufs[0], vtcm_qweight, permuted_weight, row_stride, n, n_chunk_n_cols, 0,
                                k, weight_type, n_k_tiles, n_k_tiles_div, dequant_worker_fn, NULL);

            // submit C0 (non-blocking — HMX worker executes in parallel)
            hmx_matmul_job_init(&job_slots[0], (__fp16 *) vtcm_output_bufs[0], (__fp16 *) vtcm_weight_bufs[0],
                                (__fp16 *) vtcm_activation, vtcm_scales,
                                hmx_ceil_div(n_cols_A0, HMX_FP16_TILE_N_COLS),
                                hmx_ceil_div(n_rows, HMX_FP16_TILE_N_ROWS), k / HMX_FP16_TILE_N_ROWS);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job_slots[0]));

            // B1: (runs in parallel with C0 on HMX worker)
            if (1 < n_chunk_cnt) {
                hmx_q_dequant_chunk(ctx, vtcm_weight_bufs[1], vtcm_qweight, permuted_weight, row_stride, n, n_chunk_n_cols,
                                    1, k, weight_type, n_k_tiles, n_k_tiles_div, dequant_worker_fn, NULL);
            }
        }

        // main loop: wait C_i → submit C_{i+1} → D_i + B_{i+2} (parallel with C_{i+1})
        for (int i = 0; i < n_chunk_cnt; ++i) {
            const size_t nc    = i * n_chunk_n_cols;
            const size_t nc_p1 = nc + 1 * n_chunk_n_cols;

            const size_t n_cols    = hex_smin(n - nc, n_chunk_n_cols);
            const size_t n_cols_p1 = hex_smin(n - nc_p1, n_chunk_n_cols);

            // wait C_i: block until prologue/previous C completes
            hmx_queue_pop(ctx->hmx_queue);

            // submit C_{i+1} (non-blocking, overlaps with D_i + B_{i+2} below)
            // job_slots[(i+1)%2] is safe: C_i just completed, freeing slot i%2's
            // counterpart — and (i+1)%2 was last used by C_{i-1} which completed
            // before C_i was submitted.
            if (i + 1 < n_chunk_cnt) {
                hmx_matmul_job_init(&job_slots[(i + 1) % 2], (__fp16 *) vtcm_output_bufs[(i + 1) % 2],
                                    (__fp16 *) vtcm_weight_bufs[(i + 1) % 2], (__fp16 *) vtcm_activation,
                                    vtcm_scales, hmx_ceil_div(n_cols_p1, HMX_FP16_TILE_N_COLS),
                                    hmx_ceil_div(n_rows, HMX_FP16_TILE_N_ROWS), k / HMX_FP16_TILE_N_ROWS);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job_slots[(i + 1) % 2]));
            }

            // D_i: the output as F32 rows in VTCM, then by DMA to DDR, with B_{i+2} (multi-thread HVX, parallel with
            // C_{i+1}). The DMA of D_{i-1} is done and is the oldest entry of the queue.
            if (i > 0) {
                dma_queue_pop(ctx->dma[0]);
            }
            const hmx_q_out_t out = {
                { (const __fp16 *) vtcm_output_bufs[i % 2], vtcm_out_stage, vtcm_out_rows, (int) n_rows, (int) n_cols,
                  (int) n_cols, 1, 0, 0 },
                dst + (mr * n + nc), n * sizeof(float)
            };
            if (i + 2 < n_chunk_cnt) {
                hmx_q_dequant_chunk(ctx, vtcm_weight_bufs[(i + 2) % 2], vtcm_qweight, permuted_weight, row_stride, n,
                                    n_chunk_n_cols, i + 2, k, weight_type, n_k_tiles, n_k_tiles_div, dequant_worker_fn,
                                    &out);
            } else {
                worker_pool_run_func(ctx->worker_pool, transfer_output_transposed_worker_fn, (void *) &out.ost,
                                     ctx->n_threads);
                hmx_q_out_dma_push(ctx, &out);
            }
        }
        dma_queue_pop(ctx->dma[0]);  // D of the last chunk
    }

    TIMER_STOP(total);

#if defined(ENABLE_PROFILE_TIMERS)
    FARF(HIGH, "hex-mm-q: %lld us : m %d k %d n %d", TIMER_US(total), m, k, n);
    if (!use_pipeline) {
        FARF(HIGH, "  activation_load: %lld us, weight_load: %lld us, hmx_core: %lld us, output_store: %lld us",
             TIMER_US(activation_load), TIMER_US(weight_load), TIMER_US(hmx_core), TIMER_US(output_store));
        size_t weight_size = (size_t)n * row_stride;
        float  bandwidth   = 1e-3f * weight_size / (float)TIMER_US(weight_load);
        FARF(HIGH, "  weight load bandwidth: %.2f GB/s", bandwidth);
    }
#endif

    return 0;
}

//

typedef struct {
    __fp16 *       dst;
    const __fp16 * src;
    int            n_cols;
    int            k;
} hmx_interleave_rows_args_t;

// B: the F16 weight rows as HMX activation rows (HMX computes W x A^T), like the dequantized quantized weights: one
// vshuff interleaves a row pair per k for two k tiles. A task is a 32 row x 64 k block; n_cols is a multiple of 32.
static void hmx_f16_weight_rows_worker_fn(unsigned int n, unsigned int i, void *data) {
    const hmx_interleave_rows_args_t *args = (const hmx_interleave_rows_args_t *) data;

    const int n_k_tiles = args->k / HMX_FP16_TILE_N_COLS;
    const int n_k_pairs = hmx_ceil_div(n_k_tiles, 2);
    const int n_tasks   = args->n_cols / HMX_FP16_TILE_N_ROWS * n_k_pairs;
    const int t_end     = n_tasks * (i + 1) / n;

    for (int t = n_tasks * i / n; t < t_end; ++t) {
        const int                ct  = t / n_k_pairs;
        const int                kt  = t % n_k_pairs * 2;
        const __fp16 *restrict   src = args->src + ct * HMX_FP16_TILE_N_ROWS * args->k + kt * HMX_FP16_TILE_N_COLS;
        HVX_Vector *restrict     dst = (HVX_Vector *) (args->dst + (ct * n_k_tiles + kt) * HMX_FP16_TILE_N_ELMS);
        const bool               two = kt + 1 < n_k_tiles;
        for (int r = 0; r < HMX_FP16_TILE_N_ROWS / 2; ++r) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(hvx_vmemu(src + (2 * r + 1) * args->k), hvx_vmemu(src + 2 * r * args->k), -2);
            dst[r] = Q6_V_lo_W(p);
            if (two) {
                dst[r + 16] = Q6_V_hi_W(p);
            }
        }
    }
}

// HMX job of the F16 path: one weight chunk (the HMX activation operand) times the activations (the HMX weight
// operand) of every head of the group
typedef struct {
    __fp16 *       output;
    const __fp16 * weight;
    const __fp16 * activation;
    const __fp16 * scales;
    int            n_weight_tiles;
    int            n_act_tiles;
    int            n_dot_tiles;
    int            n_group;
    size_t         act_gstride;  // elements between the heads in VTCM
    size_t         out_gstride;
} hmx_f16_job_t;

static void hmx_f16_job_fn(void * data) {
    const hmx_f16_job_t * job = (const hmx_f16_job_t *) data;
    for (int g = 0; g < job->n_group; ++g) {
        core_dot_chunk_fp16(job->output + g * job->out_gstride, job->weight, job->activation + g * job->act_gstride,
                            job->scales, job->n_weight_tiles, job->n_act_tiles, job->n_dot_tiles);
    }
}

static void hmx_f16_weight_dma_push(struct htp_context *ctx, void *vtcm_dst, const __fp16 *weight, int weight_stride,
                                    int k, int n, int n_chunk_n_cols, int j) {
    const int c0 = j * n_chunk_n_cols;
    // 2D DMA (n_cols rows x k fp16) to avoid 16-bit roiwidth overflow; the rows can be strided
    dma_queue_push(ctx->dma[0], dma_make_ptr(vtcm_dst, weight + (size_t) c0 * weight_stride), k * sizeof(__fp16),
                   weight_stride * sizeof(__fp16), k * sizeof(__fp16), hex_smin(n - c0, n_chunk_n_cols));
}

// B_j: wait for weight chunk j, bring it into tiles on all threads, then load chunk j + 2 into its DMA buffer
static void hmx_f16_weight_chunk(struct htp_context *ctx, __fp16 *vtcm_tiles, void * const *vtcm_dma,
                                 const __fp16 *weight, int weight_stride, int k, int n, int n_chunk_n_cols, int j) {
    dma_queue_pop(ctx->dma[0]);
    hmx_interleave_rows_args_t iargs = { vtcm_tiles, (const __fp16 *) vtcm_dma[j % 2],
                                         hex_smin(n - j * n_chunk_n_cols, n_chunk_n_cols), k };
    worker_pool_run_func(ctx->worker_pool, hmx_f16_weight_rows_worker_fn, &iargs, ctx->n_threads);
    if ((j + 2) * n_chunk_n_cols < n) {
        hmx_f16_weight_dma_push(ctx, vtcm_dma[j % 2], weight, weight_stride, k, n, n_chunk_n_cols, j + 2);
    }
}

typedef struct {
    output_transpose_state_t   *ost;
    hmx_interleave_rows_args_t *iargs;
} hmx_f16_out_weight_t;

static void hmx_f16_out_weight_worker_fn(unsigned int n, unsigned int i, void *data) {
    hmx_f16_out_weight_t *st = (hmx_f16_out_weight_t *) data;
    transfer_output_transposed_worker_fn(n, i, st->ost);
    hmx_f16_weight_rows_worker_fn(n, i, st->iargs);
}

// F16 weights x F32 activations of n_group heads that share the weights (GQA heads, CFG batch). HMX computes
// W x A^T, as in the quantized path: the weight rows are HMX activation rows (a row pair vshuff, no transpose), the
// activations and the output are transposed in registers. The weights are loaded once per m chunk and go by n
// chunks through a pipeline: DMA (A), tiles on the HVX threads (B), HMX for all heads on the HMX queue (C), output
// to DDR on the HVX threads (D). C_j overlaps D_(j-1) and B_(j+1); the DMA of chunk j + 2 overlaps both.
static int hmx_matmul_f16_f32_group(struct htp_context *ctx, float *dst, const float *activation,
                                    const __fp16 *weight, int m, int k, int n, int act_stride, int weight_stride,
                                    int dst_stride, int n_group, size_t act_gstride, size_t dst_gstride,
                                    const float *bias, const float *gate, size_t gate_nb2,
                                    const float *res, int res_stride, size_t res_gstride,
                                    bool apply_gelu) {
    const size_t vtcm_budget  = ctx->vtcm_size;
    const size_t vec_dot_size = k * sizeof(__fp16);

    // When the activation has a large stride (e.g. permuted Q tensor with act_stride >> k), HVX vector loads from
    // strided DDR thrash L2 cache: 2D DMA gathers the strided rows into a contiguous F32 VTCM block first.
    const bool   use_dma_activation = (act_stride > k);
    const size_t f32_scratch_per_m  = use_dma_activation ? (size_t) k * sizeof(float) : 0;
    const size_t bias_vtcm_sz       = bias ? hex_align_up((size_t) n * sizeof(float), HMX_FP16_TILE_SIZE) : 0;
    const size_t gate_vtcm_sz       = gate ? hex_align_up((size_t) n_group * (size_t) n * sizeof(float), HMX_FP16_TILE_SIZE) : 0;
    const size_t res_per_m          = res  ? (size_t) n_group * (size_t) n * sizeof(float) : 0;

    size_t m_chunk_n_rows = 0, n_chunk_n_cols = 0, vtcm_used = 0;
    if (hmx_compute_chunks(vtcm_budget, /*overhead=*/256 + 13 * HMX_FP16_TILE_SIZE + bias_vtcm_sz + gate_vtcm_sz,
                           /*per_n=*/4 * vec_dot_size + ctx->n_threads * HMX_FP16_TILE_N_ROWS * sizeof(__fp16),  // 2 DMA + 2 tile buffers + output stage
                           /*per_m=*/n_group * vec_dot_size + f32_scratch_per_m + res_per_m,  // A + optional F32 scratch + residual
                           /*per_mn=*/n_group * (2 * sizeof(__fp16) + sizeof(float)),       // 2 output buffers + F32 output rows
                           hex_align_up(m, HMX_FP16_TILE_N_ROWS), n,
                           /*m_block_cost=*/(size_t) n,
                           /*n_block_cost=*/(size_t) m, &m_chunk_n_rows, &n_chunk_n_cols, &vtcm_used) != 0) {
        FARF(HIGH, "%s: VTCM too small (m=%d k=%d n=%d group=%d budget=%zu)", __func__, m, k, n, n_group, vtcm_budget);
        return -1;
    }
    // at least four chunks, so that the stages overlap
    n_chunk_n_cols = hex_smin(n_chunk_n_cols, hex_align_up(hmx_ceil_div(n, 4), HMX_FP16_TILE_N_COLS));

    const size_t act_head_size = m_chunk_n_rows * k;  // elements; m_chunk_n_rows is a multiple of 32
    const size_t out_head_size = m_chunk_n_rows * n_chunk_n_cols;
    const size_t weight_size   = hex_align_up(n_chunk_n_cols * vec_dot_size, HMX_FP16_TILE_SIZE);
    const size_t output_size   = hex_align_up(n_group * out_head_size * sizeof(__fp16), HMX_FP16_TILE_SIZE);

    uint8_t *vtcm_ptr        = (uint8_t *) ctx->vtcm_base;
    void    *vtcm_dma[2]     = { vtcm_seq_alloc(&vtcm_ptr, weight_size), vtcm_seq_alloc(&vtcm_ptr, weight_size) };
    __fp16  *vtcm_tiles[2]   = { (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, weight_size),
                                 (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, weight_size) };
    __fp16  *vtcm_output[2]  = { (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, output_size),
                                 (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, output_size) };
    __fp16  *vtcm_activation = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr,
                                   hex_align_up(n_group * act_head_size * sizeof(__fp16), HMX_FP16_TILE_SIZE));
    __fp16  *vtcm_scales     = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, 256);
    void    *vtcm_out_stage  = vtcm_seq_alloc(&vtcm_ptr, ctx->n_threads * n_chunk_n_cols * HMX_FP16_TILE_N_ROWS * sizeof(__fp16));
    float   *vtcm_out_rows   = (float *) vtcm_seq_alloc(&vtcm_ptr,
                                   hex_align_up(n_group * out_head_size * sizeof(float), HMX_FP16_TILE_SIZE));
    float   *vtcm_bias       = bias ? (float *) vtcm_seq_alloc(&vtcm_ptr, bias_vtcm_sz) : NULL;
    float   *vtcm_gate       = gate ? (float *) vtcm_seq_alloc(&vtcm_ptr, gate_vtcm_sz) : NULL;
    float   *vtcm_res_all    = res  ? (float *) vtcm_seq_alloc(&vtcm_ptr,
                                   hex_align_up(m_chunk_n_rows * res_per_m, HMX_FP16_TILE_SIZE)) : NULL;
    float   *vtcm_f32_act    = use_dma_activation ? (float *) vtcm_seq_alloc(&vtcm_ptr,
                                   hex_align_up(m_chunk_n_rows * f32_scratch_per_m, HMX_FP16_TILE_SIZE)) : NULL;
    if ((size_t) (vtcm_ptr - (uint8_t *) ctx->vtcm_base) > vtcm_budget) {
        FARF(ERROR, "%s: vtcm overflow: used=%zu limit=%zu", __func__, (size_t) (vtcm_ptr - (uint8_t *) ctx->vtcm_base),
             vtcm_budget);
        return -1;
    }

    if (vtcm_bias) {
        dma_queue_push(ctx->dma[0], dma_make_ptr(vtcm_bias, bias), (size_t) n * sizeof(float), 0, (size_t) n * sizeof(float), 1);
    }
    if (vtcm_gate) {
        for (int g = 0; g < n_group; ++g) {
            const float *gp = (const float *) ((const uint8_t *) gate + (size_t) g * gate_nb2);
            dma_queue_push(ctx->dma[0], dma_make_ptr(vtcm_gate + (size_t) g * n, gp),
                           (size_t) n * sizeof(float), 0, (size_t) n * sizeof(float), 1);
        }
    }

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));  // scale: 1.0, bias: 0.0 in FP16

    if (vtcm_bias) {
        dma_queue_pop(ctx->dma[0]);
    }
    if (vtcm_gate) {
        for (int g = 0; g < n_group; ++g) {
            dma_queue_pop(ctx->dma[0]);
        }
    }

    FARF(HIGH, "%s: m=%d k=%d n=%d group=%d mc=%zu nc=%zu vtcm=%zu/%zu", __func__, m, k, n, n_group, m_chunk_n_rows,
         n_chunk_n_cols, (size_t) (vtcm_ptr - (uint8_t *) ctx->vtcm_base), vtcm_budget);

    const int     n_chunk_cnt = hmx_ceil_div(n, n_chunk_n_cols);
    hmx_f16_job_t jobs[2];

    for (size_t mr = 0; mr < m; mr += m_chunk_n_rows) {
        const size_t n_rows          = hex_smin(m - mr, m_chunk_n_rows);
        const size_t res_all_gstride = n_rows * (size_t) n;
        const size_t f32_row_bytes   = (size_t) k * sizeof(float);

        // The F32 rows of all heads go by DMA into the tile buffers, idle until B_0, when they fit there: HVX reads
        // them from VTCM instead of cold DDR, and A_0, A_1 (pushed after them, the queue is shared) overlap the
        // conversion. Else HVX reads them from DDR, or strided rows from one head at a time in the F32 scratch.
        if (vtcm_res_all) {
            for (int g = 0; g < n_group; ++g) {
                dma_queue_push(ctx->dma[0],
                               dma_make_ptr(vtcm_res_all + g * res_all_gstride,
                                            res + g * res_gstride + mr * res_stride),
                               (size_t) n * sizeof(float), (size_t) res_stride * sizeof(float),
                               (size_t) n * sizeof(float), n_rows);
            }
        }
        const bool act_in_tiles = n_group * n_rows * f32_row_bytes <= 2 * weight_size;
        if (act_in_tiles) {
            for (int g = 0; g < n_group; ++g) {
                dma_queue_push(ctx->dma[0], dma_make_ptr((float *) vtcm_tiles[0] + g * n_rows * k,
                                                         activation + g * act_gstride + mr * act_stride),
                               f32_row_bytes, (size_t) act_stride * sizeof(float), f32_row_bytes, n_rows);
            }
        }
        if (act_in_tiles || !use_dma_activation) {
            for (int j = 0; j < 2 && j < n_chunk_cnt; ++j) {
                hmx_f16_weight_dma_push(ctx, vtcm_dma[j], weight, weight_stride, k, n, n_chunk_n_cols, j);
            }
        }
        if (vtcm_res_all) {
            for (int g = 0; g < n_group; ++g) {
                dma_queue_pop(ctx->dma[0]);
            }
        }
        if (act_in_tiles) {
            for (int g = 0; g < n_group; ++g) {
                dma_queue_pop(ctx->dma[0]);
            }
            activation_group_state_t ag = { vtcm_activation, (const float *) vtcm_tiles[0], (int) n_rows, k, k,
                                            n_group, n_rows * (size_t) k, act_head_size };
            worker_pool_run_func(ctx->worker_pool, transfer_activation_group_worker_fn, &ag, ctx->n_threads);
        } else {
            for (int g = 0; g < n_group; ++g) {
                const float *activation_chunk = activation + g * act_gstride + mr * act_stride;
                int          k_stride         = act_stride;
                if (use_dma_activation) {
                    dma_queue_push(ctx->dma[0], dma_make_ptr(vtcm_f32_act, activation_chunk), f32_row_bytes,
                                   (size_t) act_stride * sizeof(float), f32_row_bytes, n_rows);
                    dma_queue_pop(ctx->dma[0]);
                    activation_chunk = vtcm_f32_act;
                    k_stride         = k;
                } else {
                    hex_l2flush((void *) activation_chunk, n_rows * (size_t) act_stride * sizeof(float));
                }
                activation_transfer_task_state_t st = { vtcm_activation + g * act_head_size, activation_chunk, 0,
                                                        (int) n_rows, 0, k, k_stride };
                worker_pool_run_func(ctx->worker_pool, transfer_activation_weight_tiles_worker_fn, &st, ctx->n_threads);
            }
        }
        if (!act_in_tiles && use_dma_activation) {
            for (int j = 0; j < 2 && j < n_chunk_cnt; ++j) {
                hmx_f16_weight_dma_push(ctx, vtcm_dma[j], weight, weight_stride, k, n, n_chunk_n_cols, j);
            }
        }

        // B_0, submit C_0, B_1 (overlaps C_0)
        for (int j = 0; j < 2 && j < n_chunk_cnt; ++j) {
            hmx_f16_weight_chunk(ctx, vtcm_tiles[j], vtcm_dma, weight, weight_stride, k, n, n_chunk_n_cols, j);
            if (j == 0) {
                jobs[0] = (hmx_f16_job_t) { vtcm_output[0], vtcm_tiles[0], vtcm_activation, vtcm_scales,
                                            hex_smin(n, n_chunk_n_cols) / HMX_FP16_TILE_N_COLS,
                                            hmx_ceil_div(n_rows, HMX_FP16_TILE_N_ROWS), k / 32, n_group,
                                            act_head_size, out_head_size };
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_job_fn, &jobs[0]));
            }
        }

        // wait C_i, submit C_(i+1), D_i and B_(i+2) (overlap C_(i+1)), all DMA on ctx->dma[0]
        for (int i = 0; i < n_chunk_cnt; ++i) {
            const int nc = i * n_chunk_n_cols;

            hmx_queue_pop(ctx->hmx_queue);

            if (i + 1 < n_chunk_cnt) {
                jobs[(i + 1) % 2] = jobs[i % 2];
                jobs[(i + 1) % 2].output      = vtcm_output[(i + 1) % 2];
                jobs[(i + 1) % 2].weight      = vtcm_tiles[(i + 1) % 2];
                jobs[(i + 1) % 2].n_weight_tiles = hex_smin(n - nc - n_chunk_n_cols, n_chunk_n_cols) /
                                                   HMX_FP16_TILE_N_COLS;
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_job_fn, &jobs[(i + 1) % 2]));
            }

            const bool has_b = (i + 2 < n_chunk_cnt);
            if (has_b) {
                dma_queue_pop(ctx->dma[0]);  // A_(i+2)
            }
            if (i > 0) {
                for (int g = 0; g < n_group; ++g) {
                    dma_queue_pop(ctx->dma[0]);  // D_(i-1)
                }
            }

            const int    n_cols           = hex_smin(n - nc, (int) n_chunk_n_cols);
            const size_t out_rows_gstride = n_rows * (size_t) n_cols;
            output_transpose_state_t ost  = { vtcm_output[i % 2], vtcm_out_stage, vtcm_out_rows,
                                              (int) n_rows, n_cols, n_cols, n_group,
                                              out_head_size, out_rows_gstride,
                                              vtcm_bias ? (vtcm_bias + nc) : NULL,
                                              vtcm_gate ? (vtcm_gate + nc) : NULL, (size_t) n,
                                              vtcm_res_all ? (vtcm_res_all + nc) : NULL, n, res_all_gstride,
                                              apply_gelu };
            if (has_b) {
                hmx_interleave_rows_args_t iargs = {
                    vtcm_tiles[i % 2], (const __fp16 *) vtcm_dma[(i + 2) % 2],
                    hex_smin(n - (i + 2) * (int) n_chunk_n_cols, (int) n_chunk_n_cols), k
                };
                hmx_f16_out_weight_t ow = { &ost, &iargs };
                worker_pool_run_func(ctx->worker_pool, hmx_f16_out_weight_worker_fn, &ow, ctx->n_threads);
            } else {
                worker_pool_run_func(ctx->worker_pool, transfer_output_transposed_worker_fn, &ost, ctx->n_threads);
            }

            for (int g = 0; g < n_group; ++g) {
                dma_queue_push(ctx->dma[0],
                               dma_make_ptr(dst + g * dst_gstride + mr * dst_stride + nc,
                                            vtcm_out_rows + g * out_rows_gstride),
                               (size_t) dst_stride * sizeof(float),
                               (size_t) n_cols * sizeof(float),
                               (size_t) n_cols * sizeof(float), n_rows);
            }

            if (i + 4 < n_chunk_cnt) {
                hmx_f16_weight_dma_push(ctx, vtcm_dma[(i + 2) % 2], weight, weight_stride, k, n, n_chunk_n_cols,
                                        i + 4);
            }
        }
        for (int g = 0; g < n_group; ++g) {
            dma_queue_pop(ctx->dma[0]);  // D of last chunk
        }
    }

    return 0;
}

static inline int hmx_matmul_batch_r2(const hmx_matmul_f16_f32_batched_params_t *params) {
    return params->ne02 > 0 ? params->ne12 / params->ne02 : 1;
}

static inline int hmx_matmul_batch_r3(const hmx_matmul_f16_f32_batched_params_t *params) {
    return params->ne03 > 0 ? params->ne13 / params->ne03 : 1;
}

static inline const __fp16 *hmx_matmul_weight_batch_ptr(const hmx_matmul_f16_f32_batched_params_t *params,
                                                        int dst_b2, int dst_b3) {
    const int r2 = hmx_matmul_batch_r2(params);
    const int r3 = hmx_matmul_batch_r3(params);
    return (const __fp16 *) ((const uint8_t *) params->permuted_weight +
                             (size_t) (dst_b2 / r2) * params->src0_nb2 +
                             (size_t) (dst_b3 / r3) * params->src0_nb3);
}

static inline const float *hmx_matmul_activation_batch_ptr(const hmx_matmul_f16_f32_batched_params_t *params,
                                                           int dst_b2, int dst_b3) {
    return (const float *) ((const uint8_t *) params->activation +
                            (size_t) dst_b2 * params->src1_nb2 +
                            (size_t) dst_b3 * params->src1_nb3);
}

static inline float *hmx_matmul_dst_batch_ptr(const hmx_matmul_f16_f32_batched_params_t *params,
                                              int dst_b2, int dst_b3) {
    return (float *) ((uint8_t *) params->dst +
                      (size_t) dst_b2 * params->dst_nb2 +
                      (size_t) dst_b3 * params->dst_nb3);
}

static int hmx_matmul_f16_f32_batched_legacy(struct htp_context *ctx,
                                                      const hmx_matmul_f16_f32_batched_params_t *params) {
    int ret = 0;
    for (int b3 = 0; b3 < params->ne13 && ret == 0; ++b3) {
        for (int b2 = 0; b2 < params->ne12 && ret == 0; ++b2) {
            const float *gate_p = params->gate ? (const float *) ((const uint8_t *) params->gate + (size_t) b2 * params->gate_nb2) : NULL;
            const float *res_p  = params->res  ? (const float *) ((const uint8_t *) params->res  + (size_t) b2 * params->res_nb2 + (size_t) b3 * params->res_nb3) : NULL;
            ret = hmx_matmul_f16_f32_group(ctx, hmx_matmul_dst_batch_ptr(params, b2, b3),
                                           hmx_matmul_activation_batch_ptr(params, b2, b3),
                                           hmx_matmul_weight_batch_ptr(params, b2, b3),
                                           params->m, params->k, params->n,
                                           params->act_stride, params->weight_stride, params->dst_stride,
                                           1, 0, 0,
                                           params->bias, gate_p, 0, res_p, params->res_stride, 0,
                                           params->apply_gelu);
        }
    }
    return ret;
}

int hmx_matmul_f16_f32_batched(struct htp_context *ctx, const hmx_matmul_f16_f32_batched_params_t *params) {
    if (!ctx || !params || !params->dst || !params->activation || !params->permuted_weight) { return -1; }
    if (!params->m || !params->k || !params->n) { return -1; }
    if (params->act_stride < params->k || params->weight_stride < params->k || params->dst_stride < params->n) { return -1; }
    if (params->ne02 <= 0 || params->ne03 <= 0 || params->ne12 <= 0 || params->ne13 <= 0) { return -1; }
    if (params->ne12 % params->ne02 != 0 || params->ne13 % params->ne03 != 0) { return -1; }
    if (params->k % 32 != 0 || params->n % 32 != 0) { return -1; }

    if (!hex_is_aligned(params->dst, VLEN) ||
        !hex_is_aligned(params->activation, VLEN) ||
        !hex_is_aligned(params->permuted_weight, VLEN)) {
        return -1;
    }

    const int group_size = hmx_matmul_batch_r2(params);

    if (group_size <= 1) {
        FARF(HIGH, "%s: no dim2 GQA reuse (group=%d), using legacy batched loop", __func__, group_size);
        return hmx_matmul_f16_f32_batched_legacy(ctx, params);
    }

    // Grouped path: the q_heads sharing a kv_head (or the batch elements sharing one weight matrix) are one group
    // of hmx_matmul_f16_f32_group, which loads and interleaves the weights once for all of them
    for (int b3 = 0; b3 < params->ne13; ++b3) {
        for (int b2_base = 0; b2_base < params->ne12; b2_base += group_size) {
            const float *gate_p = params->gate ? (const float *) ((const uint8_t *) params->gate + (size_t) b2_base * params->gate_nb2) : NULL;
            const float *res_p  = params->res  ? (const float *) ((const uint8_t *) params->res  + (size_t) b2_base * params->res_nb2 + (size_t) b3 * params->res_nb3) : NULL;
            if (hmx_matmul_f16_f32_group(ctx, hmx_matmul_dst_batch_ptr(params, b2_base, b3),
                                         hmx_matmul_activation_batch_ptr(params, b2_base, b3),
                                         hmx_matmul_weight_batch_ptr(params, b2_base, b3), params->m, params->k,
                                         params->n, params->act_stride, params->weight_stride, params->dst_stride,
                                         group_size, params->src1_nb2 / sizeof(float),
                                         params->dst_nb2 / sizeof(float),
                                         params->bias, gate_p, params->gate_nb2,
                                         res_p, params->res_stride, params->res_nb2 / sizeof(float),
                                         params->apply_gelu) != 0) {
                FARF(HIGH, "%s: grouped path does not fit VTCM, falling back to legacy batched loop", __func__);
                return hmx_matmul_f16_f32_batched_legacy(ctx, params);
            }
        }
    }
    return 0;
}

int hmx_matmul_f16_f32(struct htp_context *ctx, float *restrict dst, const float *restrict activation,
                                const __fp16 *restrict permuted_weight, int m, int k, int n,
                                int act_stride, int weight_stride) {
    if (!dst || !activation || !permuted_weight || !m || !n || !k) { return -1; }
    if (act_stride < k || weight_stride < k) { return -1; }
    if (k % 32 != 0 || n % 32 != 0) { return -1; }

    if (!hex_is_aligned(dst, VLEN) || !hex_is_aligned(activation, VLEN) || !hex_is_aligned(permuted_weight, VLEN)) {
      return -1;
    }

    return hmx_matmul_f16_f32_group(ctx, dst, activation, permuted_weight, m, k, n, act_stride, weight_stride, n, 1, 0, 0,
                                    NULL, NULL, 0, NULL, 0, 0, false);
}
