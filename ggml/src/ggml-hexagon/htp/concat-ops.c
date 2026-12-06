#include "htp-ctx.h"
#include "htp-ops.h"
#include "hexagon_types.h"
#include "hexagon_protos.h"
#include "hvx_hexagon_protos.h"
#include "hex-dma.h"
#include "vtcm-utils.h"
#include "hvx-utils.h"
#include "hex-fastdiv.h"
#include <string.h>

struct htp_concat_context {
    struct htp_ops_context * octx;
    uint32_t dim;
    uint32_t nrows_per_thread;
    uint32_t outer;  // concat_contig: dst rows
    uint32_t row0;   // concat_contig: bytes of src0 in a dst row
    uint32_t row1;   // concat_contig: bytes of src1 in a dst row
    struct fastdiv_values div_ne0;
    struct fastdiv_values div_ne1;
    struct fastdiv_values div_ne2;
};

static void concat_2d_f32_transposed(unsigned int nth, unsigned int ith, void * data) {
    struct htp_concat_context * cctx = (struct htp_concat_context *) data;
    struct htp_ops_context * octx = cctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t src0_ne0 = src0->ne[0];
    const uint32_t src1_ne0 = src1->ne[0];
    const uint32_t ne1      = dst->ne[1];

    const uint32_t start_i = ith * cctx->nrows_per_thread;
    const uint32_t end_i   = (start_i + cctx->nrows_per_thread < ne1) ? (start_i + cctx->nrows_per_thread) : ne1;
    if (start_i >= end_i) return;

    dma_queue * q = octx->ctx->dma[ith];

    uint8_t * spad0_base = octx->src0_spad.data + ith * octx->src0_spad.size_per_thread;
    uint8_t * spad1_base = octx->src1_spad.data + ith * octx->src1_spad.size_per_thread;

    const uint32_t block_i = 32;
    const uint32_t spad1_stride = block_i * sizeof(float);

    int32_t offsets[32] __attribute__((aligned(128)));
    for(int k=0; k<32; k++) {
        offsets[k] = k * spad1_stride;
    }
    HVX_Vector vv = *(HVX_Vector*)offsets;
    const uint32_t src1_ne0_padded = hex_round_up(src1_ne0, 32);
    const uint32_t spad0_row_bytes = hex_round_up((src0_ne0 + src1_ne0_padded) * sizeof(float), VLEN);
    uint32_t mu = src1_ne0_padded * spad1_stride;

    for (uint32_t i = start_i; i < end_i; i += block_i) {
        uint32_t current_block_i = (end_i - i < block_i) ? (end_i - i) : block_i;

        uint32_t src1_width_bytes = current_block_i * sizeof(float);
        uint8_t * src1_ptr = (uint8_t *)src1->data + i * src1->nb[1];
        dma_queue_push(q, dma_make_ptr(spad1_base, src1_ptr), spad1_stride, src1->nb[0], src1_width_bytes, src1_ne0);

        uint32_t src0_row_bytes = src0_ne0 * sizeof(float);
        uint8_t * src0_ptr = (uint8_t *)src0->data + i * src0->nb[1];
        dma_queue_push(q, dma_make_ptr(spad0_base, src0_ptr), spad0_row_bytes, src0->nb[1], src0_row_bytes, current_block_i);

        dma_queue_pop(q); // src1

        HVX_Vector * vtcm_tmp = (HVX_Vector *)(spad1_base + src1_ne0_padded * spad1_stride);

        for (uint32_t j = 0; j < src1_ne0_padded; j += 32) {
            #pragma unroll(4)
            for (uint32_t ii = 0; ii < current_block_i; ii++) {
                size_t rt = (size_t)(spad1_base + j * spad1_stride + ii * sizeof(float));
                Q6_vgather_ARMVw(&vtcm_tmp[ii], rt, mu, vv);
                uint8_t * dst_ptr = spad0_base + ii * spad0_row_bytes + (src0_ne0 + j) * sizeof(float);
                hvx_vmemu(dst_ptr) = vtcm_tmp[ii];
            }
        }

        dma_queue_pop(q); // src0

        uint8_t * dst_ptr = (uint8_t *)dst->data + i * dst->nb[1];
        dma_queue_push(q, dma_make_ptr(dst_ptr, spad0_base), dst->nb[1], spad0_row_bytes, (src0_ne0 + src1_ne0) * sizeof(float), current_block_i);

        dma_queue_pop(q);
    }
}

static void concat_2d_f16_transposed(unsigned int nth, unsigned int ith, void * data) {
    struct htp_concat_context * cctx = (struct htp_concat_context *) data;
    struct htp_ops_context * octx = cctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t src0_ne0 = src0->ne[0];
    const uint32_t src1_ne0 = src1->ne[0];
    const uint32_t ne1      = dst->ne[1];

    const uint32_t start_i = ith * cctx->nrows_per_thread;
    const uint32_t end_i   = (start_i + cctx->nrows_per_thread < ne1) ? (start_i + cctx->nrows_per_thread) : ne1;
    if (start_i >= end_i) return;

    dma_queue * q = octx->ctx->dma[ith];

    uint8_t * spad0_base = octx->src0_spad.data + ith * octx->src0_spad.size_per_thread;
    uint8_t * spad1_base = octx->src1_spad.data + ith * octx->src1_spad.size_per_thread;

    const uint32_t block_i = 64;
    const uint32_t spad1_stride = block_i * sizeof(__fp16);

    int16_t offsets[64] __attribute__((aligned(128)));
    for(int k=0; k<64; k++) {
        offsets[k] = k * spad1_stride;
    }
    HVX_Vector vv = *(HVX_Vector*)offsets;
    const uint32_t src1_ne0_padded = hex_round_up(src1_ne0, 64);
    const uint32_t spad0_row_bytes = hex_round_up((src0_ne0 + src1_ne0_padded) * sizeof(__fp16), VLEN);
    uint32_t mu = src1_ne0_padded * spad1_stride;

    for (uint32_t i = start_i; i < end_i; i += block_i) {
        uint32_t current_block_i = (end_i - i < block_i) ? (end_i - i) : block_i;

        uint32_t src1_width_bytes = current_block_i * sizeof(__fp16);
        uint8_t * src1_ptr = (uint8_t *)src1->data + i * src1->nb[1];
        dma_queue_push(q, dma_make_ptr(spad1_base, src1_ptr), spad1_stride, src1->nb[0], src1_width_bytes, src1_ne0);

        uint32_t src0_row_bytes = src0_ne0 * sizeof(__fp16);
        uint8_t * src0_ptr = (uint8_t *)src0->data + i * src0->nb[1];
        dma_queue_push(q, dma_make_ptr(spad0_base, src0_ptr), spad0_row_bytes, src0->nb[1], src0_row_bytes, current_block_i);

        dma_queue_pop(q); // src1

        HVX_Vector * vtcm_tmp = (HVX_Vector *)(spad1_base + src1_ne0_padded * spad1_stride);

        for (uint32_t j = 0; j < src1_ne0_padded; j += 64) {
            #pragma unroll(4)
            for (uint32_t ii = 0; ii < current_block_i; ii++) {
                size_t rt = (size_t)(spad1_base + j * spad1_stride + ii * sizeof(__fp16));
                Q6_vgather_ARMVh(&vtcm_tmp[ii], rt, mu, vv);
                uint8_t * dst_ptr = spad0_base + ii * spad0_row_bytes + (src0_ne0 + j) * sizeof(__fp16);
                hvx_vmemu(dst_ptr) = vtcm_tmp[ii];
            }
        }

        dma_queue_pop(q); // src0

        uint8_t * dst_ptr = (uint8_t *)dst->data + i * dst->nb[1];
        dma_queue_push(q, dma_make_ptr(dst_ptr, spad0_base), dst->nb[1], spad0_row_bytes, (src0_ne0 + src1_ne0) * sizeof(__fp16), current_block_i);

        dma_queue_pop(q);
    }
}

// Copies n bytes with HVX. A long run goes in blocks, and the next block is prefetched into L2 while one is copied.
static inline void concat_copy(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    const uint32_t blk = 16384;
    for (; n > blk; n -= blk, dst += blk, src += blk) {
        hex_l2fetch(src + blk, MIN(n - blk, blk), blk, 1);
        hvx_copy_uu(dst, src, blk, 1);
    }
    hvx_copy_uu(dst, src, n, 1);
}

// src0, src1 and dst contiguous: a concat along any dim is a 2D copy. dst is `outer` rows (the dims above dim), each
// a src0 row (row0 bytes) followed by a src1 row (row1 bytes). Each thread copies an equal byte range of dst, so both
// many short rows and a few long rows spread over all threads, by DMA through two VTCM buffers.
static void concat_contig(unsigned int nth, unsigned int ith, void * data) {
    struct htp_concat_context * cctx = (struct htp_concat_context *) data;
    struct htp_ops_context *    octx = cctx->octx;

    const uint8_t * s0 = (const uint8_t *) octx->src[0]->data;
    const uint8_t * s1 = (const uint8_t *) octx->src[1]->data;
    uint8_t *       d  = (uint8_t *) octx->dst->data;

    const uint32_t row0  = cctx->row0;
    const uint32_t row1  = cctx->row1;
    const uint32_t row   = row0 + row1;
    const uint32_t total = cctx->outer * row;
    const uint32_t chunk = hex_round_up((total + nth - 1) / nth, VLEN);

    uint32_t       pos = MIN(ith * chunk, total);
    const uint32_t end = MIN(pos + chunk, total);
    if (pos >= end) return;

    dma_queue *    q      = octx->ctx->dma[ith];
    uint8_t *      base   = octx->src0_spad.data + ith * octx->src0_spad.size_per_thread;
    const uint32_t max_sz = (uint32_t) (octx->src0_spad.size_per_thread / 2);

    uint32_t r = pos / row;
    uint32_t o = pos - r * row;

    uint32_t        cur_pos = pos;
    uint32_t        cur_n   = 0;
    const uint8_t * cur_src = NULL;

    #define NEXT_SEG(p_, n_, sp_) do { \
        if (o < row0) { \
            (n_)  = MIN(MIN(row0 - o, end - pos), max_sz); \
            (sp_) = s0 + r * row0 + o; \
        } else { \
            (n_)  = MIN(MIN(row - o, end - pos), max_sz); \
            (sp_) = s1 + r * row1 + (o - row0); \
        } \
        (p_) = pos; \
        pos += (n_); \
        o   += (n_); \
        if (o == row) { o = 0; r++; } \
    } while (0)

    NEXT_SEG(cur_pos, cur_n, cur_src);
    int slot = 0;
    dma_queue_push(q, dma_make_ptr(base, cur_src), cur_n, cur_n, cur_n, 1);

    bool prev_store = false;
    for (;;) {
        if (prev_store) {
            dma_queue_pop(q);
        }
        dma_queue_pop(q);
        dma_queue_push(q, dma_make_ptr(d + cur_pos, base + slot * max_sz), cur_n, cur_n, cur_n, 1);
        prev_store = true;
        slot ^= 1;
        if (pos >= end) break;
        NEXT_SEG(cur_pos, cur_n, cur_src);
        dma_queue_push(q, dma_make_ptr(base + slot * max_sz, cur_src), cur_n, cur_n, cur_n, 1);
    }
    if (prev_store) {
        dma_queue_pop(q);
    }
    #undef NEXT_SEG
}

// dim 0 of src0, src1 and dst contiguous (nb[0] == type size), the other dims strided. Each thread copies a range of
// dst rows (i1, i2, i3). For dim 0 a dst row is a src0 row followed by a src1 row; for the other dims it is one row
// of src0 or src1.
static void concat_rows(unsigned int nth, unsigned int ith, void * data) {
    struct htp_concat_context * cctx = (struct htp_concat_context *) data;
    struct htp_ops_context * octx = cctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t dim       = cctx->dim;
    const uint32_t type_size = dst->nb[0];
    const uint32_t ne1       = dst->ne[1];
    const uint32_t ne2       = dst->ne[2];
    const uint32_t nrows     = ne1 * ne2 * dst->ne[3];

    const uint32_t r0 = MIN(ith * cctx->nrows_per_thread, nrows);
    const uint32_t r1 = MIN(r0 + cctx->nrows_per_thread, nrows);
    if (r0 >= r1) return;

    const uint32_t n0 = src0->ne[0] * type_size;
    const uint32_t n1 = src1->ne[0] * type_size;

    uint32_t i[4] = { 0, r0 % ne1, (r0 / ne1) % ne2, r0 / (ne1 * ne2) };

    for (uint32_t r = r0; r < r1; r++) {
        uint8_t * d = (uint8_t *) dst->data + i[1] * dst->nb[1] + i[2] * dst->nb[2] + i[3] * dst->nb[3];
        if (dim == 0) {
            concat_copy(d,      (const uint8_t *) src0->data + i[1] * src0->nb[1] + i[2] * src0->nb[2] + i[3] * src0->nb[3], n0);
            concat_copy(d + n0, (const uint8_t *) src1->data + i[1] * src1->nb[1] + i[2] * src1->nb[2] + i[3] * src1->nb[3], n1);
        } else {
            // pick the half by index, not by pointer: src0 and src1 are the same tensor in concat(x, x)
            uint32_t j[4] = { 0, i[1], i[2], i[3] };
            const struct htp_tensor * src = src0;
            if (j[dim] >= src0->ne[dim]) {
                j[dim] -= src0->ne[dim];
                src     = src1;
            }
            concat_copy(d, (const uint8_t *) src->data + j[1] * src->nb[1] + j[2] * src->nb[2] + j[3] * src->nb[3], n0);
        }
        if (++i[1] == ne1) {
            i[1] = 0;
            if (++i[2] == ne2) {
                i[2] = 0;
                i[3]++;
            }
        }
    }
}

static void concat_generic(unsigned int nth, unsigned int ith, void * data) {
    struct htp_concat_context * cctx = (struct htp_concat_context *) data;
    struct htp_ops_context * octx = cctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const int dim = cctx->dim;
    const uint32_t type_size = (dst->type == HTP_TYPE_F32 || dst->type == HTP_TYPE_I32) ? 4 : 2;

    const uint32_t ne[4] = {dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]};
    const uint32_t total_elements = ne[0] * ne[1] * ne[2] * ne[3];
    const uint32_t chunk_size = (total_elements + nth - 1) / nth;

    const uint32_t start_idx = MIN(ith * chunk_size, total_elements);
    const uint32_t end_idx   = MIN(start_idx + chunk_size, total_elements);

    // Naive scalar element-wise copy
    for (uint32_t idx = start_idx; idx < end_idx; idx++) {
        uint32_t idx_div_ne0 = fastdiv(idx, &cctx->div_ne0);
        uint32_t i0 = idx - idx_div_ne0 * ne[0];

        uint32_t idx_div_ne01 = fastdiv(idx_div_ne0, &cctx->div_ne1);
        uint32_t i1 = idx_div_ne0 - idx_div_ne01 * ne[1];

        uint32_t idx_div_ne012 = fastdiv(idx_div_ne01, &cctx->div_ne2);
        uint32_t i2 = idx_div_ne01 - idx_div_ne012 * ne[2];
        uint32_t i3 = idx_div_ne012;

        uint8_t * dst_ptr = (uint8_t *)dst->data + i3 * dst->nb[3] + i2 * dst->nb[2] + i1 * dst->nb[1] + i0 * dst->nb[0];

        uint32_t idx_dim = 0;
        if (dim == 0) idx_dim = i0;
        else if (dim == 1) idx_dim = i1;
        else if (dim == 2) idx_dim = i2;
        else if (dim == 3) idx_dim = i3;

        // pick the half by index, not by pointer: src0 and src1 are the same tensor in concat(x, x)
        const bool in1 = idx_dim >= src0->ne[dim];
        const struct htp_tensor * src = in1 ? src1 : src0;

        uint32_t s0 = i0;
        uint32_t s1 = i1;
        uint32_t s2 = i2;
        uint32_t s3 = i3;

        if (dim == 0 && in1) s0 -= src0->ne[0];
        if (dim == 1 && in1) s1 -= src0->ne[1];
        if (dim == 2 && in1) s2 -= src0->ne[2];
        if (dim == 3 && in1) s3 -= src0->ne[3];

        uint8_t * src_ptr = (uint8_t *)src->data + s3 * src->nb[3] + s2 * src->nb[2] + s1 * src->nb[1] + s0 * src->nb[0];

        if (type_size == 4) {
            *(float*)dst_ptr = *(float*)src_ptr;
        } else {
            *(__fp16*)dst_ptr = *(__fp16*)src_ptr;
        }
    }
}

static bool concat_is_contig(const struct htp_tensor * t, uint32_t type_size) {
    return t->nb[0] == type_size && t->nb[1] == t->ne[0] * t->nb[0] && t->nb[2] == t->ne[1] * t->nb[1] &&
           t->nb[3] == t->ne[2] * t->nb[2];
}

int op_concat(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    int dim = octx->op_params[0];

    bool is_2d = dst->ne[2] == 1 && dst->ne[3] == 1;

    const uint32_t type_size = (dst->type == HTP_TYPE_F32 || dst->type == HTP_TYPE_I32) ? 4 : 2;
    bool is_src1_transposed  = (src1->nb[0] > src1->nb[1]);
    bool is_src0_transposed  = (src0->nb[0] > src0->nb[1]);
    bool is_contig           = concat_is_contig(src0, type_size) && concat_is_contig(src1, type_size) &&
                               concat_is_contig(dst, type_size);
    bool is_rows             = src0->nb[0] == type_size && src1->nb[0] == type_size && dst->nb[0] == type_size;

    uint32_t n_threads = octx->n_threads;
    struct htp_concat_context cctx;
    cctx.octx = octx;
    cctx.dim = dim;
    cctx.div_ne0 = init_fastdiv_values(dst->ne[0]);
    cctx.div_ne1 = init_fastdiv_values(dst->ne[1]);
    cctx.div_ne2 = init_fastdiv_values(dst->ne[2]);

    void (*worker_func)(unsigned int, unsigned int, void *) = concat_generic;
    bool uses_dma = false;

    if (dim == 0 && is_2d && is_src1_transposed && !is_src0_transposed) {
        n_threads = MIN(dst->ne[1], n_threads);
        if (n_threads < 1) {
            n_threads = 1;
        }
        uint32_t block_i = (type_size == 4) ? 32 : 64;

        cctx.nrows_per_thread = hmx_ceil_div(dst->ne[1], n_threads);

        // Allocate VTCM
        uint32_t spad1_stride = block_i * type_size;

        uint32_t src1_ne0_padded = hex_round_up(src1->ne[0], block_i);
        uint32_t spad0_row_bytes = hex_round_up((src0->ne[0] + src1_ne0_padded) * type_size, VLEN);

        octx->src0_spad.size_per_thread = block_i * spad0_row_bytes;
        octx->src1_spad.size_per_thread = src1_ne0_padded * spad1_stride + block_i * VLEN;

        octx->src0_spad.size = n_threads * octx->src0_spad.size_per_thread;
        octx->src1_spad.size = n_threads * octx->src1_spad.size_per_thread;

        if (octx->src0_spad.size + octx->src1_spad.size > octx->ctx->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }

        octx->src0_spad.data = octx->ctx->vtcm_base;
        octx->src1_spad.data = octx->src0_spad.data + octx->src0_spad.size;

        if (type_size == 4) {
            worker_func = concat_2d_f32_transposed;
        } else {
            worker_func = concat_2d_f16_transposed;
        }
        uses_dma = true;
    } else if (is_contig) {
        cctx.outer = 1;
        cctx.row0  = type_size;
        cctx.row1  = type_size;
        for (int i = 0; i < HTP_OP_MAX_DIMS; i++) {
            if (i <= dim) {
                cctx.row0 *= src0->ne[i];
                cctx.row1 *= src1->ne[i];
            } else {
                cctx.outer *= dst->ne[i];
            }
        }
        const size_t slot_sz = MIN((size_t) 65536, hex_align_down(octx->ctx->vtcm_size / (2 * n_threads), VLEN));
        octx->src0_spad.size_per_thread = 2 * slot_sz;
        octx->src0_spad.size            = n_threads * octx->src0_spad.size_per_thread;
        octx->src0_spad.data            = octx->ctx->vtcm_base;
        worker_func = concat_contig;
        uses_dma    = true;
    } else if (is_rows) {
        cctx.nrows_per_thread = hmx_ceil_div(dst->ne[1] * dst->ne[2] * dst->ne[3], n_threads);
        worker_func = concat_rows;
    }

    if (!uses_dma) {
        if (src0->flags & HTP_TENSOR_COMPUTE) {
            hex_l2flush((void *) src0->data, src0->size);
        }
        if (src1->flags & HTP_TENSOR_COMPUTE) {
            hex_l2flush((void *) src1->data, src1->size);
        }
        if ((dst->data & (HEX_L2_LINE_SIZE - 1)) || (dst->size & (HEX_L2_LINE_SIZE - 1))) {
            Q6_dccleaninva_A((void *) dst->data);
            Q6_dccleaninva_A((void *) (dst->data + dst->size - 1));
        }
    }

    worker_pool_run_func(octx->ctx->worker_pool, worker_func, &cctx, n_threads);
    if (uses_dma) {
        octx->dst_dma_written = true;
    }
    return HTP_STATUS_OK;
}
