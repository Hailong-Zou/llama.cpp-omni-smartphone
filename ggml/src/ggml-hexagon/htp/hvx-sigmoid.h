#ifndef HVX_SIGMOID_H
#define HVX_SIGMOID_H

#include "hvx-base.h"
#include "hvx-inverse.h"

#define FAST_SIGMOID_LOG2F (0x3fb8aa3b)  // 1.442695022
#define FAST_SIGMOID_C1    (0x3d009076)  // 0.03138777
#define FAST_SIGMOID_C2    (0x3e8d74bd)  // 0.276281267
#define FAST_SIGMOID_C3    (0x3f000000)  // 0.5

static inline HVX_Vector hvx_vec_fast_sigmoid_f32(HVX_Vector v) {
    v = Q6_Vqf32_vmpy_VsfVsf(v, Q6_V_vsplat_R(FAST_SIGMOID_LOG2F));
    v = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(v), Q6_V_vsplat_R(FAST_SIGMOID_C3));

    HVX_Vector in_int = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v));
    HVX_Vector x      = Q6_Vqf32_vsub_Vqf32Vsf(v, Q6_Vsf_equals_Vw(in_int));
    HVX_Vector xx     = Q6_Vqf32_vmpy_Vqf32Vqf32(x, x);

    HVX_Vector v1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx), Q6_V_vsplat_R(FAST_SIGMOID_C2));
    v1            = Q6_Vqf32_vadd_Vqf32Vsf(v1, Q6_V_vsplat_R(FAST_SIGMOID_LOG2F));

    HVX_Vector v2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x), Q6_V_vsplat_R(FAST_SIGMOID_C1));
    v2            = Q6_Vqf32_vmpy_Vqf32Vqf32(v2, xx);
    v2            = Q6_Vqf32_vadd_Vqf32Vqf32(v2, x);

    HVX_Vector v3          = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v2, v1));
    HVX_Vector v3_exponent = Q6_Vw_vasl_VwR(v3, 1);
    v3_exponent            = Q6_Vuw_vlsr_VuwR(v3_exponent, 24);
    v3_exponent            = Q6_Vw_vadd_VwVw(in_int, v3_exponent);
    v3                     = Q6_Vw_vaslacc_VwVwR(v3, in_int, 24);

    HVX_Vector v4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v2, v1));
    HVX_Vector v5 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3, v4));

    HVX_Vector res = hvx_vec_inverse_f32(v5);
    res            = Q6_Vqf32_vmpy_VsfVsf(v3, res);

    return Q6_Vsf_equals_Vqf32(res);
}

static inline HVX_Vector hvx_vec_fast_sigmoid_f32_guard(HVX_Vector v,
                                                         HVX_Vector one,
                                                         HVX_Vector max_exp,
                                                         HVX_Vector min_exp) {
    const HVX_VectorPred pred_max = Q6_Q_vcmp_gt_VsfVsf(max_exp, v);
    const HVX_VectorPred pred_min = Q6_Q_vcmp_gt_VsfVsf(v, min_exp);

    HVX_Vector out = hvx_vec_fast_sigmoid_f32(v);
    out            = Q6_V_vmux_QVV(pred_max, out, one);
    return Q6_V_vmux_QVV(pred_min, out, Q6_V_vzero());
}

static inline HVX_Vector hvx_vec_tanh_f32(HVX_Vector x) {
    // tanh(x) = 2 * sigmoid(2x) - 1
    HVX_Vector two = hvx_vec_splat_f32(2.0f);
    HVX_Vector one = hvx_vec_splat_f32(1.0f);
    HVX_Vector x2  = Q6_Vqf32_vmpy_VsfVsf(x, two);

    HVX_Vector max_exp = hvx_vec_splat_f32(87.f);
    HVX_Vector min_exp = hvx_vec_splat_f32(-87.f);

    HVX_Vector sig2x = hvx_vec_fast_sigmoid_f32_guard(Q6_Vsf_equals_Vqf32(x2), one, max_exp, min_exp);

    HVX_Vector res = Q6_Vqf32_vmpy_VsfVsf(sig2x, two);
    res = Q6_Vqf32_vsub_Vqf32Vsf(res, one);
    return Q6_Vsf_equals_Vqf32(res);
}

static inline void hvx_vec_tanh_f32_x4(HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
                                       HVX_Vector * o0, HVX_Vector * o1, HVX_Vector * o2, HVX_Vector * o3) {
    const HVX_Vector two     = hvx_vec_splat_f32(2.0f);
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.f);
    const HVX_Vector log2f_v = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector c1_v    = Q6_V_vsplat_R(FAST_SIGMOID_C1);
    const HVX_Vector c2_v    = Q6_V_vsplat_R(FAST_SIGMOID_C2);
    const HVX_Vector c3_v    = Q6_V_vsplat_R(FAST_SIGMOID_C3);
    const HVX_Vector zero    = Q6_V_vzero();

    HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, two));
    HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, two));
    HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, two));
    HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3, two));

    const HVX_VectorPred pmax0 = Q6_Q_vcmp_gt_VsfVsf(max_exp, s0);
    const HVX_VectorPred pmax1 = Q6_Q_vcmp_gt_VsfVsf(max_exp, s1);
    const HVX_VectorPred pmax2 = Q6_Q_vcmp_gt_VsfVsf(max_exp, s2);
    const HVX_VectorPred pmax3 = Q6_Q_vcmp_gt_VsfVsf(max_exp, s3);

    const HVX_VectorPred pmin0 = Q6_Q_vcmp_gt_VsfVsf(s0, min_exp);
    const HVX_VectorPred pmin1 = Q6_Q_vcmp_gt_VsfVsf(s1, min_exp);
    const HVX_VectorPred pmin2 = Q6_Q_vcmp_gt_VsfVsf(s2, min_exp);
    const HVX_VectorPred pmin3 = Q6_Q_vcmp_gt_VsfVsf(s3, min_exp);

    HVX_Vector v0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, log2f_v)), c3_v);
    HVX_Vector v1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, log2f_v)), c3_v);
    HVX_Vector v2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, log2f_v)), c3_v);
    HVX_Vector v3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s3, log2f_v)), c3_v);

    HVX_Vector ii0 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v0));
    HVX_Vector ii1 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v1));
    HVX_Vector ii2 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v2));
    HVX_Vector ii3 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v3));

    HVX_Vector fx0 = Q6_Vqf32_vsub_Vqf32Vsf(v0, Q6_Vsf_equals_Vw(ii0));
    HVX_Vector fx1 = Q6_Vqf32_vsub_Vqf32Vsf(v1, Q6_Vsf_equals_Vw(ii1));
    HVX_Vector fx2 = Q6_Vqf32_vsub_Vqf32Vsf(v2, Q6_Vsf_equals_Vw(ii2));
    HVX_Vector fx3 = Q6_Vqf32_vsub_Vqf32Vsf(v3, Q6_Vsf_equals_Vw(ii3));

    HVX_Vector xx0 = Q6_Vqf32_vmpy_Vqf32Vqf32(fx0, fx0);
    HVX_Vector xx1 = Q6_Vqf32_vmpy_Vqf32Vqf32(fx1, fx1);
    HVX_Vector xx2 = Q6_Vqf32_vmpy_Vqf32Vqf32(fx2, fx2);
    HVX_Vector xx3 = Q6_Vqf32_vmpy_Vqf32Vqf32(fx3, fx3);

    HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx0), c2_v), log2f_v);
    HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx1), c2_v), log2f_v);
    HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx2), c2_v), log2f_v);
    HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx3), c2_v), log2f_v);

    HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(fx0), c1_v), xx0), fx0);
    HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(fx1), c1_v), xx1), fx1);
    HVX_Vector b2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(fx2), c1_v), xx2), fx2);
    HVX_Vector b3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(fx3), c1_v), xx3), fx3);

    HVX_Vector u0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), ii0, 24);
    HVX_Vector u1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), ii1, 24);
    HVX_Vector u2 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b2, a2)), ii2, 24);
    HVX_Vector u3 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b3, a3)), ii3, 24);

    HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(u0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0))));
    HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(u1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1))));
    HVX_Vector d2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(u2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b2, a2))));
    HVX_Vector d3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(u3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b3, a3))));

    HVX_Vector r0, r1, r2, r3;
    hvx_vec_inverse_f32_x4(d0, d1, d2, d3, &r0, &r1, &r2, &r3);

    r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(u0, r0));
    r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(u1, r1));
    r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(u2, r2));
    r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(u3, r3));

    r0 = Q6_V_vmux_QVV(pmin0, Q6_V_vmux_QVV(pmax0, r0, one), zero);
    r1 = Q6_V_vmux_QVV(pmin1, Q6_V_vmux_QVV(pmax1, r1, one), zero);
    r2 = Q6_V_vmux_QVV(pmin2, Q6_V_vmux_QVV(pmax2, r2, one), zero);
    r3 = Q6_V_vmux_QVV(pmin3, Q6_V_vmux_QVV(pmax3, r3, one), zero);

    *o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r0, two), one));
    *o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r1, two), one));
    *o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r2, two), one));
    *o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r3, two), one));
}

static inline HVX_Vector hvx_vec_gelu_f32(HVX_Vector x) {
    const HVX_Vector v_coef = hvx_vec_splat_f32(0.044715f);
    const HVX_Vector v_s2pi = hvx_vec_splat_f32(0.79788456080286535587989211986876f);
    const HVX_Vector v_one  = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_half = hvx_vec_splat_f32(0.5f);
#if __HVX_ARCH__ < 79
    HVX_Vector r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, x));
    r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r, v_coef));
    r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(r, v_one));
    r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, r));
    r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r, v_s2pi));
    r = hvx_vec_tanh_f32(r);
    r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(r, v_one));
    r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, r));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r, v_half));
#else
    HVX_Vector r = Q6_Vsf_vmpy_VsfVsf(x, x);
    r = Q6_Vsf_vmpy_VsfVsf(r, v_coef);
    r = Q6_Vsf_vadd_VsfVsf(r, v_one);
    r = Q6_Vsf_vmpy_VsfVsf(x, r);
    r = Q6_Vsf_vmpy_VsfVsf(r, v_s2pi);
    r = hvx_vec_tanh_f32(r);
    r = Q6_Vsf_vadd_VsfVsf(r, v_one);
    r = Q6_Vsf_vmpy_VsfVsf(x, r);
    return Q6_Vsf_vmpy_VsfVsf(r, v_half);
#endif
}

static inline void hvx_vec_gelu_f32_x4(HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
                                       HVX_Vector * o0, HVX_Vector * o1, HVX_Vector * o2, HVX_Vector * o3) {
    const HVX_Vector v_coef = hvx_vec_splat_f32(0.044715f);
    const HVX_Vector v_s2pi = hvx_vec_splat_f32(0.79788456080286535587989211986876f);
    const HVX_Vector v_one  = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_half = hvx_vec_splat_f32(0.5f);
#if __HVX_ARCH__ < 79
    #define GELU_MUL(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
    #define GELU_ADD(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))
#else
    #define GELU_MUL(a, b) Q6_Vsf_vmpy_VsfVsf(a, b)
    #define GELU_ADD(a, b) Q6_Vsf_vadd_VsfVsf(a, b)
#endif
    HVX_Vector r0 = GELU_MUL(GELU_MUL(x0, GELU_ADD(GELU_MUL(GELU_MUL(x0, x0), v_coef), v_one)), v_s2pi);
    HVX_Vector r1 = GELU_MUL(GELU_MUL(x1, GELU_ADD(GELU_MUL(GELU_MUL(x1, x1), v_coef), v_one)), v_s2pi);
    HVX_Vector r2 = GELU_MUL(GELU_MUL(x2, GELU_ADD(GELU_MUL(GELU_MUL(x2, x2), v_coef), v_one)), v_s2pi);
    HVX_Vector r3 = GELU_MUL(GELU_MUL(x3, GELU_ADD(GELU_MUL(GELU_MUL(x3, x3), v_coef), v_one)), v_s2pi);

    hvx_vec_tanh_f32_x4(r0, r1, r2, r3, &r0, &r1, &r2, &r3);

    *o0 = GELU_MUL(GELU_MUL(x0, GELU_ADD(r0, v_one)), v_half);
    *o1 = GELU_MUL(GELU_MUL(x1, GELU_ADD(r1, v_one)), v_half);
    *o2 = GELU_MUL(GELU_MUL(x2, GELU_ADD(r2, v_one)), v_half);
    *o3 = GELU_MUL(GELU_MUL(x3, GELU_ADD(r3, v_one)), v_half);
#undef GELU_MUL
#undef GELU_ADD
}

#define hvx_sigmoid_loop_body(dst_type, src_type, vec_store)    \
    do {                                                        \
        dst_type * restrict vdst = (dst_type *) dst;            \
        src_type * restrict vsrc = (src_type *) src;            \
                                                                \
        const HVX_Vector one     = hvx_vec_splat_f32(1.f);      \
        const HVX_Vector max_exp = hvx_vec_splat_f32(87.f);     \
        const HVX_Vector min_exp = hvx_vec_splat_f32(-87.f);    \
                                                                \
        const uint32_t epv  = 128 / sizeof(float);              \
        const uint32_t nvec = n / epv;                          \
        const uint32_t nloe = n % epv;                          \
                                                                \
        uint32_t i = 0;                                         \
                                                                \
        _Pragma("unroll(4)")                                    \
        for (; i < nvec; i++) {                                 \
             vdst[i] = hvx_vec_fast_sigmoid_f32_guard(vsrc[i], one, max_exp, min_exp); \
        }                                                       \
        if (nloe) {                                             \
             HVX_Vector tmp = hvx_vec_fast_sigmoid_f32_guard(vsrc[i], one, max_exp, min_exp); \
             vec_store((void *) &vdst[i], nloe * sizeof(float), tmp); \
        }                                                       \
    } while(0)

#define hvx_tanh_loop_body(dst_type, src_type, vec_store)       \
    do {                                                        \
        dst_type * restrict vdst = (dst_type *) dst;            \
        src_type * restrict vsrc = (src_type *) src;            \
                                                                \
        const uint32_t epv  = 128 / sizeof(float);              \
        const uint32_t nvec = n / epv;                          \
        const uint32_t nloe = n % epv;                          \
                                                                \
        uint32_t i = 0;                                         \
                                                                \
        _Pragma("unroll(4)")                                    \
        for (; i < nvec; i++) {                                 \
             vdst[i] = hvx_vec_tanh_f32(vsrc[i]);               \
        }                                                       \
        if (nloe) {                                             \
             HVX_Vector tmp = hvx_vec_tanh_f32(vsrc[i]);        \
             vec_store((void *) &vdst[i], nloe * sizeof(float), tmp); \
        }                                                       \
    } while(0)

static inline void hvx_sigmoid_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_sigmoid_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

static inline void hvx_sigmoid_f32_au(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    hvx_sigmoid_loop_body(HVX_Vector, HVX_UVector, hvx_vec_store_a);
}

static inline void hvx_sigmoid_f32_ua(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) src % 128 == 0);
    hvx_sigmoid_loop_body(HVX_UVector, HVX_Vector, hvx_vec_store_u);
}

static inline void hvx_sigmoid_f32_uu(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    hvx_sigmoid_loop_body(HVX_UVector, HVX_UVector, hvx_vec_store_u);
}

static inline void hvx_tanh_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_tanh_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

#endif /* HVX_SIGMOID_H */
