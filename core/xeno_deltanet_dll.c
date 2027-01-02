/*
 * core/xeno_deltanet_dll.c — Shared-library wrapper for core/xeno_deltanet.h
 *
 * SPDX-License-Identifier: MIT
 */

#include "xeno_deltanet.h"

#ifdef _WIN32
#define XENO_DN_API __declspec(dllexport)
#else
#define XENO_DN_API __attribute__((visibility("default")))
#endif

XENO_DN_API int xeno_deltanet_rmsnorm_1pw_f32_api(
    const float *x,
    const float *weight,
    uint32_t     rows,
    uint32_t     d,
    float        eps,
    float       *out
) {
    return xeno_deltanet_rmsnorm_1pw_f32(x, weight, rows, d, eps, out);
}

XENO_DN_API int xeno_deltanet_decode_step_f32_api(
    const float *mixed_qkv,
    float       *conv_state,
    const float *conv_w,
    const float *a_in,
    const float *b_in,
    const float *A_log,
    const float *dt_bias,
    const float *z_in,
    const float *norm_w,
    float        norm_eps,
    float       *rec_state,
    float       *out,
    uint32_t     Hk,
    uint32_t     Hv,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     L_conv
) {
    return xeno_deltanet_decode_step_f32(
        mixed_qkv, conv_state, conv_w, a_in, b_in, A_log, dt_bias,
        z_in, norm_w, norm_eps, rec_state, out, Hk, Hv, Dk, Dv, L_conv
    );
}

XENO_DN_API int xeno_deltanet_verify_chunk_f32_api(
    const float *mixed_qkv,
    float       *conv_state,
    const float *conv_w,
    const float *a_in,
    const float *b_in,
    const float *A_log,
    const float *dt_bias,
    const float *z_in,
    const float *norm_w,
    float        norm_eps,
    float       *rec_state,
    float       *out,
    uint32_t     K,
    uint32_t     Hk,
    uint32_t     Hv,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     L_conv
) {
    return xeno_deltanet_verify_chunk_f32(
        mixed_qkv, conv_state, conv_w, a_in, b_in, A_log, dt_bias,
        z_in, norm_w, norm_eps, rec_state, out, K, Hk, Hv, Dk, Dv, L_conv
    );
}

XENO_DN_API int xeno_deltanet_state_xor_u32_api(
    const uint32_t *base,
    const uint32_t *cur,
    uint32_t       *out,
    size_t          n
) {
    return xeno_deltanet_state_xor_u32(base, cur, out, n);
}

XENO_DN_API int xeno_deltanet_state_edit_f32_api(
    float       *rec_state,
    const float *bias,
    const float *gate,
    uint32_t     Hv,
    uint32_t     Dk,
    uint32_t     Dv,
    float        strength,
    float        scale,
    float        eps,
    int          mode
) {
    return xeno_deltanet_state_edit_f32(
        rec_state, bias, gate, Hv, Dk, Dv, strength, scale, eps, mode
    );
}

XENO_DN_API int xeno_deltanet_tree_verify_f32_api(
    const float   *mixed_qkv,
    const float   *conv_state,
    const float   *conv_w,
    const float   *a_in,
    const float   *b_in,
    const float   *A_log,
    const float   *dt_bias,
    const float   *z_in,
    const float   *norm_w,
    float          norm_eps,
    const float   *rec_state,
    const int32_t *parent,
    uint32_t       T,
    uint32_t       Hk,
    uint32_t       Hv,
    uint32_t       Dk,
    uint32_t       Dv,
    uint32_t       L_conv,
    float         *out,
    float         *u_factor_out,
    float         *k_norm_out,
    float         *log_decay_out
) {
    return xeno_deltanet_tree_verify_f32(
        mixed_qkv, conv_state, conv_w, a_in, b_in, A_log, dt_bias, z_in,
        norm_w, norm_eps, rec_state, parent, T, Hk, Hv, Dk, Dv, L_conv,
        out, u_factor_out, k_norm_out, log_decay_out
    );
}

XENO_DN_API int xeno_deltanet_tree_commit_f32_api(
    const float   *mixed_qkv,
    float         *conv_state,
    const float   *k_norm,
    const float   *u_factor,
    const float   *log_decay,
    const int32_t *parent,
    const int32_t *accepted_path,
    uint32_t       n_accepted,
    uint32_t       T,
    uint32_t       Hk,
    uint32_t       Hv,
    uint32_t       Dk,
    uint32_t       Dv,
    uint32_t       L_conv,
    float         *rec_state
) {
    return xeno_deltanet_tree_commit_f32(
        mixed_qkv, conv_state, k_norm, u_factor, log_decay, parent,
        accepted_path, n_accepted, T, Hk, Hv, Dk, Dv, L_conv, rec_state
    );
}
