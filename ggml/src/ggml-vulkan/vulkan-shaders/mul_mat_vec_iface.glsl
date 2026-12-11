#include "types.glsl"

#define MAT_VEC_FUSION_FLAGS_BIAS0 0x1
#define MAT_VEC_FUSION_FLAGS_BIAS1 0x2
// _SCALE0/_SCALE1 (id): multiply by data_fuse0/1[slot + token * n_expert_used]
#define MAT_VEC_FUSION_FLAGS_SCALE0 0x4
#define MAT_VEC_FUSION_FLAGS_SCALE1 0x8
// weight scale in data_fuse0; _VEC: per-output (dense) / per-expert (id), else scalar;
// _2D (id only): per-channel-per-expert [n_out, n_expert]
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE 0x10
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC 0x20
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D 0x40
// result post ops, applied last (see mmv_post in mul_mat_vec_base.glsl)
// _POST_SCALE (dense only): multiply by p.post_scale
// _GLU_GATE / _GLU_UP: the result is the gate / up half of a split swiglu, the other half is in data_fuse0
// _SILU_OUT (dense only): also write silu(result) of the first p.post_rows rows to data_fuse1 ([post_rows, n] for n result vectors)
#define MAT_VEC_FUSION_FLAGS_POST_SCALE 0x80
#define MAT_VEC_FUSION_FLAGS_GLU_GATE 0x100
#define MAT_VEC_FUSION_FLAGS_GLU_UP 0x200
#define MAT_VEC_FUSION_FLAGS_SILU_OUT 0x400
// _SUM_EXPERTS (id only): one workgroup computes a row for every expert slot and stores the sum of the results,
// each weighted by data_fuse0[slot + token * n_expert_used]; the result is [rows] per token instead of [rows, n_expert_used]
#define MAT_VEC_FUSION_FLAGS_SUM_EXPERTS 0x800
// _POST_SIGMUL (dense only): multiply by sigmoid(data_fuse0[col]), one gate per result vector; _POST_ADD (dense only): then add data_fuse1
#define MAT_VEC_FUSION_FLAGS_POST_SIGMUL 0x1000
#define MAT_VEC_FUSION_FLAGS_POST_ADD 0x2000

layout (binding = 0) readonly buffer A {A_TYPE data_a[];};
#if defined(A_TYPEV4)
layout (binding = 0) readonly buffer AV4 {A_TYPEV4 data_a_v4[];};
#endif
#if defined(A_TYPE_PACKED16)
layout (binding = 0) readonly buffer A_PACKED16 {A_TYPE_PACKED16 data_a_packed16[];};
#endif
#if defined(A_TYPE_PACKED32)
layout (binding = 0) readonly buffer A_PACKED32 {A_TYPE_PACKED32 data_a_packed32[];};
#endif
#if defined(A_TYPE_PACKED64)
layout (binding = 0) readonly buffer A_PACKED64 {A_TYPE_PACKED64 data_a_packed64[];};
#endif

layout (binding = 1) readonly buffer B {B_TYPE data_b[];};
#ifdef B_TYPEV2
layout (binding = 1) readonly buffer BV2 {B_TYPEV2 data_b_v2[];};
#endif
#ifdef B_TYPEV4
layout (binding = 1) readonly buffer BV4 {B_TYPEV4 data_b_v4[];};
#endif

layout (binding = 2) writeonly buffer D {D_TYPE data_d[];};

layout (binding = 3) readonly buffer Fuse0 {D_TYPE data_fuse0[];};
// not readonly: MAT_VEC_FUSION_FLAGS_SILU_OUT writes a second result through this binding
layout (binding = 4) buffer Fuse1 {D_TYPE data_fuse1[];};

#ifdef MUL_MAT_ID
layout (binding = 5) readonly buffer IDS {int data_ids[];};
#endif

