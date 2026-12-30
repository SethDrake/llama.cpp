#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "scale.cuh"
#include "convert.cuh"
#include "unary.cuh"
#include "quantize.cuh"

#define MAX_GRIDDIM_X 0x7FFFFFFF

// src and dst may be views: rows are contiguous, dims 1..3 follow the strides (in elements).
// silu: the fused SCALE -> SILU chain, dst = silu(scale*x + bias)
template <typename T, bool silu>
static __global__ void scale_f32(const T * x, T * dst, const float scale, const float bias, const uint32_t k,
                                 const uint3 ne0, const uint3 ne1, const uint3 ne2,
                                 const uint32_t s01, const uint32_t s02, const uint32_t s03,
                                 const uint32_t s1,  const uint32_t s2,  const uint32_t s3) {
    ggml_cuda_pdl_lc();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= k) {
        return;
    }

    const uint2 d0 = fast_div_modulo(i,    ne0); // <i / ne0, i0>
    const uint2 d1 = fast_div_modulo(d0.x, ne1); // <i / (ne0*ne1), i1>
    const uint2 d2 = fast_div_modulo(d1.x, ne2); // <i3, i2>

    const size_t i_src = d0.y + size_t(d1.y)*s01 + size_t(d2.y)*s02 + size_t(d2.x)*s03;
    const size_t i_dst = d0.y + size_t(d1.y)*s1  + size_t(d2.y)*s2  + size_t(d2.x)*s3;

    float v = scale * ggml_cuda_cast<float>(x[i_src]) + bias;
    if constexpr (silu) {
        v = ggml_cuda_op_silu_single(v);
    }
    dst[i_dst] = ggml_cuda_cast<T>(v);
}

template <typename T, bool silu = false>
static void scale_f32_cuda(const T * x, T * dst, const float scale, const float bias, const ggml_tensor * src0, const ggml_tensor * t, cudaStream_t stream) {
    const int64_t k  = ggml_nelements(src0);
    const size_t  ts = sizeof(T);
    GGML_ASSERT(k <= std::numeric_limits<uint32_t>::max());

    const uint3 ne0 = init_fastdiv_values(src0->ne[0]);
    const uint3 ne1 = init_fastdiv_values(src0->ne[1]);
    const uint3 ne2 = init_fastdiv_values(src0->ne[2]);

    const int64_t num_blocks = (k + CUDA_SCALE_BLOCK_SIZE - 1) / CUDA_SCALE_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(MIN(MAX_GRIDDIM_X, num_blocks), CUDA_SCALE_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(scale_f32<T, silu>, launch_params, x, dst, scale, bias, (uint32_t) k, ne0, ne1, ne2,
        src0->nb[1]/ts, src0->nb[2]/ts, src0->nb[3]/ts,
        t->nb[1]/ts,    t->nb[2]/ts,    t->nb[3]/ts);
}

void ggml_cuda_op_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst));

    float scale;
    float bias;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) dst->op_params + 1, sizeof(float));

    if (src0->type == GGML_TYPE_BF16) {
        scale_f32_cuda((const nv_bfloat16 *) src0->data, (nv_bfloat16 *) dst->data, scale, bias, src0, dst, stream);
    } else {
        scale_f32_cuda((const float *) src0->data, (float *) dst->data, scale, bias, src0, dst, stream);
    }
}

// one thread per element of the padded row; 32 lanes form one block_q8_1, same math as quantize_q8_1 (AOS)
static __global__ void scale_silu_q8_1(const float * __restrict__ x, float * __restrict__ dst, block_q8_1 * __restrict__ y,
                                       const float scale, const float bias, const int64_t ne0, const int64_t ne0_padded) {
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i0 >= ne0_padded) {
        return;
    }

    ggml_cuda_pdl_sync();
    float xi = 0.0f;
    if (i0 < ne0) {
        xi = ggml_cuda_op_silu_single(scale * x[i0] + bias);
        dst[i0] = xi;
    }

    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    const int64_t ib  = i0 / QK8_1;
    const int64_t iqs = i0 % QK8_1;
    y[ib].qs[iqs] = q;
    if (iqs > 0) {
        return;
    }
    y[ib].ds = make_half2(d, d * sum);
}

void ggml_cuda_op_scale_silu_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * scale_node, ggml_tensor * silu_node, void * q8) {
    const ggml_tensor * src0 = scale_node->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && silu_node->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nrows(src0) == 1 && ggml_are_same_shape(src0, silu_node));

    float scale;
    float bias;
    memcpy(&scale, (float *) scale_node->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) scale_node->op_params + 1, sizeof(float));

    const int64_t ne0        = src0->ne[0];
    const int64_t ne0_padded = GGML_PAD(ne0, MATRIX_ROW_PADDING);
    const int64_t num_blocks = (ne0_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_QUANTIZE_BLOCK_SIZE, 0, ctx.stream());
    ggml_cuda_kernel_launch(scale_silu_q8_1, launch_params, (const float *) src0->data, (float *) silu_node->data,
        (block_q8_1 *) q8, scale, bias, ne0, ne0_padded);
}

void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx, ggml_tensor * scale_node, ggml_tensor * silu_node) {
    const ggml_tensor * src0 = scale_node->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && scale_node->type == GGML_TYPE_F32 && silu_node->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(silu_node));
    GGML_ASSERT(ggml_are_same_shape(src0, silu_node));

    float scale;
    float bias;
    memcpy(&scale, (float *) scale_node->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) scale_node->op_params + 1, sizeof(float));

    scale_f32_cuda<float, true>((const float *) src0->data, (float *) silu_node->data, scale, bias, src0, silu_node, ctx.stream());
}
