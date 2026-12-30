#include "common-context.cuh"

#define CUDA_SCALE_BLOCK_SIZE 256

void ggml_cuda_op_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// fused SCALE -> SILU: writes silu(scale*x + bias) into silu_node
void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx, ggml_tensor * scale_node, ggml_tensor * silu_node);

// fused SCALE -> SILU on one row that feeds an MMVQ: writes silu_node and also its block_q8_1 copy to q8
// (ne0 padded to MATRIX_ROW_PADDING with zeros, same values as quantize_q8_1)
void ggml_cuda_op_scale_silu_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * scale_node, ggml_tensor * silu_node, void * q8);
