#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#elif defined(GGML_USE_HGGC)
#define GGML_CUDA_NAME "HGGC"
#define GGML_CUBLAS_NAME "ACBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

// pins [buffer, buffer + size) so that kernels read it over the bus, returns its device address or NULL
// (proc address "ggml_backend_cuda_host_register_mapped"; unlike ggml_backend_cuda_register_host_buffer it needs no
// GGML_CUDA_REGISTER_HOST and the memory must be writable: on Windows a read-only file view cannot be pinned)
GGML_BACKEND_API void * ggml_backend_cuda_host_register_mapped(void * buffer, size_t size);
GGML_BACKEND_API void   ggml_backend_cuda_host_unregister_mapped(void * buffer);

// elastic buffers (proc addresses of the same names): the address range of the whole buffer is reserved up front, tensor
// addresses never change, physical memory is mapped per granule as the owner needs it and kernels must only touch mapped
// memory; granularity 0 = not available (no VMM, HIP, unified memory)
GGML_BACKEND_API size_t                ggml_backend_cuda_vmm_granularity(ggml_backend_buffer_type_t buft);
GGML_BACKEND_API ggml_backend_buffer_t ggml_backend_cuda_vmm_buffer_alloc(ggml_backend_buffer_type_t buft, size_t size); // nothing mapped
// maps the granules that overlap [offset, offset + size) and zero-fills the new ones; false = out of memory, nothing changed
GGML_BACKEND_API bool                  ggml_backend_cuda_vmm_buffer_map  (ggml_backend_buffer_t buf, size_t offset, size_t size);
// unmaps the granules that lie fully inside [offset, offset + size), waits for the device first
GGML_BACKEND_API void                  ggml_backend_cuda_vmm_buffer_unmap(ggml_backend_buffer_t buf, size_t offset, size_t size);
GGML_BACKEND_API size_t                ggml_backend_cuda_vmm_buffer_mapped(ggml_backend_buffer_t buf); // bytes
// the reserved bytes of a VMM buffer, 0 for any other buffer
GGML_BACKEND_API size_t                ggml_backend_cuda_vmm_buffer_reserved(ggml_backend_buffer_t buf);

// parameters of the internal op "llama_moe_cache_lookup" (see llama-moe-cache.cpp), passed by address in its op params:
// the MoE cache looks up the slots of the selected experts on the device and copies the misses from pinned host memory
// into staging slots of the banks; bank layout: [n_slots cached][n_zero zero slots][n_stage staging slots]
// the tensors are the experts and their per-expert scales, which are copied like the experts
#define GGML_CUDA_MOE_LOOKUP_MAX_TENSORS 12
#define GGML_CUDA_MOE_LOOKUP_MAX_IDS     64
#define GGML_CUDA_MOE_LOOKUP_LOG         (1 + 2*GGML_CUDA_MOE_LOOKUP_MAX_IDS) // n_ids, the ids, their router weights (F32)
struct ggml_cuda_moe_lookup_params {
    int32_t n_slots;
    int32_t n_zero;
    int32_t n_stage;
    int32_t tail_rank;  // misses selected only at this rank or later read a zero slot, 0 = off
    float   tail_ratio; // > 0: only those below this share of the token's top weight (src[3] holds the weights)
    int32_t n_tensors;
    const void * src[GGML_CUDA_MOE_LOOKUP_MAX_TENSORS]; // device address of expert 0 of the pinned host experts
    void *       dst[GGML_CUDA_MOE_LOOKUP_MAX_TENSORS]; // banks
    size_t       expert_size[GGML_CUDA_MOE_LOOKUP_MAX_TENSORS]; // multiple of 16, or of 4 for scales (src and dst aligned alike)
};

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
