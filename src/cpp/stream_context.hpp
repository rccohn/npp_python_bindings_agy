#pragma once
#include <cuda_runtime.h>
#include <npp.h>
#include <stdexcept>
#include <string>

inline void check_cuda(cudaError_t err, const char* msg = "CUDA error") {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

inline void check_npp(NppStatus status, const char* msg = "NPP error") {
    if (status != NPP_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " (NppStatus error code: " + std::to_string(status) + ")");
    }
}

inline NppStreamContext make_stream_context(cudaStream_t stream = nullptr) {
    NppStreamContext ctx = {};
    ctx.hStream = stream;
    check_cuda(cudaGetDevice(&ctx.nCudaDeviceId), "cudaGetDevice failed");
    cudaDeviceProp prop;
    check_cuda(cudaGetDeviceProperties(&prop, ctx.nCudaDeviceId), "cudaGetDeviceProperties failed");
    ctx.nMultiProcessorCount = prop.multiProcessorCount;
    ctx.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
    ctx.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
    ctx.nSharedMemPerBlock = prop.sharedMemPerBlock;
    ctx.nCudaDevAttrComputeCapabilityMajor = prop.major;
    ctx.nCudaDevAttrComputeCapabilityMinor = prop.minor;
    if (stream) {
        check_cuda(cudaStreamGetFlags(stream, &ctx.nStreamFlags), "cudaStreamGetFlags failed");
    } else {
        ctx.nStreamFlags = 0;
    }
    return ctx;
}
