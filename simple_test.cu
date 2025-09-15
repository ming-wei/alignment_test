#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cassert>

__global__ void simple_kernel()
{
    extern __shared__ __align__(1024) unsigned char buf_dyn_shmem[];
    uintptr_t smem_addr = reinterpret_cast<uintptr_t>(buf_dyn_shmem);
    printf("smem address: 0x%lx\n", (unsigned long)smem_addr);
    assert(smem_addr % 1024 == 0);
}

void call_simple_test()
{
    cudaFuncSetAttribute(simple_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    simple_kernel<<<1, 1, 49152, 0>>>();
    cudaDeviceSynchronize();
}

int main()
{
    call_simple_test();
}
