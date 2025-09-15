#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <cassert>
#include <cstring>

// Include TileLang headers for half_t type
#include <cutlass/half.h>

// Define half_t if not already defined
using half_t = cutlass::half_t;

// External function declarations from tilelang_matmal.cu
extern "C" {
    int init();
    int call(half_t* __restrict__ A, half_t* __restrict__ B, half_t* __restrict__ C, cudaStream_t stream = cudaStreamDefault);
}

// Helper function to check CUDA errors
#define CUDA_CHECK(x) do { \
    cudaError_t err = x; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " \
                  << cudaGetErrorString(err) << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while(0)

// Helper to convert float to half
half_t float_to_half(float f) {
    // Simple conversion - in real code use CUDA's conversion functions
    return (half_t)f;
}

// Helper to convert half to float
float half_to_float(half_t h) {
    // Simple conversion - in real code use CUDA's conversion functions
    return (float)h;
}

int main(int argc, char* argv[]) {
    // Parse command line arguments
    int M = 8192;
    int N = 8192;
    int K = 1024;

    if (argc >= 4) {
        M = std::atoi(argv[1]);
        N = std::atoi(argv[2]);
        K = std::atoi(argv[3]);
    }

    std::cout << "Matrix Multiplication Test" << std::endl;
    std::cout << "Matrix dimensions: A(" << M << "x" << K << ") * B(" << K << "x" << N << ") = C(" << M << "x" << N << ")" << std::endl;

    // Initialize CUDA
    CUDA_CHECK(cudaSetDevice(0));

    // Allocate host memory
    std::vector<half_t> h_A(M * K);
    std::vector<half_t> h_B(K * N);
    std::vector<half_t> h_C(M * N);

    // Initialize matrices with small random values
    std::random_device rd;
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.1f, 0.2f);

    for (int i = 0; i < M * K; i++) {
        h_A[i] = float_to_half(dis(gen));
    }
    for (int i = 0; i < K * N; i++) {
        h_B[i] = float_to_half(dis(gen));
    }

    // Allocate device memory
    half_t *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(half_t)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(half_t)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(half_t)));

    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(half_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(half_t), cudaMemcpyHostToDevice));

    if (init() != 0 || call(d_A, d_B, d_C) != 0) {
        std::cerr << "Call failed" << std::endl;
        return -1;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    std::cout << "\nMatrix multiplication test completed successfully!" << std::endl;

    return 0;
}