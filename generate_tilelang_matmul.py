#! /usr/bin/env python
import argparse
import tilelang.language as T
from tilelang import jit

BLOCK_M = 64
BLOCK_N = 64
BLOCK_K = 64

@jit
def matmul(
    M,
    N,
    K,
    block_M=BLOCK_M,
    block_N=BLOCK_N,
    block_K=BLOCK_K,
    num_stages=3,
    thread_num=256,
    policy=T.GemmWarpPolicy.Square,
    enable_rasteration=True,
):
    """
    Create a matrix multiplication kernel for matrices of shape:
      - A: (M, K)
      - B: (N, K)
      - C: (M, N)

    Parameters
    ----------
    M : int
        The dimension M of the matrix multiplication.
    N : int
        The dimension N of the matrix multiplication.
    K : int
        The dimension K of the matrix multiplication.
    block_M, block_N, block_K : int
        Block dimensions for tiling.
    num_stages : int
        Pipeline stages for memory overlap.
    thread_num : int
        Number of threads per block.
    policy : T.GemmWarpPolicy
        Warp-level GEMM policy.
    enable_rasteration : bool
        Whether to enable swizzling optimization.

    Returns
    -------
    compiled function
        The compiled TVM function for matrix multiplication.
    """

    # Use half-precision for input data to reduce memory bandwidth,
    # accumulate in float for better numerical accuracy
    dtype = "float16"
    accum_dtype = "float"

    block_size = block_M * block_N
    grid_N = T.ceildiv(N, block_N)
    grid_M = T.ceildiv(M, block_M)

    @T.prim_func
    def main(
            A: T.Tensor((M, K), dtype),
            B: T.Tensor((N, K), dtype),
            C: T.Tensor((grid_M*grid_N, block_M, block_N), dtype)
    ):
        """
        The compiled TVM function for block-level matrix multiplication.

        - We divide the entire (M, N) domain into blocks of shape
            (block_M, block_N).
        - Each block has its own allocated shared memory for sub-blocks
            of A and B.
        - The partial results go into C_local, and then we copy them back
            to global memory C.
        """
        # Bind x-dimension to block index in N,
        #     y-dimension to block index in M.
        with T.Kernel(grid_N, grid_M, threads=thread_num) as (bx, by):

            # Allocate shared memory for A sub-block of shape (block_M, block_K)
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            # Allocate shared memory for B sub-block of shape (block_N, block_K)
            B_shared = T.alloc_shared((block_N, block_K), dtype)
            # Allocate a local fragment for intermediate accumulation
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            # Enable (or disable) swizzling optimization
            T.use_swizzle(panel_size=10, enable=enable_rasteration)

            # Clear out the accumulation buffer
            T.clear(C_local)

            # Loop over sub-blocks in K dimension, pipelined by num_stages
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                # Load a sub-block of A from global memory into A_shared
                T.copy(A[by * block_M, k * block_K], A_shared)
                # Load a sub-block of B from global memory into B_shared
                T.copy(B[bx * block_N, k * block_K], B_shared)
                # Perform a partial matrix multiplication:
                #   C_local += A_shared @ B_shared^T
                T.gemm(
                    A_shared,
                    B_shared,
                    C_local,
                    transpose_B=True,
                    policy=policy,
                )
            # Write back the results from C_local to the global memory C
            bid = bx + by * grid_N
            T.copy(C_local, C[bid, 0, 0])
            T.ptx_commit_group()
            T.ptx_wait_group(0)

    return main

if __name__ == "__main__":

    # Parse command-line arguments for matrix dimensions
    parser = argparse.ArgumentParser(description="TileLang MatMul")
    parser.add_argument("--m", type=int, default=8192, help="Matrix dimension M")
    parser.add_argument("--n", type=int, default=8192, help="Matrix dimension N")
    parser.add_argument("--k", type=int, default=1024, help="Matrix dimension K")
    parser.add_argument("--output_file", type=str, default="tilelang_matmul.cu", help="Output file to save the compiled kernel source")
    args = parser.parse_args()

    M, N, K = args.m, args.n, args.k
    compiled_matmul = matmul(M, N, K)

    # Get and optionally save the kernel source
    kernel_source = compiled_matmul.get_kernel_source()

    try:
        with open(args.output_file, 'w') as f:
            f.write(kernel_source)
        print(f"Kernel source saved to: {args.output_file}")
    except Exception as e:
        print(f"Error saving kernel source: {e}")
