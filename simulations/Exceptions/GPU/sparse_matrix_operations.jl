using CUDA
using CUDA.CUSPARSE
using SparseArrays
using Printf

function sparse_gpu(n=10_000, density=0.01)

    start = time()
    A_cpu = sprand(Float32, n, n, density)
    B_cpu = sprand(Float32, n, n, density)
    

    

    A = CuSparseMatrixCSR(A_cpu)
    B = CuSparseMatrixCSR(B_cpu)
    
    CUDA.@sync C = A * B
    
    
    CUDA.@sync C = A * B
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

sparse_gpu()