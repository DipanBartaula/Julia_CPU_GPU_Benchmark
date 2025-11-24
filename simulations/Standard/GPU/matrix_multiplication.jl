using CUDA
using Printf

function matrix_multiply_gpu(n=2048)
    A = CUDA.randn(Float32, n, n)
    B = CUDA.randn(Float32, n, n)
    
    CUDA.@sync C = A * B  # Warm-up
    
    start = time()
    CUDA.@sync C = A * B
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

matrix_multiply_gpu()