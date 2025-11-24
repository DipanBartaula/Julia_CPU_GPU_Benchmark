using CUDA
using Printf

function reduction_gpu(n=100_000_000)
    data = CUDA.randn(Float32, n)
    
    CUDA.@sync result = sum(data)  # Warm-up
    
    start = time()
    CUDA.@sync result = sum(data)
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

reduction_gpu()