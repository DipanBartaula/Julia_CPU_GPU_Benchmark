using CUDA
using Printf

function vector_add_gpu(n=50_000_000)
    a = CUDA.randn(Float32, n)
    b = CUDA.randn(Float32, n)
    
    CUDA.@sync c = a .+ b  # Warm-up
    
    start = time()
    CUDA.@sync c = a .+ b
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

vector_add_gpu()