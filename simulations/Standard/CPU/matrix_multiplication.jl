using LinearAlgebra
using Printf

function matrix_multiply_cpu(n=2048)
    A = randn(Float32, n, n)
    B = randn(Float32, n, n)
    
    start = time()
    C = A * B
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

matrix_multiply_cpu()