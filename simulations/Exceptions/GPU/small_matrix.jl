using CUDA
using Printf

function small_matrix_gpu(iterations=100_000)
    start = time()
    for _ in 1:iterations
        A = CUDA.randn(Float32, 32, 32)
        B = CUDA.randn(Float32, 32, 32)
        CUDA.@sync C = A * B
    end
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

small_matrix_gpu()