using Printf

function small_matrix_cpu(iterations=100_000)
    start = time()
    for _ in 1:iterations
        A = randn(Float32, 32, 32)
        B = randn(Float32, 32, 32)
        C = A * B
    end
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

small_matrix_cpu()