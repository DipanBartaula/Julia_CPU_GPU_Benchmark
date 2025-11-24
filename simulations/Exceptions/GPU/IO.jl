using CUDA
using Printf

function io_simulation_gpu(iterations=1000, size=10_000)
    start = time()
    for _ in 1:iterations
        data = CUDA.randn(Float32, size)
        CUDA.@sync processed = data .* 2.0f0 .+ 1.0f0
        CUDA.@sync result = sum(processed)
    end
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

io_simulation_gpu()