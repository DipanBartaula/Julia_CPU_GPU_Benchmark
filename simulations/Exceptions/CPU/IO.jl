using Printf

function io_simulation_cpu(iterations=1000, size=10_000)
    start = time()
    for _ in 1:iterations
        data = randn(Float32, size)
        processed = data .* 2.0f0 .+ 1.0f0
        result = sum(processed)
    end
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

io_simulation_cpu()