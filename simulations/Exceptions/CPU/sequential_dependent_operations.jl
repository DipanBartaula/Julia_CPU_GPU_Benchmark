using Printf

function sequential_cpu(n=10_000_000)
    x = 1.0f0
    start = time()
    for i in 1:n
        x = sqrt(x + 0.1f0)
        x = sin(x) + 1.0f0
    end
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

sequential_cpu()