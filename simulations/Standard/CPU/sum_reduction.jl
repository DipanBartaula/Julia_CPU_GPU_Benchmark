using Printf

function reduction_cpu(n=100_000_000)
    data = randn(Float32, n)
    
    start = time()
    result = sum(data)
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

reduction_cpu()