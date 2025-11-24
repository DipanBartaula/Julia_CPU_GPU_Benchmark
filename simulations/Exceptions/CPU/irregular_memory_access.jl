using Printf

function irregular_access_cpu(n=10_000_000)
    data = randn(Float32, n)
    indices = rand(1:n, n)
    result = zeros(Float32, n)
    
    start = time()
    for i in 1:n
        idx = indices[i]
        result[i] = data[idx] * 2.0f0 + sin(data[idx])
    end
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end


irregular_access_cpu()