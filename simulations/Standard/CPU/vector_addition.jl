using Printf

function vector_add_cpu(n=50_000_000)
    a = randn(Float32, n)
    b = randn(Float32, n)
    
    start = time()
    c = a .+ b
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

vector_add_cpu()