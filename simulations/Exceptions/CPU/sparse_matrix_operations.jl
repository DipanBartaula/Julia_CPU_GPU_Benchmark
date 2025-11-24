using SparseArrays
using Printf

function sparse_cpu(n=10_000, density=0.01)
    A = sprand(Float32, n, n, density)
    B = sprand(Float32, n, n, density)
    
    start = time()
    C = A * B
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

sparse_cpu()