using Printf

function dynamic_allocation_cpu(n=100_000)
    start = time()
    arrays = []
    for i in 1:n
        size = rand(10:100)
        arr = randn(Float32, size)
        push!(arrays, sum(arr))
    end
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

dynamic_allocation_cpu()