using CUDA
using Printf

function sequential_kernel!(x, n)
    for i in 1:n
        x[1] = sqrt(x[1] + 0.1f0)
        x[1] = sin(x[1]) + 1.0f0
    end
    return nothing
end

function sequential_gpu(n=10_000_000)


    start = time()

    
    x = CUDA.ones(Float32, 1)


    
    
    @cuda threads=1 blocks=1 sequential_kernel!(x, n)
    CUDA.synchronize()
    
    
    @cuda threads=1 blocks=1 sequential_kernel!(x, n)
    CUDA.synchronize()
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

sequential_gpu()