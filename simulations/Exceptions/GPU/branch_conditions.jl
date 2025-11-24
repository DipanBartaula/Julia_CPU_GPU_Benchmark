using CUDA
using Printf

function branching_kernel!(data, result, n)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    
    if idx <= n
        val = data[idx]
        if val < 0.25f0
            result[idx] = val ^ 2
        elseif val < 0.5f0
            result[idx] = sqrt(val)
        elseif val < 0.75f0
            result[idx] = log(val + 1.0f0)
        else
            result[idx] = exp(val - 1.0f0)
        end
    end
    return nothing
end

function branching_gpu(n=50_000_000)
    data = CUDA.rand(Float32, n)
    result = CUDA.zeros(Float32, n)
    
    threads = 256
    blocks = cld(n, threads)
    
    start = time()
    @cuda threads=threads blocks=blocks branching_kernel!(data, result, n)
    CUDA.synchronize()
    
    
    @cuda threads=threads blocks=blocks branching_kernel!(data, result, n)
    CUDA.synchronize()
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

branching_gpu()