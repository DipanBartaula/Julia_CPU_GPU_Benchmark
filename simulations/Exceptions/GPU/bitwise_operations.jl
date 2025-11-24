using CUDA
using Printf

function bitwise_kernel!(data, result, n)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    
    if idx <= n
        val = (data[idx] << 3) ⊻ (data[idx] >> 2) & 0xFF
        result[idx] = count_ones(val)
    end
    return nothing
end

function bitwise_gpu(n=100_000_000)
    data = CUDA.rand(UInt32, n)
    result = CUDA.zeros(UInt32, n)
    
    threads = 256
    blocks = cld(n, threads)

    start = time()
    @cuda threads=threads blocks=blocks bitwise_kernel!(data, result, n)
    CUDA.synchronize()
    
    
    @cuda threads=threads blocks=blocks bitwise_kernel!(data, result, n)
    CUDA.synchronize()
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

bitwise_gpu()