using CUDA
using Printf

function string_kernel!(data, results, n)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= n
        val = data[idx]
        results[idx] = (val % 26 == 0) ? 1 : 0
    end
    return nothing
end

function string_processing_gpu(n=500_000)


    start = time()
    data = CUDA.rand(Int32, n)
    results = CUDA.zeros(Int32, n)
    
    threads = 256
    blocks = cld(n, threads)


    
    
    @cuda threads=threads blocks=blocks string_kernel!(data, results, n)
    CUDA.synchronize()
    
    
    @cuda threads=threads blocks=blocks string_kernel!(data, results, n)
    CUDA.synchronize()
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

string_processing_gpu()