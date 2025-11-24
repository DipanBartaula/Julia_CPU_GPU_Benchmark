using CUDA
using Printf

function irregular_kernel!(data, indices, result, n)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    
    if idx <= n
        access_idx = indices[idx]
        result[idx] = data[access_idx] * 2.0f0 + sin(data[access_idx])
    end
    return nothing
end

function irregular_access_gpu(n=10_000_000)

    start = time()
    data = CUDA.randn(Float32, n)

    
    # Generate random floats in [0, n) and convert to integers 1..n
    indices = CUDA.ceil.(Int, CUDA.rand(Float32, n) .* n)
    
    result = CUDA.zeros(Float32, n)
    
    threads = 256
    blocks = cld(n, threads)

    
    
    @cuda threads=threads blocks=blocks irregular_kernel!(data, indices, result, n)
    CUDA.synchronize()
    
    elapsed = time() - start
    @printf("%.6f\n", elapsed)
end

irregular_access_gpu()
