using CUDA
using Printf
using GPUArrays  # needed for allowscalar

# Enable scalar indexing on GPU (slow!)
GPUArrays.allowscalar(true)

function dynamic_gpu(n=100_000)
    start = time()
    results = CUDA.zeros(Float32, n)  # GPU array

    for i in 1:n
        size = rand(10:100)
        arr = CUDA.randn(Float32, size)
        results[i] = sum(arr)  # scalar assignment now allowed
    end

    elapsed = time() - start
    @printf("%.6f\n", elapsed)
end

dynamic_gpu()
