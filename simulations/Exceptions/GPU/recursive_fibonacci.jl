using CUDA
using Printf

function fib_kernel!(results, n, count)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= count
        a, b = 0, 1
        for i in 1:n
            a, b = b, a + b
        end
        results[idx] = a
    end
    return nothing
end

function fibonacci_gpu(n=35, count=20)


    start = time()
    results = CUDA.zeros(Int64, count)
    threads = min(256, count)
    blocks = cld(count, threads)


   
    
    @cuda threads=threads blocks=blocks fib_kernel!(results, n, count)
    CUDA.synchronize()
    
    
    @cuda threads=threads blocks=blocks fib_kernel!(results, n, count)
    CUDA.synchronize()
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

fibonacci_gpu()