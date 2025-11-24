using CUDA
using CUDA.CUFFT
using Printf

function fft_gpu(n=8192)
    x = CUDA.randn(ComplexF32, n, n)
    
    CUDA.@sync y = fft(x)  # Warm-up
    
    start = time()
    CUDA.@sync y = fft(x)
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

fft_gpu()