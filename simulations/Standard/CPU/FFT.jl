using FFTW
using Printf

function fft_cpu(n=8192)
    x = randn(ComplexF32, n, n)
    
    start = time()
    y = fft(x)
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

fft_cpu()