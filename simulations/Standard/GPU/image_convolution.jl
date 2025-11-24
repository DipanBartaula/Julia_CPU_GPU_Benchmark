using CUDA
using Printf

function convolution_kernel!(img, output, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    
    if 2 <= i <= n-1 && 2 <= j <= n-1
        sum = 0.0f0
        sum += img[i-1,j-1] * 0.0625f0 + img[i-1,j] * 0.125f0 + img[i-1,j+1] * 0.0625f0
        sum += img[i,j-1] * 0.125f0 + img[i,j] * 0.25f0 + img[i,j+1] * 0.125f0
        sum += img[i+1,j-1] * 0.0625f0 + img[i+1,j] * 0.125f0 + img[i+1,j+1] * 0.0625f0
        output[i, j] = sum
    end
    return nothing
end

function convolution_gpu(n=4096)
    img = CUDA.randn(Float32, n, n)
    output = CUDA.zeros(Float32, n, n)
    
    threads = (16, 16)
    blocks = (cld(n, 16), cld(n, 16))
    
    @cuda threads=threads blocks=blocks convolution_kernel!(img, output, n)
    CUDA.synchronize()
    
    start = time()
    @cuda threads=threads blocks=blocks convolution_kernel!(img, output, n)
    CUDA.synchronize()
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

convolution_gpu()