using CUDA
using Printf

function mandelbrot_kernel!(img, width, height, max_iter)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    
    if i <= height && j <= width
        c_re = (j - width/2) * 4.0f0/width
        c_im = (i - height/2) * 4.0f0/height
        
        z_re, z_im = 0.0f0, 0.0f0
        iter = 0
        
        while z_re*z_re + z_im*z_im < 4.0f0 && iter < max_iter
            z_re_new = z_re*z_re - z_im*z_im + c_re
            z_im = 2.0f0*z_re*z_im + c_im
            z_re = z_re_new
            iter += 1
        end
        
        img[i, j] = Float32(iter)
    end
    return nothing
end

function mandelbrot_gpu(width=4096, height=4096, max_iter=256)
    img = CUDA.zeros(Float32, height, width)
    
    threads = (16, 16)
    blocks = (cld(height, 16), cld(width, 16))
    
    @cuda threads=threads blocks=blocks mandelbrot_kernel!(img, width, height, max_iter)
    CUDA.synchronize()
    
    start = time()
    @cuda threads=threads blocks=blocks mandelbrot_kernel!(img, width, height, max_iter)
    CUDA.synchronize()
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

mandelbrot_gpu()