using CUDA
using Printf

function heat_kernel!(u, u_new, n, coeff)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    
    if 2 <= i <= n-1 && 2 <= j <= n-1
        u_new[i,j] = u[i,j] + coeff * (
            u[i+1,j] + u[i-1,j] + u[i,j+1] + u[i,j-1] - 4*u[i,j]
        )
    end
    return nothing
end

function heat_equation_gpu(n=2048, steps=1000)
    u = CUDA.randn(Float32, n, n)
    u_new = similar(u)
    dt = 0.001f0
    dx = 0.01f0
    alpha = 0.01f0
    coeff = alpha * dt / (dx * dx)
    
    threads = (16, 16)
    blocks = (cld(n, 16), cld(n, 16))
    
    @cuda threads=threads blocks=blocks heat_kernel!(u, u_new, n, coeff)
    CUDA.synchronize()
    
    start = time()
    for _ in 1:steps
        @cuda threads=threads blocks=blocks heat_kernel!(u, u_new, n, coeff)
        u, u_new = u_new, u
    end
    CUDA.synchronize()
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

heat_equation_gpu()