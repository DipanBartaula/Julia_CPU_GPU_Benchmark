using CUDA
using Printf

function particle_kernel!(pos, vel, n, dt)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    
    if i <= n
        vel[1,i] += -0.01f0 * pos[1,i] * dt
        vel[2,i] += -0.01f0 * pos[2,i] * dt
        vel[3,i] += -0.01f0 * pos[3,i] * dt
        
        pos[1,i] += vel[1,i] * dt
        pos[2,i] += vel[2,i] * dt
        pos[3,i] += vel[3,i] * dt
    end
    return nothing
end

function particle_system_gpu(n=100_000, steps=1000)
    pos = CUDA.randn(Float32, 3, n)
    vel = CUDA.randn(Float32, 3, n) .* 0.1f0
    dt = 0.01f0
    
    threads = 256
    blocks = cld(n, threads)
    
    @cuda threads=threads blocks=blocks particle_kernel!(pos, vel, n, dt)
    CUDA.synchronize()
    
    start = time()
    for _ in 1:steps
        @cuda threads=threads blocks=blocks particle_kernel!(pos, vel, n, dt)
    end
    CUDA.synchronize()
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

particle_system_gpu()