using CUDA
using Printf

function nbody_kernel!(pos, vel, mass, n, dt, G, softening)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    
    if i <= n
        xi, yi, zi = pos[1,i], pos[2,i], pos[3,i]
        fx, fy, fz = 0.0f0, 0.0f0, 0.0f0
        
        for j in 1:n
            if i != j
                dx = pos[1,j] - xi
                dy = pos[2,j] - yi
                dz = pos[3,j] - zi
                dist_sq = dx*dx + dy*dy + dz*dz + softening
                dist = sqrt(dist_sq)
                f_mag = G * mass[i] * mass[j] / (dist_sq * dist)
                fx += f_mag * dx
                fy += f_mag * dy
                fz += f_mag * dz
            end
        end
        
        vel[1,i] += fx / mass[i] * dt
        vel[2,i] += fy / mass[i] * dt
        vel[3,i] += fz / mass[i] * dt
        pos[1,i] += vel[1,i] * dt
        pos[2,i] += vel[2,i] * dt
        pos[3,i] += vel[3,i] * dt
    end
    return nothing
end

function nbody_gpu(n=4096, steps=100)
    pos = CUDA.randn(Float32, 3, n) .* 10.0f0
    vel = CUDA.randn(Float32, 3, n) .* 0.1f0
    mass = CUDA.ones(Float32, n)
    dt = 0.01f0
    G = 1.0f0
    softening = 0.1f0
    
    threads = 256
    blocks = cld(n, threads)
    
    @cuda threads=threads blocks=blocks nbody_kernel!(pos, vel, mass, n, dt, G, softening)
    CUDA.synchronize()
    
    start = time()
    for _ in 1:steps
        @cuda threads=threads blocks=blocks nbody_kernel!(pos, vel, mass, n, dt, G, softening)
    end
    CUDA.synchronize()
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

nbody_gpu()