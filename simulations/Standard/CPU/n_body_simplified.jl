using Printf

function nbody_cpu(n=4096, steps=100)
    pos = randn(Float32, 3, n) .* 10.0f0
    vel = randn(Float32, 3, n) .* 0.1f0
    mass = ones(Float32, n)
    dt = 0.01f0
    G = 1.0f0
    softening = 0.1f0
    
    start = time()
    for _ in 1:steps
        for i in 1:n
            fx, fy, fz = 0.0f0, 0.0f0, 0.0f0
            for j in 1:n
                if i != j
                    dx = pos[1,j] - pos[1,i]
                    dy = pos[2,j] - pos[2,i]
                    dz = pos[3,j] - pos[3,i]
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
        end
        pos .+= vel .* dt
    end
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

nbody_cpu()