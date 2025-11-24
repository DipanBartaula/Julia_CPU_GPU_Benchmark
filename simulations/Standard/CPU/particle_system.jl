using Printf

function particle_system_cpu(n=100_000, steps=1000)
    pos = randn(Float32, 3, n)
    vel = randn(Float32, 3, n) .* 0.1f0
    dt = 0.01f0
    
    start = time()
    for _ in 1:steps
        for i in 1:n
            vel[1,i] += -0.01f0 * pos[1,i] * dt
            vel[2,i] += -0.01f0 * pos[2,i] * dt
            vel[3,i] += -0.01f0 * pos[3,i] * dt
            
            pos[1,i] += vel[1,i] * dt
            pos[2,i] += vel[2,i] * dt
            pos[3,i] += vel[3,i] * dt
        end
    end
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

particle_system_cpu()