using Printf

function heat_equation_cpu(n=2048, steps=1000)
    u = randn(Float32, n, n)
    u_new = similar(u)
    dt = 0.001f0
    dx = 0.01f0
    alpha = 0.01f0
    coeff = alpha * dt / (dx * dx)
    
    start = time()
    for _ in 1:steps
        for i in 2:n-1
            for j in 2:n-1
                u_new[i,j] = u[i,j] + coeff * (
                    u[i+1,j] + u[i-1,j] + u[i,j+1] + u[i,j-1] - 4*u[i,j]
                )
            end
        end
        u, u_new = u_new, u
    end
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

heat_equation_cpu()