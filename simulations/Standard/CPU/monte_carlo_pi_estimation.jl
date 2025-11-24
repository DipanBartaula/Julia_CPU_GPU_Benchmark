using Printf

function monte_carlo_pi_cpu(n=100_000_000)
    start = time()
    
    inside = 0
    for i in 1:n
        x, y = rand(Float32), rand(Float32)
        if x*x + y*y <= 1.0f0
            inside += 1
        end
    end
    
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

monte_carlo_pi_cpu()