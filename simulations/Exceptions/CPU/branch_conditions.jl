using Printf

function branching_cpu(n=50_000_000)
    data = rand(Float32, n)
    result = zeros(Float32, n)
    
    start = time()
    for i in 1:n
        if data[i] < 0.25f0
            result[i] = data[i] ^ 2
        elseif data[i] < 0.5f0
            result[i] = sqrt(data[i])
        elseif data[i] < 0.75f0
            result[i] = log(data[i] + 1.0f0)
        else
            result[i] = exp(data[i] - 1.0f0)
        end
    end
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

branching_cpu()