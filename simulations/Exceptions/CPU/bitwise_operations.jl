using Printf

function bitwise_cpu(n=100_000_000)
    data = rand(UInt32, n)
    result = zeros(UInt32, n)
    
    start = time()
    for i in 1:n
        result[i] = (data[i] << 3) ⊻ (data[i] >> 2) & 0xFF
        result[i] = count_ones(result[i])
    end
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

bitwise_cpu()