using Printf

function convolution_cpu(n=4096)
    img = randn(Float32, n, n)
    kernel = Float32[1 2 1; 2 4 2; 1 2 1] ./ 16.0f0
    output = zeros(Float32, n, n)
    
    start = time()
    for i in 2:n-1
        for j in 2:n-1
            sum = 0.0f0
            for ki in -1:1
                for kj in -1:1
                    sum += img[i+ki, j+kj] * kernel[ki+2, kj+2]
                end
            end
            output[i, j] = sum
        end
    end
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

convolution_cpu()