using CUDA
using Printf

function monte_carlo_kernel!(results, random_numbers_x, random_numbers_y, n)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    
    count = 0
    for i in idx:stride:n
        x = random_numbers_x[i]
        y = random_numbers_y[i]
        if x*x + y*y <= 1.0f0
            count += 1
        end
    end
    
    results[idx] = count
    return nothing
end

function monte_carlo_pi_gpu(n=100_000_000)
    threads = 256
    blocks = 1024
    results = CUDA.zeros(Int32, threads * blocks)
    
    # Generate random numbers on the CPU
    random_numbers_x_cpu = rand(Float32, n)
    random_numbers_y_cpu = rand(Float32, n)

    # Move the random numbers to the GPU
    random_numbers_x = CuArray(random_numbers_x_cpu)
    random_numbers_y = CuArray(random_numbers_y_cpu)
    
    # Run the kernel
    @cuda threads=threads blocks=blocks monte_carlo_kernel!(results, random_numbers_x, random_numbers_y, n)
    CUDA.synchronize()
    
    start = time()
    # Run the kernel again
    @cuda threads=threads blocks=blocks monte_carlo_kernel!(results, random_numbers_x, random_numbers_y, n)
    CUDA.synchronize()
    
    elapsed = time() - start
    @printf("%.6f\n", elapsed)
end

monte_carlo_pi_gpu()
