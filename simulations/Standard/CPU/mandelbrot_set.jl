using Printf

function mandelbrot_cpu(width=4096, height=4096, max_iter=256)
    img = zeros(Float32, height, width)
    
    start = time()
    for i in 1:height
        for j in 1:width
            c = Complex((j - width/2) * 4.0/width, (i - height/2) * 4.0/height)
            z = Complex(0.0, 0.0)
            iter = 0
            while abs2(z) < 4.0 && iter < max_iter
                z = z*z + c
                iter += 1
            end
            img[i, j] = Float32(iter)
        end
    end
    elapsed = time() - start
    
    @printf("%.6f\\n", elapsed)
end

mandelbrot_cpu()