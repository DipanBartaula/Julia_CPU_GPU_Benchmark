using Printf

function fib(n)
    if n <= 1
        return n
    end
    return fib(n-1) + fib(n-2)
end

function fibonacci_cpu(n=35, count=20)
    start = time()
    for _ in 1:count
        result = fib(n)
    end
    elapsed = time() - start
    @printf("%.6f\\n", elapsed)
end

fibonacci_cpu()