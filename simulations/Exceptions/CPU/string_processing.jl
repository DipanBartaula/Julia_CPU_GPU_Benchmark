using Random
using Printf

function string_processing_cpu(n=500_000)
    # Use Random.randstring
    strings = [Random.randstring(20) for _ in 1:n]
    
    start = time()
    
    # Filter strings that contain "a"
    result = filter(s -> occursin("a", s), strings)
    
    # Sort the filtered results
    sorted = sort(result)
    
    elapsed = time() - start
    @printf("%.6f\n", elapsed)
end

string_processing_cpu()
