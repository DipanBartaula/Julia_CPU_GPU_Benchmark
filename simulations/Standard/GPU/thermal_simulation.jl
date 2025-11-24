"""
CAE Simulation: Transient Heat Transfer in Engine Block
Shows realistic thermal distribution with color mapping
"""

using SparseArrays
using LinearAlgebra
using Plots
using ColorSchemes
using Printf

println("="^70)
println("CAE SIMULATION: Transient Heat Transfer - Engine Block")
println("="^70)

# ============================================
# 1. PROBLEM SETUP
# ============================================

# Geometry (simplified engine block cross-section)
const WIDTH = 0.3           # meters
const HEIGHT = 0.2          # meters
const DEPTH = 0.1           # meters

# Material properties (Aluminum)
const K_THERMAL = 205.0     # Thermal conductivity (W/m·K)
const CP = 900.0            # Specific heat (J/kg·K)
const DENSITY = 2700.0      # Density (kg/m³)
const ALPHA = K_THERMAL / (DENSITY * CP)  # Thermal diffusivity

# Simulation parameters
const NX = 80               # Grid points X
const NY = 60               # Grid points Y
const DT = 0.1              # Time step (s)
const TOTAL_TIME = 60.0     # Total simulation time (s)
const STEPS = Int(TOTAL_TIME / DT)
const FRAMES = 100

# Temperatures
const T_AMBIENT = 25.0      # Ambient temperature (°C)
const T_COMBUSTION = 800.0  # Combustion chamber temp (°C)
const T_COOLANT = 80.0      # Coolant temperature (°C)

println("\nMaterial: Aluminum")
println("  Thermal Conductivity: $K_THERMAL W/m·K")
println("  Thermal Diffusivity: $(round(ALPHA*1e6, digits=2)) mm²/s")
println("\nSimulation:")
println("  Grid: $(NX)x$(NY)")
println("  Time steps: $STEPS")
println("  Total time: $(TOTAL_TIME)s")

# ============================================
# 2. INITIALIZE TEMPERATURE FIELD
# ============================================

# Create grid
dx = WIDTH / (NX - 1)
dy = HEIGHT / (NY - 1)
x = range(0, WIDTH, length=NX)
y = range(0, HEIGHT, length=NY)

# Initialize temperature field
T = fill(T_AMBIENT, NX, NY)
T_new = copy(T)

# Create engine block geometry with combustion chamber
function create_engine_geometry(nx, ny)
    """Define regions: 1=solid, 0=void"""
    geom = ones(Bool, nx, ny)
    
    # Combustion chamber (circular void)
    cx, cy = nx÷2, ny÷2
    radius = min(nx, ny) ÷ 5
    
    for i in 1:nx, j in 1:ny
        dist = sqrt((i-cx)^2 + (j-cy)^2)
        if dist < radius
            geom[i, j] = false  # Void
        end
    end
    
    # Cooling channels (rectangular)
    channel_width = nx ÷ 15
    
    # Left cooling channel
    geom[nx÷4-channel_width÷2:nx÷4+channel_width÷2, 1:ny÷4] .= false
    
    # Right cooling channel  
    geom[3*nx÷4-channel_width÷2:3*nx÷4+channel_width÷2, 1:ny÷4] .= false
    
    return geom
end

geometry = create_engine_geometry(NX, NY)

println("\n[Geometry] Engine block geometry created")
println("  Combustion chamber: Central circular region")
println("  Cooling channels: 2 vertical channels")

# ============================================
# 3. BOUNDARY CONDITIONS
# ============================================

function apply_boundary_conditions!(T, geometry, nx, ny)
    """Apply thermal boundary conditions"""
    
    # Combustion chamber boundary (hot)
    cx, cy = nx÷2, ny÷2
    radius = min(nx, ny) ÷ 5
    
    for i in 1:nx, j in 1:ny
        dist = sqrt((i-cx)^2 + (j-cy)^2)
        if abs(dist - radius) < 2 && geometry[i, j]
            T[i, j] = T_COMBUSTION
        end
    end
    
    # Cooling channel boundaries (cold)
    channel_width = nx ÷ 15
    
    # Left channel
    for i in nx÷4-channel_width÷2:nx÷4+channel_width÷2
        for j in 1:ny÷4
            if j == 1 || j == ny÷4 || i == nx÷4-channel_width÷2 || i == nx÷4+channel_width÷2
                if geometry[i, j]
                    T[i, j] = T_COOLANT
                end
            end
        end
    end
    
    # Right channel
    for i in 3*nx÷4-channel_width÷2:3*nx÷4+channel_width÷2
        for j in 1:ny÷4
            if j == 1 || j == ny÷4 || i == 3*nx÷4-channel_width÷2 || i == 3*nx÷4+channel_width÷2
                if geometry[i, j]
                    T[i, j] = T_COOLANT
                end
            end
        end
    end
    
    # Outer boundaries (convection to ambient)
    T[1, :] .= T_AMBIENT
    T[nx, :] .= T_AMBIENT
    T[:, 1] .= T_AMBIENT
    T[:, ny] .= T_AMBIENT
end

apply_boundary_conditions!(T, geometry, NX, NY)

# ============================================
# 4. TIME INTEGRATION
# ============================================

println("\n[Solver] Running transient heat transfer simulation...")

# Stability criterion
dx2 = dx * dx
dy2 = dy * dy
dt_stable = 0.25 * min(dx2, dy2) / (2 * ALPHA)

if DT > dt_stable
    println("  WARNING: Time step may be unstable!")
    println("  Recommended: dt < $(round(dt_stable, digits=3))s")
end

frames = []
frame_interval = max(1, STEPS ÷ FRAMES)
progress_interval = max(1, STEPS ÷ 20)

for step in 1:STEPS
    # Finite difference heat equation (explicit)
    for i in 2:NX-1, j in 2:NY-1
        if geometry[i, j]  # Only update solid regions
            T_new[i, j] = T[i, j] + ALPHA * DT * (
                (T[i+1, j] - 2*T[i, j] + T[i-1, j]) / dx2 +
                (T[i, j+1] - 2*T[i, j] + T[i, j-1]) / dy2
            )
        end
    end
    
    T .= T_new
    
    # Reapply boundary conditions
    apply_boundary_conditions!(T, geometry, NX, NY)
    
    # Progress
    if step % progress_interval == 0
        println("  Progress: $(round(100*step/STEPS, digits=1))% - Time: $(round(step*DT, digits=1))s")
    end
    
    # Capture frames
    if step % frame_interval == 0 || step == 1
        frame_data = copy(T)
        # Mask voids
        frame_data[.!geometry] .= NaN
        push!(frames, frame_data)
    end
end

println("  Simulation complete!")

# ============================================
# 5. POST-PROCESSING
# ============================================

println("\n[Analysis] Calculating thermal metrics...")

T_final = copy(T)
T_final[.!geometry] .= NaN

max_temp = maximum(filter(!isnan, T_final))
min_temp = minimum(filter(!isnan, T_final))
avg_temp = mean(filter(!isnan, T_final))

# Calculate heat flux
heat_flux = zeros(NX, NY)
for i in 2:NX-1, j in 2:NY-1
    if geometry[i, j]
        dT_dx = (T[i+1, j] - T[i-1, j]) / (2*dx)
        dT_dy = (T[i, j+1] - T[i, j-1]) / (2*dy)
        heat_flux[i, j] = K_THERMAL * sqrt(dT_dx^2 + dT_dy^2)
    end
end

max_flux = maximum(heat_flux[geometry])

println("  Maximum Temperature: $(round(max_temp, digits=1))°C")
println("  Minimum Temperature: $(round(min_temp, digits=1))°C")
println("  Average Temperature: $(round(avg_temp, digits=1))°C")
println("  Maximum Heat Flux: $(round(max_flux/1e3, digits=1)) kW/m²")

# ============================================
# 6. VISUALIZATION
# ============================================

println("\n[Visualization] Creating thermal maps...")

# Create enhanced visualizations
anim = @animate for (idx, frame) in enumerate(frames)
    time = (idx - 1) * frame_interval * DT
    
    # Main temperature plot
    p1 = heatmap(x*1000, y*1000, frame',
        c=:thermal,
        clims=(T_COOLANT, T_COMBUSTION),
        aspect_ratio=:equal,
        title="Engine Block Temperature Distribution",
        xlabel="X Position (mm)",
        ylabel="Y Position (mm)",
        colorbar_title="Temperature (°C)",
        size=(1000, 700),
        dpi=200,
        margin=5Plots.mm
    )
    
    # Add annotations
    annotate!(p1, WIDTH*500, HEIGHT*900, 
        text("Time: $(round(time, digits=1))s", 12, :white, :left))
    annotate!(p1, WIDTH*500, HEIGHT*850,
        text("Max Temp: $(round(maximum(filter(!isnan, frame)), digits=1))°C", 10, :white, :left))
    
    # Add combustion chamber label
    annotate!(p1, WIDTH*500, HEIGHT*500,
        text("COMBUSTION\nCHAMBER", 10, :yellow, :center))
    
    p1
end

# Save animation
println("\n[Saving] Saving thermal animation...")
gif(anim, "cae_thermal_engine.gif", fps=12)
println("[Success] Saved: cae_thermal_engine.gif")

# Create final state visualization
p_final = heatmap(x*1000, y*1000, T_final',
    c=:thermal,
    clims=(T_COOLANT, T_COMBUSTION),
    aspect_ratio=:equal,
    title="Engine Block - Steady State Temperature",
    xlabel="X Position (mm)",
    ylabel="Y Position (mm)",
    colorbar_title="Temperature (°C)",
    size=(1200, 800),
    dpi=300
)
savefig(p_final, "cae_thermal_final.png")
println("[Success] Saved: cae_thermal_final.png")

# Heat flux visualization
heat_flux_masked = copy(heat_flux)
heat_flux_masked[.!geometry] .= NaN

p_flux = heatmap(x*1000, y*1000, heat_flux_masked'/1e3,
    c=:matter,
    aspect_ratio=:equal,
    title="Heat Flux Distribution",
    xlabel="X Position (mm)",
    ylabel="Y Position (mm)",
    colorbar_title="Heat Flux (kW/m²)",
    size=(1200, 800),
    dpi=300
)
savefig(p_flux, "cae_heat_flux.png")
println("[Success] Saved: cae_heat_flux.png")

# ============================================
# 7. RESULTS SUMMARY
# ============================================

println("\n" * "="^70)
println("THERMAL ANALYSIS RESULTS")
println("="^70)
println("Temperature Distribution:")
println("  Maximum: $(round(max_temp, digits=1))°C")
println("  Minimum: $(round(min_temp, digits=1))°C")
println("  Average: $(round(avg_temp, digits=1))°C")
println("  Range: $(round(max_temp - min_temp, digits=1))°C")
println("\nHeat Transfer:")
println("  Maximum Heat Flux: $(round(max_flux/1e3, digits=1)) kW/m²")
println("  Thermal Diffusivity: $(round(ALPHA*1e6, digits=2)) mm²/s")
println("\nCooling Performance:")
println("  Temperature drop: $(round(T_COMBUSTION - avg_temp, digits=1))°C")
println("  Cooling efficiency: $(round(100*(T_COMBUSTION - avg_temp)/(T_COMBUSTION - T_COOLANT), digits=1))%")
println("\nOutput Files:")
println("  * cae_thermal_engine.gif - Temperature evolution")
println("  * cae_thermal_final.png - Final temperature field")
println("  * cae_heat_flux.png - Heat flux distribution")
println("="^70)
println("\n[Complete] Thermal simulation finished!")