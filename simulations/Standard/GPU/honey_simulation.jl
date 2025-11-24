"""
High-End Honey Fluid Simulation with CUDA Acceleration
Features: Navier-Stokes equations, high viscosity, advanced rendering
"""

using CUDA
using Plots
using Printf
using Images
using FileIO
using ColorSchemes
using Statistics

# Simulation Parameters
const NX = 256              # Grid resolution X (reduced for stability)
const NY = 256              # Grid resolution Y
const DT = 0.01             # Time step (increased for visible motion)
const STEPS = 300           # Simulation steps
const FRAMES = 100          # Number of frames to save
const FRAME_INTERVAL = max(1, STEPS ÷ FRAMES)

# Honey Physical Properties
const DENSITY = 1420.0      # kg/m³ (honey density)
const VISCOSITY = 2.0       # Reduced for more visible flow
const GRAVITY = 50.0        # Enhanced gravity for dramatic effect

# Simulation domain
const LX = 1.0              # Domain size X (meters)
const LY = 1.0              # Domain size Y (meters)
const DX = LX / NX
const DY = LY / NY

# Diffusion coefficient
const NU = VISCOSITY / DENSITY

println("Initializing High-End Honey Fluid Simulation")
println("=" ^ 60)
println("Resolution: $(NX)x$(NY)")
println("Viscosity: $(VISCOSITY) Pa·s")
println("Time steps: $(STEPS)")
println("Frames: $(FRAMES)")
println("=" ^ 60)

# CUDA Kernels for Navier-Stokes equations
function advection_kernel!(u_new, v_new, u, v, dt, dx, dy)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    
    nx, ny = size(u)
    
    if i > 1 && i < nx && j > 1 && j < ny
        # Semi-Lagrangian advection
        x = i - dt * u[i, j] / dx
        y = j - dt * v[i, j] / dy
        
        # Clamp to grid bounds
        x = max(1.0, min(Float32(nx), x))
        y = max(1.0, min(Float32(ny), y))
        
        # Bilinear interpolation
        i0 = floor(Int32, x)
        j0 = floor(Int32, y)
        i1 = min(i0 + 1, nx)
        j1 = min(j0 + 1, ny)
        
        sx = x - i0
        sy = y - j0
        
        u_new[i, j] = (1 - sx) * (1 - sy) * u[i0, j0] +
                      sx * (1 - sy) * u[i1, j0] +
                      (1 - sx) * sy * u[i0, j1] +
                      sx * sy * u[i1, j1]
        
        v_new[i, j] = (1 - sx) * (1 - sy) * v[i0, j0] +
                      sx * (1 - sy) * v[i1, j0] +
                      (1 - sx) * sy * v[i0, j1] +
                      sx * sy * v[i1, j1]
    end
    
    return nothing
end

function diffusion_kernel!(u_new, u, nu, dt, dx, dy)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    
    nx, ny = size(u)
    
    if i > 1 && i < nx && j > 1 && j < ny
        laplacian = (u[i+1, j] + u[i-1, j] - 2 * u[i, j]) / (dx * dx) +
                   (u[i, j+1] + u[i, j-1] - 2 * u[i, j]) / (dy * dy)
        
        u_new[i, j] = u[i, j] + nu * dt * laplacian
    end
    
    return nothing
end

function pressure_kernel!(p, u, v, dx, dy, rho)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    
    nx, ny = size(p)
    
    if i > 1 && i < nx && j > 1 && j < ny
        div = ((u[i+1, j] - u[i-1, j]) / (2 * dx) +
               (v[i, j+1] - v[i, j-1]) / (2 * dy))
        
        p[i, j] = 0.25 * (p[i+1, j] + p[i-1, j] + p[i, j+1] + p[i, j-1] - 
                         rho * dx * dx * div)
    end
    
    return nothing
end

function projection_kernel!(u, v, p, dx, dy, rho, dt)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    
    nx, ny = size(u)
    
    if i > 1 && i < nx && j > 1 && j < ny
        u[i, j] -= dt / (rho * dx) * (p[i+1, j] - p[i-1, j]) / 2
        v[i, j] -= dt / (rho * dy) * (p[i, j+1] - p[i, j-1]) / 2
    end
    
    return nothing
end

function add_force_kernel!(v, force, dt)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    
    nx, ny = size(v)
    
    if i <= nx && j <= ny
        v[i, j] += force * dt
    end
    
    return nothing
end

function dye_advection_kernel!(dye_new, dye, u, v, dt, dx, dy)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    
    nx, ny = size(dye)
    
    if i > 1 && i < nx && j > 1 && j < ny
        x = i - dt * u[i, j] / dx
        y = j - dt * v[i, j] / dy
        
        x = max(1.0, min(Float32(nx), x))
        y = max(1.0, min(Float32(ny), y))
        
        i0 = floor(Int32, x)
        j0 = floor(Int32, y)
        i1 = min(i0 + 1, nx)
        j1 = min(j0 + 1, ny)
        
        sx = x - i0
        sy = y - j0
        
        dye_new[i, j] = (1 - sx) * (1 - sy) * dye[i0, j0] +
                        sx * (1 - sy) * dye[i1, j0] +
                        (1 - sx) * sy * dye[i0, j1] +
                        sx * sy * dye[i1, j1]
        
        # Minimal decay for better visibility
        dye_new[i, j] *= 0.9995
    end
    
    return nothing
end

# Initialize fields on CPU first, then transfer to GPU
u_cpu = zeros(Float32, NX, NY)      # Velocity X
v_cpu = zeros(Float32, NX, NY)      # Velocity Y
dye_cpu = zeros(Float32, NX, NY)    # Dye concentration

# Initialize honey pour from top - larger area
pour_width = 40
pour_start = NX÷2 - pour_width÷2
pour_end = NX÷2 + pour_width÷2
dye_cpu[pour_start:pour_end, NY-50:NY] .= 1.0
v_cpu[pour_start:pour_end, NY-50:NY] .= -20.0  # Strong initial velocity

# Add some obstacles/platforms for honey to flow over
# Platform 1
dye_cpu[NX÷4-10:NX÷4+10, NY÷2] .= 0.5
# Platform 2  
dye_cpu[3*NX÷4-10:3*NX÷4+10, NY÷3] .= 0.5

# Transfer to GPU
u = CuArray(u_cpu)
v = CuArray(v_cpu)
dye = CuArray(dye_cpu)
u_new = CUDA.zeros(Float32, NX, NY)
v_new = CUDA.zeros(Float32, NX, NY)
p = CUDA.zeros(Float32, NX, NY)

# CUDA kernel launch configuration
threads = (16, 16)
blocks = (cld(NX, threads[1]), cld(NY, threads[2]))

# Storage for frames
frames = []

println("\nStarting simulation...")
progress_step = STEPS ÷ 20

for step in 1:STEPS
    global u, v, u_new, v_new, p, dye
    
    # Advection
    @cuda threads=threads blocks=blocks advection_kernel!(u_new, v_new, u, v, 
                                                          Float32(DT), Float32(DX), Float32(DY))
    u, u_new = u_new, u
    v, v_new = v_new, v
    
    # Diffusion (fewer iterations for faster flow)
    for _ in 1:2
        @cuda threads=threads blocks=blocks diffusion_kernel!(u_new, u, Float32(NU), 
                                                              Float32(DT), Float32(DX), Float32(DY))
        u, u_new = u_new, u
        
        @cuda threads=threads blocks=blocks diffusion_kernel!(v_new, v, Float32(NU), 
                                                              Float32(DT), Float32(DX), Float32(DY))
        v, v_new = v_new, v
    end
    
    # Add gravity
    @cuda threads=threads blocks=blocks add_force_kernel!(v, Float32(-GRAVITY), Float32(DT))
    
    # Pressure projection (fewer iterations for performance)
    for _ in 1:10
        @cuda threads=threads blocks=blocks pressure_kernel!(p, u, v, Float32(DX), 
                                                             Float32(DY), Float32(DENSITY))
    end
    
    # Apply pressure gradient
    @cuda threads=threads blocks=blocks projection_kernel!(u, v, p, Float32(DX), 
                                                           Float32(DY), Float32(DENSITY), Float32(DT))
    
    # Advect dye for visualization
    @cuda threads=threads blocks=blocks dye_advection_kernel!(u_new, dye, u, v, 
                                                              Float32(DT), Float32(DX), Float32(DY))
    dye .= u_new
    
    # Continuous honey injection - more frequent
    if step % 5 == 0
        # Create injection on CPU then copy to GPU
        injection_mask = zeros(Float32, NX, NY)
        pour_width = 30
        pour_start = NX÷2 - pour_width÷2
        pour_end = NX÷2 + pour_width÷2
        injection_mask[pour_start:pour_end, NY-40:NY] .= 1.0
        injection_mask_gpu = CuArray(injection_mask)
        
        dye .= max.(dye, injection_mask_gpu)
        
        injection_vel = zeros(Float32, NX, NY)
        injection_vel[pour_start:pour_end, NY-40:NY] .= -15.0
        injection_vel_gpu = CuArray(injection_vel)
        
        v .= v .+ injection_vel_gpu
    end
    
    # Progress indicator
    if step % progress_step == 0
        println("Progress: $(round(100*step/STEPS, digits=1))%")
    end
    
    # Save frames
    if step % FRAME_INTERVAL == 0 || step == 1
        frame_data = Array(dye)
        push!(frames, copy(frame_data))
        println("  [Frame] Captured frame $(length(frames))")
    end
end

println("\n[Rendering] Creating high-quality visualization...")

# Create high-quality plots
anim = @animate for (idx, frame) in enumerate(frames)
    # Calculate velocity magnitude for overlay
    u_cpu = Array(u)
    v_cpu = Array(v)
    vel_mag = sqrt.(u_cpu.^2 .+ v_cpu.^2)
    
    # Create main plot with honey gradient - enhanced contrast
    heatmap(frame', 
           color=:thermal,
           clims=(0, 1),
           aspect_ratio=:equal,
           framestyle=:box,
           title="Honey Fluid Simulation (Frame $idx/$FRAMES)",
           xlabel="X Position",
           ylabel="Y Position",
           colorbar_title="Honey Concentration",
           size=(800, 800),
           dpi=300,
           margin=5Plots.mm,
           background_color=:black)
    
    # Add velocity field overlay
    step_size = 20
    quiver!(
        [i for i in 1:step_size:NX for j in 1:step_size:NY],
        [j for i in 1:step_size:NX for j in 1:step_size:NY],
        quiver=(
            [u_cpu[i,j]*10 for i in 1:step_size:NX for j in 1:step_size:NY],
            [v_cpu[i,j]*10 for i in 1:step_size:NX for j in 1:step_size:NY]
        ),
        color=:white,
        alpha=0.6,
        arrow=:closed
    )
end

# Save as GIF with slower framerate for better viewing
println("\n[Saving] Saving simulation as GIF...")
gif(anim, "honey_simulation.gif", fps=10)
println("[Success] Saved: honey_simulation.gif")

# Save high-resolution final frame
println("\n[Saving] Saving high-resolution final frame...")
final_frame = frames[end]
p1 = heatmap(final_frame',
            color=:thermal,
            aspect_ratio=:equal,
            framestyle=:box,
            title="Honey Fluid Simulation - Final State",
            xlabel="X Position",
            ylabel="Y Position",
            colorbar_title="Honey Concentration",
            size=(1200, 1200),
            dpi=300,
            background_color=:black)
savefig(p1, "honey_final_state.png")
println("[Success] Saved: honey_final_state.png")

# Create velocity magnitude visualization
u_final = Array(u)
v_final = Array(v)
vel_mag_final = sqrt.(u_final.^2 .+ v_final.^2)

p2 = heatmap(vel_mag_final',
            color=:viridis,
            aspect_ratio=:equal,
            framestyle=:box,
            title="Velocity Magnitude Field",
            xlabel="X Position",
            ylabel="Y Position",
            colorbar_title="Velocity (m/s)",
            size=(1200, 1200),
            dpi=300)
savefig(p2, "honey_velocity_field.png")
println("[Success] Saved: honey_velocity_field.png")

# Statistics
println("\n" * "=" ^ 60)
println("Simulation Statistics:")
println("=" ^ 60)
println("Total steps: $STEPS")
println("Frames generated: $(length(frames))")
println("Final max velocity: $(round(maximum(vel_mag_final), digits=3)) m/s")
println("Final max concentration: $(round(maximum(final_frame), digits=3))")
println("Average velocity magnitude: $(round(mean(vel_mag_final), digits=5)) m/s")
println("=" ^ 60)
println("\n[Complete] Simulation complete! Check the output files:")
println("   * honey_simulation.gif")
println("   * honey_final_state.png")
println("   * honey_velocity_field.png")