"""
Material Point Method (MPM) Simulation
Granular Column Collapse - Shows particle-based continuum mechanics
"""

using LinearAlgebra
using Statistics
using Plots
using Printf

println("="^70)
println("MPM SIMULATION: Granular Column Collapse")
println("="^70)

# ============================================
# 1. SIMULATION PARAMETERS
# ============================================

# Domain
const DOMAIN_X = 2.0        # meters
const DOMAIN_Y = 3.0        # meters
const GRID_SIZE = 0.05      # Grid cell size
const NX = Int(DOMAIN_X / GRID_SIZE)
const NY = Int(DOMAIN_Y / GRID_SIZE)

# Material properties (sand)
const DENSITY = 1600.0      # kg/m³
const E_MODULUS = 1e6       # Young's modulus (Pa)
const POISSON = 0.3         # Poisson's ratio
const FRICTION_ANGLE = 30.0 # Internal friction angle (degrees)
const GRAVITY = 9.81        # m/s²

# Simulation
const DT = 0.001            # Time step (s)
const TOTAL_TIME = 2.0      # Total simulation time
const STEPS = Int(TOTAL_TIME / DT)
const FRAMES = 100
const FRAME_INTERVAL = max(1, STEPS ÷ FRAMES)

# Particle setup
const PARTICLES_PER_CELL = 4
const PARTICLE_SPACING = GRID_SIZE / sqrt(PARTICLES_PER_CELL)

println("\nDomain: $(DOMAIN_X)m × $(DOMAIN_Y)m")
println("Grid: $(NX) × $(NY) cells")
println("Particle spacing: $(round(PARTICLE_SPACING*1000, digits=1))mm")
println("Time step: $(DT)s, Total time: $(TOTAL_TIME)s")

# ============================================
# 2. PARTICLE INITIALIZATION
# ============================================

struct Particle
    pos::Vector{Float64}    # Position [x, y]
    vel::Vector{Float64}    # Velocity [vx, vy]
    mass::Float64           # Mass
    volume::Float64         # Volume
    stress::Matrix{Float64} # Cauchy stress tensor
    F::Matrix{Float64}      # Deformation gradient
end

function create_column_particles(x_center, y_bottom, width, height)
    """Create particles in a rectangular column"""
    particles = Particle[]
    
    x_start = x_center - width/2
    x_end = x_center + width/2
    y_start = y_bottom
    y_end = y_bottom + height
    
    # Grid of particles
    x_range = x_start:PARTICLE_SPACING:x_end
    y_range = y_start:PARTICLE_SPACING:y_end
    
    particle_volume = PARTICLE_SPACING^2
    particle_mass = DENSITY * particle_volume
    
    for x in x_range, y in y_range
        # Add small randomization for natural packing
        x_jitter = (rand() - 0.5) * PARTICLE_SPACING * 0.1
        y_jitter = (rand() - 0.5) * PARTICLE_SPACING * 0.1
        
        p = Particle(
            [x + x_jitter, y + y_jitter],  # Position
            [0.0, 0.0],                     # Velocity
            particle_mass,                  # Mass
            particle_volume,                # Volume
            zeros(2, 2),                    # Stress
            [1.0 0.0; 0.0 1.0]             # Deformation gradient (identity)
        )
        push!(particles, p)
    end
    
    return particles
end

# Create column in center
column_width = 0.3
column_height = 1.0
x_center = DOMAIN_X / 2
y_bottom = 0.5

particles = create_column_particles(x_center, y_bottom, column_width, column_height)

println("\n[Particles] Created $(length(particles)) particles")
println("  Column: $(column_width)m wide × $(column_height)m tall")
println("  Center at x=$(x_center)m, base at y=$(y_bottom)m")

# ============================================
# 3. GRID INITIALIZATION
# ============================================

mutable struct GridNode
    mass::Float64
    momentum::Vector{Float64}
    force::Vector{Float64}
end

function create_grid(nx, ny)
    return [[GridNode(0.0, [0.0, 0.0], [0.0, 0.0]) for j in 1:ny] for i in 1:nx]
end

grid = create_grid(NX, NY)

# ============================================
# 4. MPM FUNCTIONS
# ============================================

function quadratic_bspline(x)
    """Quadratic B-spline weight function"""
    abs_x = abs(x)
    if abs_x < 0.5
        return 0.75 - abs_x^2
    elseif abs_x < 1.5
        return 0.5 * (1.5 - abs_x)^2
    else
        return 0.0
    end
end

function get_affected_nodes(pos, grid_size)
    """Get grid nodes affected by particle"""
    i_base = floor(Int, pos[1] / grid_size)
    j_base = floor(Int, pos[2] / grid_size)
    
    nodes = []
    weights = []
    grads = []
    
    for i in max(1, i_base-1):min(NX, i_base+2)
        for j in max(1, j_base-1):min(NY, j_base+2)
            # Distance in grid coordinates
            dx = pos[1] / grid_size - i
            dy = pos[2] / grid_size - j
            
            # Weight and gradient
            wx = quadratic_bspline(dx)
            wy = quadratic_bspline(dy)
            w = wx * wy
            
            if w > 1e-10
                # Gradient of weight function
                dwx = dx > 0 ? -2*dx : (dx < -0.5 ? (1.5 + dx) : 2*dx)
                dwy = dy > 0 ? -2*dy : (dy < -0.5 ? (1.5 + dy) : 2*dy)
                
                grad = [dwx * wy / grid_size, wx * dwy / grid_size]
                
                push!(nodes, (i, j))
                push!(weights, w)
                push!(grads, grad)
            end
        end
    end
    
    return nodes, weights, grads
end

# ============================================
# 5. MPM ALGORITHM
# ============================================

println("\n[MPM] Starting simulation...")

frames = []
progress_interval = max(1, STEPS ÷ 20)

for step in 1:STEPS
    # Reset grid
    for i in 1:NX, j in 1:NY
        grid[i][j].mass = 0.0
        grid[i][j].momentum = [0.0, 0.0]
        grid[i][j].force = [0.0, 0.0]
    end
    
    # Particle to Grid (P2G)
    for p in particles
        nodes, weights, grads = get_affected_nodes(p.pos, GRID_SIZE)
        
        for (idx, (i, j)) in enumerate(nodes)
            w = weights[idx]
            
            # Transfer mass and momentum
            grid[i][j].mass += w * p.mass
            grid[i][j].momentum += w * p.mass * p.vel
        end
    end
    
    # Compute grid velocities
    for i in 1:NX, j in 1:NY
        if grid[i][j].mass > 1e-10
            grid[i][j].momentum ./= grid[i][j].mass
        end
    end
    
    # Apply forces on grid
    for p in particles
        nodes, weights, grads = get_affected_nodes(p.pos, GRID_SIZE)
        
        for (idx, (i, j)) in enumerate(nodes)
            grad = grads[idx]
            
            # Internal forces from stress
            force = -p.volume * (p.stress * grad)
            grid[i][j].force += force
            
            # Gravity
            grid[i][j].force += weights[idx] * p.mass * [0.0, -GRAVITY]
        end
    end
    
    # Update grid velocities
    for i in 1:NX, j in 1:NY
        if grid[i][j].mass > 1e-10
            grid[i][j].momentum += grid[i][j].force * DT
        end
    end
    
    # Boundary conditions on grid
    for i in 1:NX, j in 1:NY
        if grid[i][j].mass > 1e-10
            # Floor (y=0)
            if j == 1 && grid[i][j].momentum[2] < 0
                grid[i][j].momentum[2] = 0.0
                grid[i][j].momentum[1] *= 0.95  # Friction
            end
            
            # Walls (x=0 and x=DOMAIN_X)
            if (i == 1 && grid[i][j].momentum[1] < 0) || 
               (i == NX && grid[i][j].momentum[1] > 0)
                grid[i][j].momentum[1] = 0.0
            end
        end
    end
    
    # Grid to Particle (G2P)
    for p in particles
        nodes, weights, grads = get_affected_nodes(p.pos, GRID_SIZE)
        
        # Update velocity and position
        vel_new = [0.0, 0.0]
        vel_grad = zeros(2, 2)
        
        for (idx, (i, j)) in enumerate(nodes)
            w = weights[idx]
            grad = grads[idx]
            
            if grid[i][j].mass > 1e-10
                v_grid = grid[i][j].momentum
                vel_new += w * v_grid
                vel_grad += v_grid * grad'
            end
        end
        
        p.vel .= vel_new
        p.pos .+= p.vel * DT
        
        # Update deformation gradient
        p.F += DT * vel_grad * p.F
        
        # Simple elastic stress update
        J = det(p.F)
        if J > 0.1  # Prevent inversion
            # Simplified stress (linear elasticity)
            strain = 0.5 * (p.F + p.F') .- I(2)
            trace_strain = tr(strain)
            
            lambda = E_MODULUS * POISSON / ((1 + POISSON) * (1 - 2*POISSON))
            mu = E_MODULUS / (2 * (1 + POISSON))
            
            p.stress = lambda * trace_strain * I(2) + 2 * mu * strain
        end
    end
    
    # Progress
    if step % progress_interval == 0
        println("  Progress: $(round(100*step/STEPS, digits=1))% - Time: $(round(step*DT, digits=2))s")
    end
    
    # Capture frames
    if step % FRAME_INTERVAL == 0 || step == 1
        positions = hcat([p.pos for p in particles]...)'
        push!(frames, copy(positions))
    end
end

println("  Simulation complete!")

# ============================================
# 6. VISUALIZATION
# ============================================

println("\n[Visualization] Creating animation...")

anim = @animate for (idx, frame) in enumerate(frames)
    time = (idx - 1) * FRAME_INTERVAL * DT
    
    scatter(frame[:, 1], frame[:, 2],
        markersize=3,
        markercolor=:brown,
        markerstrokewidth=0,
        xlims=(0, DOMAIN_X),
        ylims=(0, DOMAIN_Y),
        aspect_ratio=:equal,
        title="MPM: Granular Column Collapse",
        xlabel="X Position (m)",
        ylabel="Y Position (m)",
        size=(800, 1000),
        dpi=150,
        background_color=:lightgray,
        legend=false
    )
    
    # Add ground line
    plot!([0, DOMAIN_X], [0, 0], color=:black, linewidth=3)
    
    # Add time annotation
    annotate!(0.1, DOMAIN_Y-0.2, text("Time: $(round(time, digits=2))s", 12, :black, :left))
    annotate!(0.1, DOMAIN_Y-0.4, text("Particles: $(length(particles))", 10, :black, :left))
end

gif(anim, "mpm_column_collapse.gif", fps=15)
println("[Success] Saved: mpm_column_collapse.gif")

# Final state
final_frame = frames[end]
p_final = scatter(final_frame[:, 1], final_frame[:, 2],
    markersize=4,
    markercolor=:brown,
    markerstrokewidth=0,
    xlims=(0, DOMAIN_X),
    ylims=(0, DOMAIN_Y),
    aspect_ratio=:equal,
    title="MPM: Final State - Column Collapse",
    xlabel="X Position (m)",
    ylabel="Y Position (m)",
    size=(900, 1100),
    dpi=300,
    background_color=:lightgray,
    legend=false
)
plot!(p_final, [0, DOMAIN_X], [0, 0], color=:black, linewidth=3)
savefig(p_final, "mpm_final_state.png")
println("[Success] Saved: mpm_final_state.png")

# ============================================
# 7. ANALYSIS
# ============================================

println("\n" * "="^70)
println("MPM SIMULATION RESULTS")
println("="^70)

initial_frame = frames[1]
final_frame = frames[end]

# Calculate spread
initial_width = maximum(initial_frame[:, 1]) - minimum(initial_frame[:, 1])
final_width = maximum(final_frame[:, 1]) - minimum(final_frame[:, 1])
spread_ratio = final_width / initial_width

initial_height = maximum(initial_frame[:, 2]) - minimum(initial_frame[:, 2])
final_height = maximum(final_frame[:, 2]) - minimum(final_frame[:, 2])

println("\nColumn Geometry:")
println("  Initial width: $(round(initial_width*100, digits=1)) cm")
println("  Final width: $(round(final_width*100, digits=1)) cm")
println("  Spread ratio: $(round(spread_ratio, digits=2))")
println("\n  Initial height: $(round(initial_height*100, digits=1)) cm")
println("  Final height: $(round(final_height*100, digits=1)) cm")
println("  Height reduction: $(round(100*(1 - final_height/initial_height), digits=1))%")

println("\nMaterial Properties:")
println("  Density: $DENSITY kg/m³")
println("  Young's Modulus: $(E_MODULUS/1e6) MPa")
println("  Friction Angle: $(FRICTION_ANGLE)°")

println("\nSimulation Parameters:")
println("  Total particles: $(length(particles))")
println("  Grid cells: $(NX)×$(NY)")
println("  Time steps: $STEPS")
println("  Simulation time: $(TOTAL_TIME)s")

println("\nOutput Files:")
println("  * mpm_column_collapse.gif - Collapse animation")
println("  * mpm_final_state.png - Final state")

println("="^70)
println("\n[Complete] MPM simulation finished!\n")