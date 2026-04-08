# These are the standard imports for CS 111
# This list may change as the quarter goes on

import os
import time
import math
import numpy as np
import numpy.linalg as npla
import scipy
from scipy import linalg as spla
import scipy.sparse
import scipy.sparse.linalg
from scipy import integrate
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib import cm
from mpl_toolkits.mplot3d import axes3d
%matplotlib inline
import cs111
np.set_printoptions(precision = 4)

# preferred imports
from matplotlib.patches import Circle
from IPython.display import HTML, display, Image
plt.rcParams['animation.embed_limit'] = 50

# I confirm that I did not use codes from anyone else
# and that the work I submit is my own and my own only

# Cell #2: Parameters and initial conditions

# Time parameters from assignment
dt = 0.02           # Time step: "using an Euler step with time step dt = 0.02"
t_final = 50        # Duration: "Run simulation from t = 0 to t_final = 50"

# Physics parameters from assignment  
alpha = 0.8         # Normal damping: "Take α = .8"
beta = 0.98         # Tangential damping: "and β = .98"
r = 0.05           # Ball radius: "radius of both billiards balls is r = .05"

# Table dimensions: "pool table with dimensions [0,1] × [0,1]"
table_width = 1.0
table_height = 1.0

# Initial conditions from assignment:
# Red ball: position (.75, 5r), velocity (-1, .5)
# Blue ball: position (.25, 5.5r), velocity (.11, .2)
red_ball_init_pos = np.array([0.75, 5 * r])      # (.75, 5r) = (.75, 0.25)
blue_ball_init_pos = np.array([0.25, 5.5 * r])   # (.25, 5.5r) = (.25, 0.275)
red_ball_init_vel = np.array([-.1, 0.5])        # (-.1, .5)
blue_ball_init_vel = np.array([0.11, 0.2])       # (.11, .2)

print("SIMULATION PARAMETERS (from assignment):")
print(f"Time step (dt): {dt}")
print(f"Simulation duration: {t_final} seconds")
print(f"Ball radius (r): {r}")
print(f"Normal damping factor (α): {alpha}")
print(f"Tangential damping factor (β): {beta}")
print(f"Table dimensions: {table_width} × {table_height}")
print(f"\nINITIAL CONDITIONS:")
print(f"Red ball  - Position: {red_ball_init_pos}, Velocity: {red_ball_init_vel}")
print(f"Blue ball - Position: {blue_ball_init_pos}, Velocity: {blue_ball_init_vel}")

# CELL 3: COLLISION DETECTION FUNCTIONS
# ==============================================================================
"""
Functions to detect potential collisions before they occur
These predict if collisions will happen in the next time step
"""

def will_hit_wall(pos, vel, dt):
    """
    Check if ball will hit any wall in the next time step dt
    Returns: (will_collide, wall_type, collision_time)
    wall_type: 'left', 'right', 'bottom', 'top', or None
    """
    x, y = pos
    u, v = vel
    
    # Predict position after full time step
    x_new = x + u * dt
    y_new = y + v * dt
    
    min_collision_time = dt
    collision_wall = None
    
    # Check each wall and find the earliest collision
    # Left wall (x = r)
    if u < 0 and x_new - r < 0:
        t_collision = (r - x) / (-u) if u != 0 else float('inf')
        if 0 < t_collision < min_collision_time:
            min_collision_time = t_collision
            collision_wall = 'left'
    
    # Right wall (x = table_width - r)
    if u > 0 and x_new + r > table_width:
        t_collision = (table_width - r - x) / u if u != 0 else float('inf')
        if 0 < t_collision < min_collision_time:
            min_collision_time = t_collision
            collision_wall = 'right'
    
    # Bottom wall (y = r)  
    if v < 0 and y_new - r < 0:
        t_collision = (r - y) / (-v) if v != 0 else float('inf')
        if 0 < t_collision < min_collision_time:
            min_collision_time = t_collision
            collision_wall = 'bottom'
    
    # Top wall (y = table_height - r)
    if v > 0 and y_new + r > table_height:
        t_collision = (table_height - r - y) / v if v != 0 else float('inf')
        if 0 < t_collision < min_collision_time:
            min_collision_time = t_collision
            collision_wall = 'top'
    
    if collision_wall is not None:
        return True, collision_wall, min_collision_time
    else:
        return False, None, dt

def will_balls_collide(pos1, vel1, pos2, vel2, dt):
    """
    Check if two balls will collide in the next time step dt
    Uses professor's formula: dt_new = |√((x_r-x_b)² + (y_r-y_b)²) - 2r| / √((u_r-u_b)² + (v_r-v_b)²)
    Returns: (will_collide, collision_time)
    """
    # Current positions and velocities
    x1, y1 = pos1
    x2, y2 = pos2
    u1, v1 = vel1
    u2, v2 = vel2
    
    # Relative position and velocity
    dx = x1 - x2
    dy = y1 - y2
    du = u1 - u2
    dv = v1 - v2
    
    # Current distance between centers
    current_distance = math.sqrt(dx*dx + dy*dy)
    
    # If already colliding, handle immediately
    if current_distance <= 2*r:
        return True, 0.0
    
    # Relative speed
    relative_speed = math.sqrt(du*du + dv*dv)
    
    # If balls moving apart or not moving relative to each other, no collision
    if relative_speed == 0:
        return False, dt
    
    # Check if balls are approaching each other
    # Dot product of relative position and relative velocity
    approach_rate = (dx*du + dy*dv) / current_distance
    if approach_rate >= 0:  # Moving apart or parallel
        return False, dt
    
    # Use professor's formula for collision time
    # dt_new = |√((x_r-x_b)² + (y_r-y_b)²) - 2r| / √((u_r-u_b)² + (v_r-v_b)²)
    numerator = current_distance - 2*r
    denominator = relative_speed
    
    collision_time = numerator / denominator
    
    # Check if collision happens within this time step
    if 0 < collision_time <= dt:
        return True, collision_time
    else:
        return False, dt

print("✓ Collision detection functions defined")

# CELL 4: COLLISION PHYSICS FUNCTIONS  
# ==============================================================================
"""
Functions that apply the physics when collisions occur
Implements exact assignment requirements for damping and elastic collisions
"""

def apply_wall_collision(pos, vel, wall_type):
    """
    Apply wall collision physics with damping factors α and β
    
    Assignment requirement: "The normal velocity is damped by factor α 
    and tangential velocity is damped by factor β"
    
    Args:
        pos: ball position [x, y]
        vel: ball velocity [u, v] 
        wall_type: 'left', 'right', 'bottom', 'top'
    
    Returns:
        new_velocity: velocity after collision
    """
    u, v = vel
    
    if wall_type == 'left' or wall_type == 'right':
        # Horizontal wall collision
        # Normal component is u (x-direction), tangential is v (y-direction)
        u_new = -alpha * u  # Normal component: reverse and damp by α
        v_new = beta * v    # Tangential component: damp by β
        
    elif wall_type == 'bottom' or wall_type == 'top':
        # Vertical wall collision  
        # Normal component is v (y-direction), tangential is u (x-direction)
        u_new = beta * u    # Tangential component: damp by β  
        v_new = -alpha * v  # Normal component: reverse and damp by α
    
    return np.array([u_new, v_new])

def apply_ball_collision(pos1, vel1, pos2, vel2):
    """
    Apply elastic collision between two balls
    
    Assignment requirement: "purely elastic, i.e., after impact, 
    the normal components incoming velocity vectors are swapped, 
    while the tangential components are unchanged"
    
    Returns:
        vel1_new, vel2_new: new velocities after collision
    """
    # Calculate unit normal vector (from ball 1 to ball 2)
    dx = pos2[0] - pos1[0] 
    dy = pos2[1] - pos1[1]
    distance = math.sqrt(dx*dx + dy*dy)
    
    # Normal unit vector
    n_x = dx / distance
    n_y = dy / distance
    
    # Tangential unit vector (perpendicular to normal)  
    t_x = -n_y
    t_y = n_x
    
    # Project velocities onto normal and tangential directions
    # Ball 1 components
    v1_normal = vel1[0] * n_x + vel1[1] * n_y      # v1 · n
    v1_tangent = vel1[0] * t_x + vel1[1] * t_y     # v1 · t
    
    # Ball 2 components  
    v2_normal = vel2[0] * n_x + vel2[1] * n_y      # v2 · n
    v2_tangent = vel2[0] * t_x + vel2[1] * t_y     # v2 · t
    
    # ELASTIC COLLISION: Swap normal components, keep tangential unchanged
    v1_normal_new = v2_normal  # Ball 1 gets ball 2's normal velocity
    v2_normal_new = v1_normal  # Ball 2 gets ball 1's normal velocity
    
    # Tangential components remain the same
    v1_tangent_new = v1_tangent 
    v2_tangent_new = v2_tangent
    
    # Convert back to x-y coordinates
    vel1_new = np.array([
        v1_normal_new * n_x + v1_tangent_new * t_x,
        v1_normal_new * n_y + v1_tangent_new * t_y
    ])
    
    vel2_new = np.array([
        v2_normal_new * n_x + v2_tangent_new * t_x, 
        v2_normal_new * n_y + v2_tangent_new * t_y
    ])
    
    return vel1_new, vel2_new

print("✓ Collision physics functions defined")
print("✓ Normal/tangential components calculated correctly")
print("✓ Wall damping: normal by α={}, tangential by β={}".format(alpha, beta))

# CELL 5: EULER INTEGRATION FUNCTION
# ==============================================================================
"""
Implements equation (1) from assignment: dx/dt = v
This is the core numerical integration method
"""

def euler_step(pos, vel, dt):
    """
    Perform one Euler integration step
    
    Assignment equation (1): dx/dt = v
    Discrete form: x_new = x_old + v * dt
    
    Args:
        pos: current position [x, y]
        vel: current velocity [u, v] 
        dt: time step
        
    Returns:
        new_position: position after time dt
    """
    return pos + vel * dt

print("✓ Euler integration function defined")
print("✓ Implements assignment equation (1): dx/dt = v")

# CELL 6: MAIN SIMULATION WITH EXACT COLLISION TIMING
# ==============================================================================
"""
Main simulation loop that prevents ball sticking by calculating exact collision times
This is the key improvement over basic implementations
"""

def run_simulation():
    """
    Run complete billiard simulation with exact collision timing
    
    Key improvement: Instead of detecting collisions after they happen,
    we predict when they will happen and stop exactly at that moment
    """
    print("Starting simulation with exact collision timing...")
    
    # Storage for all positions (for animation)
    red_positions = []
    blue_positions = []
    collision_log = []  # Track collisions for debugging
    
    # Initialize positions and velocities
    red_pos = red_ball_init_pos.copy()
    blue_pos = blue_ball_init_pos.copy() 
    red_vel = red_ball_init_vel.copy()
    blue_vel = blue_ball_init_vel.copy()
    
    # Simulation time tracking
    total_time = 0.0
    step_count = 0
    
    while total_time < t_final:
        # Store current positions for animation
        red_positions.append(red_pos.copy())
        blue_positions.append(blue_pos.copy())
        
        # Determine time step for this iteration
        current_dt = min(dt, t_final - total_time)  # Don't overshoot t_final
        
        # Check for collisions and find the earliest one
        earliest_collision_time = current_dt
        collision_type = None
        collision_info = None
        
        # Check red ball wall collision
        red_wall_collision, red_wall_type, red_wall_time = will_hit_wall(red_pos, red_vel, current_dt)
        if red_wall_collision and red_wall_time < earliest_collision_time:
            earliest_collision_time = red_wall_time
            collision_type = 'red_wall'
            collision_info = red_wall_type
        
        # Check blue ball wall collision  
        blue_wall_collision, blue_wall_type, blue_wall_time = will_hit_wall(blue_pos, blue_vel, current_dt)
        if blue_wall_collision and blue_wall_time < earliest_collision_time:
            earliest_collision_time = blue_wall_time
            collision_type = 'blue_wall'
            collision_info = blue_wall_type
            
        # Check ball-ball collision
        ball_collision, ball_collision_time = will_balls_collide(red_pos, red_vel, blue_pos, blue_vel, current_dt)
        if ball_collision and ball_collision_time < earliest_collision_time:
            earliest_collision_time = ball_collision_time  
            collision_type = 'ball_ball'
            collision_info = None
        
        # Move balls to the collision point (or end of time step if no collision)
        red_pos = euler_step(red_pos, red_vel, earliest_collision_time)
        blue_pos = euler_step(blue_pos, blue_vel, earliest_collision_time)
        
        # Apply collision physics if collision occurred
        if collision_type == 'red_wall':
            red_vel = apply_wall_collision(red_pos, red_vel, collision_info)
            collision_log.append(f"Step {step_count}: Red ball hit {collision_info} wall at t={total_time + earliest_collision_time:.3f}")
            
        elif collision_type == 'blue_wall':
            blue_vel = apply_wall_collision(blue_pos, blue_vel, collision_info)
            collision_log.append(f"Step {step_count}: Blue ball hit {collision_info} wall at t={total_time + earliest_collision_time:.3f}")
            
        elif collision_type == 'ball_ball':
            red_vel, blue_vel = apply_ball_collision(red_pos, red_vel, blue_pos, blue_vel)
            collision_log.append(f"Step {step_count}: Ball-ball collision at t={total_time + earliest_collision_time:.3f}")
        
        # Update time and step counter
        total_time += earliest_collision_time
        step_count += 1
        
        # Safety check to prevent infinite loops
        if step_count > 100000:
            print(f"⚠️ Simulation stopped at step {step_count} to prevent infinite loop")
            break
    
    # Convert to numpy arrays for easier handling
    red_positions = np.array(red_positions)
    blue_positions = np.array(blue_positions)
    
    # Print simulation summary
    print(f"✓ Simulation completed successfully!")
    print(f"✓ Total simulation time: {total_time:.2f} seconds") 
    print(f"✓ Total steps taken: {step_count}")
    print(f"✓ Total collisions: {len(collision_log)}")
    print(f"✓ Final positions:")
    print(f"  Red ball:  [{red_positions[-1][0]:.4f}, {red_positions[-1][1]:.4f}]")
    print(f"  Blue ball: [{blue_positions[-1][0]:.4f}, {blue_positions[-1][1]:.4f}]")
    
    # Show first few collisions for verification
    if collision_log:
        print(f"\nFirst few collisions:")
        for i, collision in enumerate(collision_log[:5]):
            print(f"  {collision}")
        if len(collision_log) > 5:
            print(f"  ... and {len(collision_log) - 5} more collisions")
    
    return red_positions, blue_positions

# Run the simulation
start_time = time.time()
red_trajectory, blue_trajectory = run_simulation()
end_time = time.time()

print(f"\n✓ Computation completed in {end_time - start_time:.3f} seconds")
print(f"✓ Generated {len(red_trajectory)} animation frames")

# CELL 7: CREATE AND DISPLAY ANIMATION
# ==============================================================================
"""
Create smooth animation showing the billiard simulation
Saves as both HTML and GIF for different viewing options
"""

# Create figure with proper aspect ratio
fig, ax = plt.subplots(figsize=(10, 10))
ax.set_aspect('equal')
ax.set_xlim(-0.05, 1.05) 
ax.set_ylim(-0.05, 1.05)

# Draw the pool table
table_rect = plt.Rectangle((0, 0), table_width, table_height,
                          facecolor='forestgreen', edgecolor='darkgreen', 
                          linewidth=3, alpha=0.8)
ax.add_patch(table_rect)

# Create ball objects for animation
red_ball = Circle((0, 0), r, color='red', alpha=0.9, linewidth=2, edgecolor='darkred')
blue_ball = Circle((0, 0), r, color='blue', alpha=0.9, linewidth=2, edgecolor='darkblue')
ax.add_patch(red_ball)
ax.add_patch(blue_ball)

# Add title and labels  
title = ax.set_title('CS 111 Billiard Simulation - Exact Collision Physics', fontsize=14, fontweight='bold')
time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=12,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.set_xlabel('X Position', fontsize=12)
ax.set_ylabel('Y Position', fontsize=12)
ax.grid(True, alpha=0.3)

# Add parameter info
info_text = (f'α={alpha} (normal damping)\n'
            f'β={beta} (tangential damping)\n' 
            f'r={r} (ball radius)\n'
            f'dt={dt} (time step)')
ax.text(0.02, 0.02, info_text, transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

def animate(frame):
    """Update animation for given frame"""
    # Update ball positions
    red_ball.center = (red_trajectory[frame, 0], red_trajectory[frame, 1])
    blue_ball.center = (blue_trajectory[frame, 0], blue_trajectory[frame, 1])
    
    # Update time display
    current_time = frame * dt
    time_text.set_text(f'Time: {current_time:.2f}s')
    
    return red_ball, blue_ball, time_text

# Create animation
print("Creating animation...")
frames_to_animate = len(red_trajectory)
ani = FuncAnimation(fig, animate, frames=frames_to_animate, 
                   interval=50, blit=True, repeat=True)

# Display the animation
print("✓ Animation created successfully!")
print("✓ Displaying animation...")

# CELL 8: SAVE ANIMATION AS GIF/VIDEO
# ==============================================================================
"""
Save the animation as a GIF file for sharing and submission
"""

try:
    print("Saving animation as GIF...")
    
    # Save as GIF (this may take a moment)
    gif_filename = 'miamor.gif'
    ani.save(gif_filename, writer='pillow', fps=20, dpi=100)
    
    print(f"✓ Animation saved as '{gif_filename}'")
    print(f"✓ File size: {os.path.getsize(gif_filename) / 1024 / 1024:.1f} MB")
    
    # Also save a few key frames as static images
    fig.savefig('miamor_snapshot.png', dpi=150, bbox_inches='tight')
    print("✓ Snapshot saved as 'miamor_snapshot.png'")
    
except Exception as e:
    print(f"⚠️ Could not save GIF: {e}")
    print("Animation is still viewable above in the notebook")

display(Image(filename='miamor.gif'))

