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
# %matplotlib inline
# for ipynb files remove above comment. this is a .py file so leave commented out
import cs111
np.set_printoptions(precision = 4)

# preferred imports
from matplotlib.patches import Circle
from IPython.display import HTML, display, Image
plt.rcParams['animation.embed_limit'] = 50


# Parameters:

# time step
dt = 0.02
# till t = 50
t_final = 50

  
# normal damping
alpha = 0.8
# tangential damping
beta = 0.98
# ball radius
r = 0.05

# Table dimensions
table_width = 1.0
table_height = 1.0

# Initial conditions:

red_ball_init_pos = np.array([0.75, 5 * r])
blue_ball_init_pos = np.array([0.25, 5.5 * r])
red_ball_init_vel = np.array([-.1, 0.5])
blue_ball_init_vel = np.array([0.11, 0.2])


print("""
Simulation parameters:
    Time step (dt): {dt}
    Simulation duration: {t_final} seconds
    Ball radius (r): {r}
    Normal damping factor (α): {alpha}
    Tangential damping factor (β): {beta}
    Table dimensions: {table_width} × {table_height}
Initial conditions:
    Red ball  - Position: {red_ball_init_pos}, Velocity: {red_ball_init_vel}
    Blue ball - Position: {blue_ball_init_pos}, Velocity: {blue_ball_init_vel} 
      """)


# Input ball pos vel dt
# Returns: (will_collide, wall_type, collision_time)
# wall_type: 'left', 'right', 'bottom', 'top', or None 
def will_hit_wall(pos, vel, dt):
    x, y = pos
    u, v = vel
    
    # predict position next step
    x_new = x + u * dt
    y_new = y + v * dt
    
    first_collision = dt
    side = None
    
    # check wall by wall

    # Left (x = r)
    # we can check if ball is moving towards walls direction and if next step actually crosses the wall
    # I had actually encountered a bug here where if I don't check direction first the the ball bounces several times
    # inside the wall, because it does not cover the same amount of distance back out as it did going in due to damping coefficient
    if u < 0 and x_new - r < 0:
        # time of collision is our distance from the wall divided by speed towards wall
        t_collision = (r - x) / (-u)
        # Now we assign a time value to the real collision if it happens within our dt step
        if 0 < t_collision < dt:
            first_collision = t_collision
            side = 'left'
    
    # Right (x = table_width - r)
    if u > 0 and x_new + r > table_width:
        t_collision = (table_width - r - x) / u
        if 0 < t_collision < dt:
            first_collision = t_collision
            side = 'right'
    
    # Bottom (y = r)
    if v < 0 and y_new - r < 0:
        t_collision = (r - y) / (-v)
        if 0 < t_collision < dt:
            first_collision = t_collision
            side = 'bottom'
    
    # Top (y = table_height - r)
    if v > 0 and y_new + r > table_height:
        t_collision = (table_height - r - y) / v
        if 0 < t_collision < dt:
            first_collision = t_collision
            side = 'top'
    
    if side is not None:
        return True, side, first_collision
    else:
        return False, None, dt
    
# Input: pos1, vel1, pos2, vel2, dt
# Returns: (will_collide, collision_time)
# dt_new = |√((x_r-x_b)² + (y_r-y_b)²) - 2r| / √((u_r-u_b)² + (v_r-v_b)²)
def will_balls_collide(pos1, vel1, pos2, vel2, dt):
    x1, y1 = pos1
    x2, y2 = pos2
    u1, v1 = vel1
    u2, v2 = vel2
    
    # Relative pos + vel
    dx = x1 - x2
    dy = y1 - y2
    du = u1 - u2
    dv = v1 - v2
    
    # distance
    current_distance = math.sqrt(dx*dx + dy*dy)
    
    # already colliding
    if current_distance <= 2*r:
        return True, 0.0
    
    # Relative speed
    relative_speed = math.sqrt(du*du + dv*dv)
    
    # not moving relative to each other
    if relative_speed == 0:
        return False, dt
    
    # Check if approaching
    # Dot product rel pos and vel
    approach_rate = (dx*du + dy*dv) / current_distance
    # moving apart or parallel
    if approach_rate >= 0:
        return False, dt
    
    # checking if approaching is important for the same reason as listed above for wall collisions
    # matter of fact, in one of my first attempts I forgot to check this and the balls got intertwined
    # this resulted in them spinning together like a double helix
    # and then eventually separating again when hitting the wall with force

    # dt_new = |√((x_r-x_b)² + (y_r-y_b)²) - 2r| / √((u_r-u_b)² + (v_r-v_b)²)
    num = current_distance - 2*r
    # denom = relative_speed
    
    collision_time = num / relative_speed
    
    # Check collision
    if 0 < collision_time <= dt:
        return True, collision_time
    else:
        return False, dt
    

# implement damping for elastic collision
# Input ball pos, vel, wall side
# Returns velocity after collision
def apply_wall_collision(pos, vel, wall_type):

    u, v = vel
    
    # Horizontal wall collision
    if wall_type == 'left' or wall_type == 'right':
        # Normal component
        u_new = -alpha * u
        # Tangential component
        v_new = beta * v
        
    # Vertical wall collision  
    elif wall_type == 'bottom' or wall_type == 'top':
        # Tangential component
        u_new = beta * u
        # Normal component
        v_new = -alpha * v
    
    return np.array([u_new, v_new])

# PURELY ELASTIC collision between two balls
# Input both balls pos, vel
# Returns both balls new velocities
# Swapped normal components, unchanged tangential components
def apply_ball_collision(pos1, vel1, pos2, vel2):
    # unit normal vector (2r)
    dx = pos2[0] - pos1[0] 
    dy = pos2[1] - pos1[1]
    distance = math.sqrt(dx*dx + dy*dy)
    n_x = dx / distance
    n_y = dy / distance
    
    # Tangential unit vector (perpendicular to normal)  
    t_x = -n_y
    t_y = n_x
    
    # Project velocities like in lecture diagram
    # Ball 1
    # v1 · n
    v1_normal = vel1[0] * n_x + vel1[1] * n_y
    # v1 · t
    v1_tangent = vel1[0] * t_x + vel1[1] * t_y
    
    # Ball 2
    # v2 · n
    v2_normal = vel2[0] * n_x + vel2[1] * n_y
    # v2 · t
    v2_tangent = vel2[0] * t_x + vel2[1] * t_y
    
    # ELASTIC COLLISION swap
    v1_normal_new = v2_normal
    v2_normal_new = v1_normal
    
    # Tangent unchanged
    v1_tangent_new = v1_tangent 
    v2_tangent_new = v2_tangent
    
    # Convert to x-y

    vel1_new = np.array([
        v1_normal_new * n_x + v1_tangent_new * t_x,
        v1_normal_new * n_y + v1_tangent_new * t_y
    ])
    
    vel2_new = np.array([
        v2_normal_new * n_x + v2_tangent_new * t_x, 
        v2_normal_new * n_y + v2_tangent_new * t_y
    ])
    
    return vel1_new, vel2_new

# One singular Euler step
# Input: pos, vel, dt
# Returns new pos
# dx/dt = v
# x_new = x_old + v * dt
def euler_step(pos, vel, dt):
    return pos + vel * dt


# Run complete billiard simulation with exact collision timing
def run_simulation():
    print("Starting simulation")

    # Storage for all positions (for animation)
    red_positions = []
    blue_positions = []

    # Initialize positions and velocities
    red_pos = red_ball_init_pos.copy()
    blue_pos = blue_ball_init_pos.copy() 
    red_vel = red_ball_init_vel.copy()
    blue_vel = blue_ball_init_vel.copy()

    # Simulation time tracking
    total_time = 0.0
    step_count = 0

    while total_time < t_final:
        # Store current
        red_positions.append(red_pos.copy())
        blue_positions.append(blue_pos.copy())
        
        # Determine time step to avoid our Constant Collision Detection problem
        current_dt = min(dt, t_final - total_time)
        
        # Check for collision
        earliest_collision_time = current_dt
        collision_type = None
        collision_info = None
        
        # red wall
        red_wall_collision, red_wall_type, red_wall_time = will_hit_wall(red_pos, red_vel, current_dt)

        if red_wall_collision and red_wall_time < earliest_collision_time:
            earliest_collision_time = red_wall_time
            collision_type = 'red_wall'
            collision_info = red_wall_type
        
        # blue wall  
        blue_wall_collision, blue_wall_type, blue_wall_time = will_hit_wall(blue_pos, blue_vel, current_dt)

        if blue_wall_collision and blue_wall_time < earliest_collision_time:
            earliest_collision_time = blue_wall_time
            collision_type = 'blue_wall'
            collision_info = blue_wall_type
            
        # ball-ball
        experienced_collision, ball_collision_time = will_balls_collide(red_pos, red_vel, blue_pos, blue_vel, current_dt)

        if experienced_collision and ball_collision_time < earliest_collision_time:
            earliest_collision_time = ball_collision_time  
            collision_type = 'ball_ball'
            collision_info = None
        
        # move to our dt
        red_pos = euler_step(red_pos, red_vel, earliest_collision_time)
        blue_pos = euler_step(blue_pos, blue_vel, earliest_collision_time)
        
        # Apply physics
        # here we apply velocities to the balls to be evaluated next step
        if collision_type == 'red_wall':
            red_vel = apply_wall_collision(red_pos, red_vel, collision_info)

        elif collision_type == 'blue_wall':
            blue_vel = apply_wall_collision(blue_pos, blue_vel, collision_info)
            
        elif collision_type == 'ball_ball':
            red_vel, blue_vel = apply_ball_collision(red_pos, red_vel, blue_pos, blue_vel)
        
        # Update counters
        total_time += earliest_collision_time
        step_count += 1
        
        # avoid runtime
        #if step_count > 100000:
        #    print(f"prevent infinite loop at {step_count} steps")
        #    break

    # convert to numpy arrays to handle
    red_positions = np.array(red_positions)
    blue_positions = np.array(blue_positions)

    # summary
    print("""
    total t = {total_time:.2f} seconds
    total steps = {step_count}
    Final positions:
        Red ball:  [{red_positions[-1][0]:.4f}, {red_positions[-1][1]:.4f}]
        Blue ball: [{blue_positions[-1][0]:.4f}, {blue_positions[-1][1]:.4f}]
        """)
    
    return red_positions, blue_positions

# Run sim
start_time = time.time()
red_trajectory, blue_trajectory = run_simulation()
end_time = time.time()

print(f"{end_time - start_time:.2f} elapsed seconds.")


# Create animation using Circle patches for smoothness
# after we used plots to maintain performance

# Set up figure and axis
fig, ax = plt.subplots(figsize=(10, 10))
ax.set_aspect('equal')
ax.set_xlim(-0.05, 1.05) 
ax.set_ylim(-0.05, 1.05)

# draw pool table
table_rect = plt.Rectangle((0, 0), table_width, table_height,
                          facecolor='forestgreen', edgecolor='darkgreen', 
                          linewidth=3, alpha=0.8)
ax.add_patch(table_rect)

# ... ball objects
red_ball = Circle((0, 0), r, color='red', alpha=0.9, linewidth=2, edgecolor='darkred')
blue_ball = Circle((0, 0), r, color='blue', alpha=0.9, linewidth=2, edgecolor='darkblue')
ax.add_patch(red_ball)
ax.add_patch(blue_ball)

# Add blank title now and update it in animate
title = ax.set_title('', fontsize=14, fontweight='bold')


ax.set_xlabel('X Position', fontsize=12)
ax.set_ylabel('Y Position', fontsize=12)
ax.grid(True, alpha=0.3)


# frame by frame updates
def animate(frame):
    # Update ball positions
    red_ball.center = (red_trajectory[frame, 0], red_trajectory[frame, 1])
    blue_ball.center = (blue_trajectory[frame, 0], blue_trajectory[frame, 1])
    
    # Update time display
    current_time = frame * dt
    title.set_text(f'Frame: {frame}/{frames_to_animate-1}, Time: {current_time:.2f}s')
    
    return red_ball, blue_ball, title

# create animation
frames_to_animate = len(red_trajectory)
ani = FuncAnimation(fig, animate, frames=frames_to_animate, 
                   interval=20, blit=True, repeat=True)

# Display as GIF
try:
    gif_filename = "m0iamor_bil_sim.gif"
    ani.save(gif_filename, writer='pillow', fps=20, dpi=100)
    print(f"File size: {os.path.getsize(gif_filename) / 1024 / 1024:.1f} MB")

except Exception as e:
    print(f"Could not save GIF: {e}")

display(Image(filename='miamor.gif'))