import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# function that draws each frame of the animation
def animate(i):
    t = 0
    t_final = 2
    dt = 0.1
    x = 0.1
    y = 0.2
    u = 0.5
    v = 0.25
    while t < t_final:
        x = x + dt * u
        y = y + dt * v
        x_animation.append(x)
        y_animation.append(y)
        t += dt

    ax.clear()
    ax.set_aspect(1)
    circle = plt.Circle((x_animation[i], y_animation[i]), 0.05, color="red")
    ax.add_artist(circle)
    ax.set_facecolor("forestgreen")
    ax.set_xlim([0, 2])
    ax.set_ylim([0, 1])


# create empty lists for the x and y coordinates
x_animation = []
y_animation = []

# create the figure and axes objects
fig, ax = plt.subplots()

# run the animation
ani = FuncAnimation(fig, animate, frames=20, interval=100, repeat=False)

plt.show()
