import numpy as np
import matplotlib.pyplot as plt

# Fixed parameter defining this Julia set
c = -0.8 + 0.156j

# Viewing window in the complex plane
width, height = 1000, 800
x_min, x_max = -1.8, 1.8
y_min, y_max = -1.44, 1.44

max_iter = 250
escape_radius = max(2.0, abs(c) + 1.0)

# Create a grid of complex starting points
x = np.linspace(x_min, x_max, width)
y = np.linspace(y_min, y_max, height)
X, Y = np.meshgrid(x, y)
Z = X + 1j * Y

# Store the iteration at which each point escapes
escape = np.full(Z.shape, max_iter, dtype=int)
active = np.ones(Z.shape, dtype=bool)

for n in range(max_iter):
    Z[active] = Z[active] * Z[active] + c
    escaped_now = active & (np.abs(Z) > escape_radius)
    escape[escaped_now] = n + 1
    active[escaped_now] = False

# Plot and save the escape-time image
plt.figure(figsize=(8, 6))
plt.imshow(
    escape,
    extent=[x_min, x_max, y_min, y_max],
    origin="lower",
    cmap="magma",
    interpolation="nearest"
)
plt.xlabel("Re(z)")
plt.ylabel("Im(z)")
plt.title(rf"Julia set for $c={c.real}{c.imag:+.3f}i$")
plt.colorbar(label="Escape iteration")
plt.tight_layout()
plt.savefig("julia_set.png", dpi=200)
plt.show()