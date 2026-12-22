import numpy as np
import matplotlib.pyplot as plt

width, height = 1000, 800
max_iter = 200

# Region of the complex plane to display
x = np.linspace(-2.2, 0.8, width)
y = np.linspace(-1.2, 1.2, height)
C = x[None, :] + 1j * y[:, None]

Z = np.zeros_like(C)
counts = np.zeros(C.shape, dtype=int)
active = np.ones(C.shape, dtype=bool)

for n in range(max_iter):
    Z[active] = Z[active] ** 2 + C[active]
    escaped = active & (np.abs(Z) > 2)
    counts[escaped] = n + 1
    active[escaped] = False

# Points that did not escape within max_iter are in the set for this
# finite-iteration visualization.
counts[active] = max_iter

plt.figure(figsize=(8, 6))
plt.imshow(
    counts,
    extent=[x.min(), x.max(), y.min(), y.max()],
    origin="lower",
    cmap="magma",
    interpolation="nearest",
    aspect="equal",
)
plt.xlabel(r"$\Re(c)$")
plt.ylabel(r"$\Im(c)$")
plt.title(f"Mandelbrot set: escape iteration (maximum {max_iter})")
plt.colorbar(label="Iteration count")
plt.tight_layout()
''''plt.savefig("mandelbrot.png", dpi=200)''''
