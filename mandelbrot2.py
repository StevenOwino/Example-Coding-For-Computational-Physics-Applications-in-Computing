import numpy as np
from numba import njit
from numba import prange

@njit
def Mand(z0, max_steps):
    z = 0j
    for itr in range(max_steps):
        if abs(z) > 2:
            return itr
        z = z * z + z0
    return max_steps

@njit(parallel=True)
def Mandelbrot3(data, ext, max_steps):
    Nx, Ny = data.shape
    for i in prange(Nx):
        for j in range(Ny):
            x = ext[0] + (ext[1] - ext[0]) * i / (Nx - 1.)
            y = ext[2] + (ext[3] - ext[2]) * j / (Ny - 1.)
            data[i, j] = Mand(x + y * 1j, max_steps)

import matplotlib.pyplot as plt

Nxy = 1000
max_steps = 1000
initial_ext = np.array([-2.0, 1.0, -1.0, 1.0])

Mandelbrot3(np.zeros((10, 10)), initial_ext, 10)

data = np.zeros((Nxy, Nxy))
Mandelbrot3(data, initial_ext, max_steps)
fig, ax = plt.subplots(figsize=(10, 7))

im = ax.imshow(-np.log(data.T), extent=initial_ext, aspect='equal', origin='lower', cmap=plt.cm.coolwarm)
ax.set_xlabel(r'$\mathrm{Re}(z_0)$')
ax.set_ylabel(r'$\mathrm{Im}(z_0)$')
ax.set_title('Use the toolbar to pan or select a zoom region')
ax.set_autoscale_on(False)

last_ext = initial_ext.copy()

def update_after_navigation(event):
    if event.inaxes is not ax:
        return

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    new_ext = np.array([xmin, xmax, ymin, ymax])

    if np.allclose(new_ext, last_ext):
        return

    ax.set_title('Computing the selected region...')
    fig.canvas.draw_idle()

    Mandelbrot3(data, new_ext, max_steps)
    im.set_data(-np.log(data.T))
    im.set_extent(new_ext)
    last_ext[:] = new_ext

    ax.set_title('Use the toolbar to select another zoom region max_steps=' + str(max_steps))
    fig.canvas.draw_idle()

navigation_connection = fig.canvas.mpl_connect('button_release_event', update_after_navigation)

plt.show()