import sys
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

L, N, D = 10.0, 200, 0.1
dx = L / N
x = np.arange(N) * dx
u0 = np.exp(-4 * (x - 3)**2) + 0.6 * np.exp(-(x - 7)**2)

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx, D):
    """Ruas kanan sistem PDB: du/dt = D u_xx."""
    return D * uxx(u, dx)

t_eval = np.linspace(0, 10, 101)
sol = solve_ivp(f, (0, 10), u0, method="BDF", t_eval=t_eval,
                args=(dx, D), rtol=1e-6, atol=1e-8)

fig, ax = plt.subplots()
garis, = ax.plot(x, sol.y[:, 0])
teks = ax.text(0.98, 0.9, "", transform=ax.transAxes, ha="right")
ax.set(xlabel="$x$", ylabel="$u(x,t)$", ylim=(0, 1.05))

def gambar(k, garis, teks, sol):
    """Perbarui kurva dan label waktu untuk bingkai ke-k."""
    garis.set_ydata(sol.y[:, k])
    teks.set_text(f"$t = {sol.t[k]:.1f}$")
    return garis, teks

ani = FuncAnimation(fig, gambar, frames=len(sol.t), interval=50,
                    fargs=(garis, teks, sol), blit=True)
print("jumlah bingkai:", len(sol.t))
if "--simpan" in sys.argv:
    ani.save("panas.gif", writer="pillow", fps=20)
else:
    plt.show()
