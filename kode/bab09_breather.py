import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f(t, y, dx):
    """sine-Gordon u_tt = u_xx - sin u, ujung terisolasi; y = [u, v]."""
    u, v = y.reshape(2, -1)
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[1]                  # cermin, u_x(0) = 0
    up[-1] = u[-2]                # cermin, u_x(L) = 0
    return np.concatenate([v, (up - 2 * u + um) / dx**2 - np.sin(u)])

def energi(u, v, dx):
    """e_h = sum w (v^2 / 2 + 1 - cos u) + sum (u_{j+1} - u_j)^2 / 2dx."""
    w = np.full(u.size, dx)
    w[[0, -1]] = dx / 2           # bobot trapesium (grid titik)
    return np.sum(w * (v**2 / 2 + 1 - np.cos(u))) \
        + np.sum(np.diff(u)**2) / (2 * dx)

def breather(x, t, omega, x0):
    """u = 4 arctan(q sin(omega t) / cosh(p (x - x0))), q = p / omega."""
    p = np.sqrt(1 - omega**2)
    q = p / omega
    s = q * np.sin(omega * t) / np.cosh(p * (x - x0))
    return 4 * np.arctan(s)

L, x0, t_akhir = 60.0, 30.0, 50.0
opsi = dict(method="DOP853", rtol=1e-10, atol=1e-12)
print("omega  periode  galat N=600  galat N=1200  orde     e_h    16 p")
for omega in (0.2, 0.5, 0.9):
    galat = []
    for N in (600, 1200):
        dx = L / N
        x = np.arange(N + 1) * dx
        p = np.sqrt(1 - omega**2)
        v0 = 4 * p / np.cosh(p * (x - x0))     # u_t pada t = 0
        y0 = np.concatenate([np.zeros(N + 1), v0])
        sol = solve_ivp(f, (0, t_akhir), y0, args=(dx,), **opsi)
        u = sol.y[:N + 1, -1]
        galat.append(np.abs(u - breather(x, t_akhir, omega, x0)).max())
    e0 = energi(y0[:N + 1], y0[N + 1:], dx)
    orde = np.log2(galat[0] / galat[1])
    print(f" {omega:3.1f}   {2 * np.pi / omega:6.2f}    {galat[0]:.2e}"
          f"     {galat[1]:.2e}   {orde:4.2f}  {e0:.4f}  {16 * p:.4f}")

# Gambar: breather omega = 0.5, ruang-waktu dan u(x0, t)
omega, N = 0.5, 1200
dx = L / N
x = np.arange(N + 1) * dx
p = np.sqrt(1 - omega**2)
y0 = np.concatenate([np.zeros(N + 1), 4 * p / np.cosh(p * (x - x0))])
t_eval = np.linspace(0, t_akhir, 501)
sol = solve_ivp(f, (0, t_akhir), y0, args=(dx,), t_eval=t_eval, **opsi)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
gbr = axs[0].pcolormesh(x, t_eval, sol.y[:N + 1].T, shading="auto",
                        cmap="RdBu_r", rasterized=True)
fig.colorbar(gbr, ax=axs[0], label="$u$")
axs[0].set(xlabel="$x$", ylabel="$t$", xlim=(15, 45))
axs[1].plot(t_eval, sol.y[N // 2], "C0", label="numerik")
axs[1].plot(t_eval[::8], breather(x0, t_eval[::8], omega, x0), "k.",
            ms=2, label="eksak")
axs[1].set(xlabel="$t$", ylabel="$u(x_0, t)$", ylim=(-6, 5))
axs[1].legend(loc="lower center", ncol=2)
fig.savefig("../gambar/bab09_breather.pdf")
