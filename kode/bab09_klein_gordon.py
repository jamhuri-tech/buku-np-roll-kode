import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, y, dx, c, mu):
    """Klein-Gordon u_tt = c^2 u_xx - mu^2 u; y = [u, v]."""
    u, v = y.reshape(2, -1)
    return np.concatenate([v, c**2 * uxx(u, dx) - mu**2 * u])

def dispersi(k, dx, c, mu):
    """Dispersi diskret omega_h(k) dan kecepatan grup d omega_h / dk."""
    omega = np.sqrt(4 * c**2 / dx**2 * np.sin(k * dx / 2)**2 + mu**2)
    c_g = c**2 * np.sin(k * dx) / (dx * omega)
    return omega, c_g

def pusat(x, u, v, dx, c, mu):
    """Pusat massa kerapatan energi v^2 + c^2 u_x^2 + mu^2 u^2."""
    d = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
    rho = v**2 + c**2 * d**2 + mu**2 * u**2
    return np.sum(x * rho) / np.sum(rho)

# Grid periodik panjang; paket gelombang selebar w di x0 = 50
L, N, c, mu = 200.0, 2000, 1.0, 1.0
dx = L / N
x = np.arange(N) * dx
x0, w = 50.0, 8.0
opsi = dict(method="DOP853", rtol=1e-8, atol=1e-10)
t_eval = np.linspace(0, 80, 9)
print(" k0   omega_h  c_g kontinu  c_g diskret  c_g terukur")
terukur, profil = {}, {}
for k0 in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
    omega, c_g = dispersi(k0, dx, c, mu)
    a = np.exp(-(x - x0)**2 / (2 * w**2))
    da = -(x - x0) / w**2 * a
    u0 = a * np.cos(k0 * x)
    v0 = omega * a * np.sin(k0 * x) - c_g * da * np.cos(k0 * x)
    sol = solve_ivp(f, (0, 80), np.concatenate([u0, v0]),
                    args=(dx, c, mu), t_eval=t_eval, **opsi)
    u, v = sol.y.reshape(2, N, -1)
    xc = [pusat(x, u[:, i], v[:, i], dx, c, mu)
          for i in range(t_eval.size)]
    laju = np.polyfit(t_eval, xc, 1)[0]
    terukur[k0] = laju
    profil[k0] = u
    c_g0 = c**2 * k0 / np.hypot(c * k0, mu)
    print(f"{k0:4.2f}  {omega:7.4f}    {c_g0:.4f}       {c_g:.4f}"
          f"       {laju:.4f}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
k = np.linspace(0.01, np.pi / dx, 400)
c_g = dispersi(k, dx, c, mu)[1]
axs[0].plot(k, c**2 * k / np.hypot(c * k, mu), "k", lw=0.6,
            label="kontinu")
axs[0].plot(k, c_g, "C0", label="diskret")
axs[0].plot(list(terukur), list(terukur.values()), "o", color="C1",
            ms=2.5, label="terukur")
axs[0].set(xlabel="$k$", ylabel="kecepatan grup $c_g$",
           xlim=(0, np.pi / dx), ylim=(0, 1.05))
axs[0].legend(loc="lower right")
for i, gaya in ((0, "k"), (4, "C0"), (8, "C1")):
    axs[1].plot(x, profil[1.0][:, i], gaya, lw=0.5,
                label=f"$t={t_eval[i]:g}$")
axs[1].set(xlabel="$x$", ylabel="$u$", xlim=(20, 165),
           title="$k_0=1$")
axs[1].legend(loc="upper right", fontsize=6.5)
fig.savefig("../gambar/bab09_klein_gordon.pdf")
