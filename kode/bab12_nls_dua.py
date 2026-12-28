import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx):
    """NLS i u_t + u_xx / 2 + |u|^2 u = 0, jadi u_t = i (...)."""
    return 1j * (0.5 * uxx(u, dx) + np.abs(u)**2 * u)

def invarian(u, dx):
    """Norma, momentum, dan Hamiltonian diskret."""
    d = (np.roll(u, -1) - u) / dx
    ux = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
    n = dx * np.sum(np.abs(u)**2)
    p = dx * np.sum(np.imag(np.conj(u) * ux))
    h = dx * np.sum(0.5 * np.abs(d)**2 - 0.5 * np.abs(u)**4)
    return np.array([n, p, h])

def soliton(x, t, eta, c, x0):
    """Soliton terang eta sech(eta (x - x0 - c t)) e^{i(...)}."""
    fase = c * x + 0.5 * (eta**2 - c**2) * t
    return eta / np.cosh(eta * (x - x0 - c * t)) * np.exp(1j * fase)

def puncak(x, w, dx, kiri):
    """Puncak parabola tiga titik dari |u| di x < 0 atau x > 0."""
    w = np.where((x < 0) == kiri, w, 0.0)
    j = np.argmax(w)
    a, b, c = w[j - 1], w[j], w[j + 1]
    return x[j] + 0.5 * dx * (a - c) / (a - 2 * b + c)

L, N, t_akhir = 12 * np.pi, 800, 16.0
dx = L / N
x = -L / 2 + np.arange(N) * dx
s1, s2 = (1.2, 1.0, -8.0), (0.8, -1.0, 8.0)     # (eta, c, x0)
dv, e1, e2 = s1[1] - s2[1], s1[0], s2[0]
rasio = (dv**2 + (e1 + e2)**2) / (dv**2 + (e1 - e2)**2)
print(f"geser teori: soliton 1 +{np.log(rasio) / e1:.4f}, "
      f"soliton 2 -{np.log(rasio) / e2:.4f}")
opsi = dict(method="DOP853", rtol=1e-10, atol=1e-12)
t_eval = np.linspace(0, t_akhir, 321)
u0 = soliton(x, 0, *s1) + soliton(x, 0, *s2)
sol = solve_ivp(f, (0, t_akhir), u0, args=(dx,), t_eval=t_eval, **opsi)
tunggal = [solve_ivp(f, (0, t_akhir), soliton(x, 0, *s), args=(dx,),
                     **opsi).y[:, -1] for s in (s1, s2)]
w = np.abs(sol.y[:, -1])
p1, p2 = puncak(x, w, dx, False), puncak(x, w, dx, True)
q1 = puncak(x, np.abs(tunggal[0]), dx, False)
q2 = puncak(x, np.abs(tunggal[1]), dx, True)
print(f"N = {N}, t = {t_akhir:g}: puncak 1 di {p1:.4f}, puncak 2 di "
      f"{p2:.4f}")
print(f"  geser terukur (thd soliton tunggal, grid sama): "
      f"+{p1 - q1:.4f}, {p2 - q2:.4f}")
print(f"  tinggi puncak: {w[x > 0].max():.4f}, {w[x < 0].max():.4f}"
      f" (awal {s1[0]}, {s2[0]})")
inv = np.array([invarian(u, dx) for u in sol.y.T])
print(f"  n, p, h awal  = {inv[0, 0]:.6f}, {inv[0, 1]:.6f}, "
      f"{inv[0, 2]:.6f}")
print(f"  n, p, h teori = {2 * (e1 + e2):.6f}, "
      f"{2 * (e1 * s1[1] + e2 * s2[1]):.6f}, "
      f"{e1 * s1[1]**2 - e1**3 / 3 + e2 * s2[1]**2 - e2**3 / 3:.6f}")
dn, dp, dh = np.ptp(inv, axis=0)
print(f"  perubahan maks: |dn| {dn:.1e}, |dp| {dp:.1e}, |dh| {dh:.1e}")
print(f"  p_h(16) - p_h(0) = {inv[-1, 1] - inv[0, 1]:.1e}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
axs[0].pcolormesh(x, t_eval, np.abs(sol.y.T)**2, shading="auto",
                  rasterized=True)
for eta, c, xa in (s1, s2):
    axs[0].plot(xa + c * t_eval, t_eval, "w:", lw=0.5)
axs[0].set(xlabel="$x$", ylabel="$t$", xlim=(-15, 15))
axs[1].plot(t_eval, inv[:, 0] - inv[0, 0], label="$n_h-n_h(0)$")
axs[1].plot(t_eval, inv[:, 1] - inv[0, 1], label="$p_h-p_h(0)$")
axs[1].plot(t_eval, inv[:, 2] - inv[0, 2], label="$h_h-h_h(0)$")
axs[1].set(xlabel="$t$", ylabel="perubahan")
axs[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
axs[1].legend(loc="upper left")
fig.savefig("../gambar/bab12_nls_dua.pdf")
