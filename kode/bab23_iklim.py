import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def grid_bola(Nt, Np):
    """theta_j = (j + 1/2) pi / Nt (dari kutub utara), phi_k = k dp."""
    return (np.arange(Nt) + 0.5) * np.pi / Nt, \
        np.arange(Np) * 2 * np.pi / Np

def sin_sisi(Nt):
    """sin(theta) di Nt + 1 sisi sel; tepat nol di kedua kutub."""
    s = np.sin(np.arange(Nt + 1) * np.pi / Nt)
    s[0] = s[-1] = 0.0
    return s[:, None]

def lap_permukaan(u):
    """Laplacian permukaan bola satuan; dua sumbu terakhir u: th, ph."""
    Nt, Np = u.shape[-2:]
    dt, dp, s = np.pi / Nt, 2 * np.pi / Np, sin_sisi(Nt)
    um, up = np.roll(u, 1, axis=-2), np.roll(u, -1, axis=-2)
    sth = np.sin((np.arange(Nt) + 0.5) * dt)[:, None]
    d = (s[1:] * (up - u) - s[:-1] * (u - um)) / (sth * dt**2)
    return d + (np.roll(u, 1, axis=-1) - 2 * u
                + np.roll(u, -1, axis=-1)) / (sth * dp)**2

def sinar(th):
    """Sebaran sinar matahari rata-rata tahunan; rata-ratanya 1."""
    return 1 - 0.482 * (3 * np.cos(th)**2 - 1) / 2

def serapan(u, es):
    """Bagian sinar yang diserap: 0.7 tanpa es, 0.4 di atas es."""
    if not es:
        return 0.7 + 0 * u
    return 0.55 + 0.15 * np.tanh((u + 10) / 2)

def f(t, u, th, q, D, es):
    """u_t = D lap u + q s (serapan) - (a0 + b0 u), a0 = 210, b0 = 2."""
    d = lap_permukaan(u[:, None])[:, 0]
    return D * d + q * sinar(th) * serapan(u, es) - 210 - 2 * u

def tunak(u0, th, q, D, es, A):
    """Jalankan sampai t = 60 (120 kali waktu peluruhan 1 / b0)."""
    jac = lambda t, u, *arg: D * A - 2 * np.eye(u.size) + np.diag(
        q * sinar(th) * es * 0.075 / np.cosh((u + 10) / 2)**2)
    sol = solve_ivp(f, (0, 60), u0, method="BDF", jac=jac, rtol=1e-8,
                    atol=1e-8, t_eval=[60], args=(th, q, D, es))
    return sol.y[:, 0]

def rata(u, th):
    return np.sum(np.sin(th) * u) / np.sum(np.sin(th))

def tepi_es(u, th):
    """Lintang (derajat) tempat u = -10 di belahan utara."""
    n = th.size // 2
    if u[:n].min() > -10:
        return 90.0
    if u[:n].max() < -10:
        return 0.0
    return 90 - np.degrees(np.interp(-10, u[:n], th[:n]))

# 1) Tanpa es: solusi eksak u0 + u2 P_2(cos theta)
D, q0 = 0.5, 340.0
print("tanpa es: galat maksimum terhadap 14 + u2 P_2")
lama = None
for N in (18, 36, 72, 144):
    th = grid_bola(N, 1)[0]
    A = lap_permukaan(np.eye(N)[:, :, None])[:, :, 0].T
    u = tunak(0 * th, th, q0, D, False, A)
    u2 = -0.482 * 0.7 * q0 / (2 + 6 * D)
    e = np.abs(u - 14 - u2 * (3 * np.cos(th)**2 - 1) / 2).max()
    orde = f"{np.log2(lama / e):.2f}" if lama else "  - "
    lama = e
    print(f"{N:4d}   {e:.2e}   {orde}")

# 2) Dengan es: turunkan lalu naikkan kekuatan matahari
N = 180
th = grid_bola(N, 1)[0]
A = lap_permukaan(np.eye(N)[:, :, None])[:, :, 0].T
turun = np.arange(1.04, 0.899, -0.005)
naik = np.arange(0.90, 1.4001, 0.01)
u, hasil, profil = 14 + 0 * th, {}, {}
for nama, daftar in (("turun", turun), ("naik", naik)):
    data = []
    for g in daftar:
        u = tunak(u, th, g * q0, D, True, A)
        data.append((g, rata(u, th), tepi_es(u, th)))
        if abs(g - 1) < 1e-9:
            profil[nama] = u
    hasil[nama] = np.array(data)
print("q / q0    turun: suhu, tepi es      naik: suhu, tepi es")
for g in (1.04, 1.0, 0.98, 0.96, 0.95, 0.94, 0.92, 0.9):
    a = hasil["turun"][np.argmin(abs(hasil["turun"][:, 0] - g))]
    b = hasil["naik"][np.argmin(abs(hasil["naik"][:, 0] - g))]
    print(f" {g:.2f}       {a[1]:7.2f}   {a[2]:5.1f}          "
          f"{b[1]:7.2f}   {b[2]:5.1f}")
for nama, d in hasil.items():
    k = np.argmax(np.abs(np.diff(d[:, 1])))
    print(f"loncatan saat {nama}: q / q0 dari {d[k, 0]:.3f} ke "
          f"{d[k + 1, 0]:.3f}, suhu {d[k, 1]:.1f} ke {d[k + 1, 1]:.1f}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.1))
lin = 90 - np.degrees(th)
axs[0].plot(lin, profil["turun"], "C0", label="dari keadaan hangat")
axs[0].plot(lin, profil["naik"], "C3", label="dari bola salju")
axs[0].axhline(-10, color="0.6", lw=0.6, ls="--")
axs[0].set(xlabel="lintang", ylabel="suhu", xticks=[-90, -45, 0, 45, 90],
           ylim=(-60, 70))
axs[0].legend(loc="upper left")
for (nama, d), w in zip(hasil.items(), ("C0", "C3")):
    axs[1].plot(d[:, 0], d[:, 1], ".-", ms=2.5, lw=0.7, color=w,
                label=f"$q$ {nama}")
axs[1].axvline(1, color="0.6", lw=0.6, ls="--")
axs[1].set(xlabel="$q/q_0$", ylabel="suhu rata-rata")
axs[1].legend(loc="lower right")
fig.savefig("../gambar/bab23_iklim.pdf")
