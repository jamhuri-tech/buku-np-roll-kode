import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def div_flux(q, dx):
    """Beda flux (q_{j+1/2} - q_{j-1/2}) / dx; q[j] adalah q_{j+1/2}."""
    return (q - np.roll(q, 1)) / dx

def q(u):
    """Flux fisis Burgers q(u) = u^2 / 2."""
    return 0.5 * u**2

def lax_friedrichs(ul, ur):
    """Flux Lax--Friedrichs: alpha = max |u| di seluruh grid."""
    alpha = np.max(np.abs(ul))
    return 0.5 * (q(ul) + q(ur)) - 0.5 * alpha * (ur - ul)

def rusanov(ul, ur):
    """Flux Rusanov: alpha lokal di setiap sisi sel."""
    alpha = np.maximum(np.abs(ul), np.abs(ur))
    return 0.5 * (q(ul) + q(ur)) - 0.5 * alpha * (ur - ul)

def godunov(ul, ur):
    """Flux Godunov eksak untuk Burgers (q cembung, minimum di 0)."""
    return np.maximum(q(np.maximum(ul, 0)), q(np.minimum(ur, 0)))

def f(t, u, dx, fluks):
    """u_t = -(qh_{j+1/2} - qh_{j-1/2}) / dx, qh[j] dari u_j, u_{j+1}."""
    qh = fluks(u, np.roll(u, -1))
    return -div_flux(qh, dx)

def eksak(x, t, x1=1.0, x2=3.0):
    """Pulsa u = 1 di [x1, x2): rarefaction di kiri, kejut di kanan."""
    lebar = x2 - x1
    if t <= 2 * lebar:
        xs = x2 + t / 2                    # kecepatan RH (1 + 0) / 2
    else:
        xs = x1 + np.sqrt(2 * lebar * t)   # kejut menelan rarefaction
    return np.where((x >= x1) & (x < xs), np.minimum((x - x1) / t, 1),
                    0.0)

def posisi_kejut(x, u, aras):
    """Titik terkanan dengan u >= aras (interpolasi linear)."""
    j = np.nonzero(u >= aras)[0][-1]
    return x[j] + (u[j] - aras) / (u[j] - u[j + 1]) * (x[1] - x[0])

L = 10.0
skema = {"Lax-Friedrichs": lax_friedrichs, "Rusanov": rusanov,
         "Godunov": godunov}
opsi = dict(method="RK45", rtol=1e-6, atol=1e-9, t_eval=[2.0, 6.0])
print("galat L1 di t = 2 dan t = 6 (pulsa Burgers)")
print("  flux               N     L1(t=2)    L1(t=6)   dmassa    nfev")
simpan = {}
for nama, fluks in skema.items():
    for N in (100, 200, 400, 800):
        dx = L / N
        x = np.arange(N) * dx
        u0 = np.where((x >= 1) & (x < 3), 1.0, 0.0)
        sol = solve_ivp(f, (0, 6.0), u0, args=(dx, fluks), **opsi)
        e = [dx * np.abs(sol.y[:, k] - eksak(x, t)).sum()
             for k, t in enumerate(sol.t)]
        dm = dx * (sol.y[:, -1].sum() - u0.sum())
        print(f"  {nama:15s} {N:4d}   {e[0]:.3e}  {e[1]:.3e}  "
              f"{dm:8.1e}  {sol.nfev:5d}")
        simpan[nama, N] = (x, sol.y)

print("posisi kejut (aras setengah tinggi di depan kejut), N = 800")
x, y = simpan["Godunov", 800]
for k, t in enumerate((2.0, 6.0)):
    xs = 3 + t / 2 if t <= 4 else 1 + np.sqrt(4 * t)
    tinggi = min((xs - 1) / t, 1.0)        # nilai u tepat di kiri kejut
    xu = posisi_kejut(x, y[:, k], tinggi / 2)
    print(f"  t = {t:.0f}: terukur {xu:.4f}, Rankine-Hugoniot {xs:.4f}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
xe = np.linspace(0, L, 2001)
for k, t in enumerate((2.0, 6.0)):
    axs[0].plot(xe, eksak(xe, t), "k", lw=0.6)
    for i, nama in enumerate(skema):
        x, y = simpan[nama, 100]
        axs[0].plot(x, y[:, k], lw=0.8, color=f"C{i}",
                    label=nama if k == 0 else None)
axs[0].set(xlabel="$x$", ylabel="$u$", xlim=(0, 10), ylim=(-0.05, 1.3))
axs[0].legend(loc="upper right", handlelength=1.0)
Ns = [100, 200, 400, 800]
for i, nama in enumerate(skema):
    e = []
    for n in Ns:
        x, y = simpan[nama, n]
        e.append(L / n * np.abs(y[:, 0] - eksak(x, 2.0)).sum())
    axs[1].loglog(Ns, e, "o-", ms=2.5, lw=0.8, color=f"C{i}")
axs[1].loglog(Ns, 25 / np.array(Ns), "k--", lw=0.6,
              label="$O(\\Delta x)$")
axs[1].set(xlabel="$N$", ylabel="galat $L^1$ di $t=2$")
axs[1].set_xticks(Ns, [str(n) for n in Ns])
axs[1].minorticks_off()
axs[1].legend(loc="upper right")
fig.savefig("../gambar/bab11_flux.pdf")
