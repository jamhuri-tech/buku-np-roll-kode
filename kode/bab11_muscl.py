import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def div_flux(q, dx):
    """Beda flux (q_{j+1/2} - q_{j-1/2}) / dx; q[j] adalah q_{j+1/2}."""
    return (q - np.roll(q, 1)) / dx

def q(u):
    """Flux fisis Burgers q(u) = u^2 / 2."""
    return 0.5 * u**2

def rusanov(ul, ur):
    """Flux Rusanov: alpha lokal di setiap sisi sel."""
    alpha = np.maximum(np.abs(ul), np.abs(ur))
    return 0.5 * (q(ul) + q(ur)) - 0.5 * alpha * (ur - ul)

def adveksi(ul, ur):
    """Flux upwind untuk q(u) = u (kecepatan 1 > 0)."""
    return ul

def tanpa_limiter(a, b):
    """Kemiringan sentral (a + b) / 2, tanpa pembatas."""
    return 0.5 * (a + b)

def minmod(a, b):
    """Limiter minmod: kemiringan terkecil jika tandanya sama."""
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a),
                                                        np.abs(b))

def van_leer(a, b):
    """Limiter van Leer: rata-rata harmonik 2ab / (a + b) jika ab > 0."""
    ab = a * b
    return np.where(ab > 0, 2 * ab / np.where(ab > 0, a + b, 1.0), 0.0)

def muscl(u, limiter):
    """Nilai kiri dan kanan di x_{j+1/2} dari rekonstruksi linier."""
    s = limiter(u - np.roll(u, 1), np.roll(u, -1) - u)
    ul = u + 0.5 * s                  # dari sel j
    ur = np.roll(u - 0.5 * s, -1)     # dari sel j + 1
    return ul, ur

def f(t, u, dx, limiter, fluks):
    """Hukum kekekalan konservatif: MUSCL + flux numerik."""
    if limiter is None:               # orde satu: ul = u_j, ur = u_{j+1}
        return -div_flux(fluks(u, np.roll(u, -1)), dx)
    return -div_flux(fluks(*muscl(u, limiter)), dx)

def eksak_pulsa(x, t):
    """Pulsa u = 1 di [1, 3): solusi untuk t <= 4."""
    return np.where((x >= 1) & (x < 3 + t / 2),
                    np.minimum((x - 1) / t, 1), 0.0)

def eksak_mulus(x, t):
    """u0 = sin x sebelum pecah (t < 1): Newton untuk z + t sin z = x."""
    z = x.copy()
    for _ in range(50):
        z -= (z + t * np.sin(z) - x) / (1 + t * np.cos(z))
    return np.sin(z)

L1, L2 = 2 * np.pi, 10.0
skema = {"orde satu": None, "tanpa limiter": tanpa_limiter,
         "minmod": minmod, "van Leer": van_leer}
opsi = dict(method="RK45", rtol=1e-7, atol=1e-10)
print("profil mulus u0 = sin x, t = 0.5: galat L1 dan orde")
print("  skema            N=100     N=200     N=400    orde")
for nama, lim in skema.items():
    e = []
    for N in (100, 200, 400):
        dx = L1 / N
        x = np.arange(N) * dx
        sol = solve_ivp(f, (0, 0.5), np.sin(x), args=(dx, lim, rusanov),
                        **opsi)
        e.append(dx * np.abs(sol.y[:, -1] - eksak_mulus(x, 0.5)).sum())
    print(f"  {nama:14s} " + " ".join(f"{v:.2e}" for v in e)
          + f"   {np.log2(e[1] / e[2]):.2f}")

print("pulsa Burgers, t = 2: galat L1, lebar kejut, nilai ekstrem")
print("  skema           N   L1       sel kejut  max u   min u    nfev")
simpan = {}
for nama, lim in skema.items():
    for N in (100, 400):
        dx = L2 / N
        x = np.arange(N) * dx
        u0 = np.where((x >= 1) & (x < 3), 1.0, 0.0)
        sol = solve_ivp(f, (0, 2.0), u0, args=(dx, lim, rusanov),
                        **opsi)
        u = sol.y[:, -1]
        e = dx * np.abs(u - eksak_pulsa(x, 2.0)).sum()
        sel = np.sum((x > 3.5) & (u > 0.05) & (u < 0.95))
        umin = np.round(u.min(), 3) + 0.0       # -0.000 -> 0.000
        print(f"  {nama:14s} {N:3d}  {e:.2e}   {sel:3d}      "
              f"{u.max():.3f}  {umin:6.3f}  {sol.nfev:5d}")
        simpan[nama, N] = (x, u)

print("adveksi u_t + u_x = 0, tangga, satu putaran (t = 10), N = 100")
print("  skema           L1       sel loncatan  max u   min u    nfev")
N = 100
dx = L2 / N
x = np.arange(N) * dx
u0 = np.where((x >= 3) & (x < 7), 1.0, 0.0)
adv = {}
for nama, lim in skema.items():
    sol = solve_ivp(f, (0, L2), u0, args=(dx, lim, adveksi), **opsi)
    u = sol.y[:, -1]
    sel = np.sum((u > 0.05) & (u < 0.95))
    print(f"  {nama:14s} {dx * np.abs(u - u0).sum():.2e}   {sel:3d}"
          f"         {u.max():.3f}  {u.min():6.3f}  {sol.nfev:5d}")
    adv[nama] = u

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
xe = np.linspace(0, L2, 4001)
axs[0].plot(xe, eksak_pulsa(xe, 2.0), "k", lw=0.6)
axs[1].plot(x, u0, "k", lw=0.6, drawstyle="steps-mid")
for i, nama in enumerate(skema):
    xp, u = simpan[nama, 100]
    axs[0].plot(xp, u, "o-", ms=1.6, lw=0.7, color=f"C{i}")
    axs[1].plot(x, adv[nama], "o-", ms=1.6, lw=0.7, color=f"C{i}",
                label=nama)
axs[0].set(xlabel="$x$", ylabel="$u$", xlim=(0.5, 5), ylim=(-0.2, 1.5))
axs[1].set(xlabel="$x$", xlim=(1.5, 8.5), ylim=(-0.2, 1.5))
axs[1].legend(loc="upper center", ncol=2, handlelength=1.0,
              columnspacing=0.8)
fig.savefig("../gambar/bab11_muscl.pdf")
