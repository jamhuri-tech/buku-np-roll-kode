import numpy as np
from scipy.integrate import solve_ivp

def q(u):
    """Flux fisis Burgers q(u) = u^2 / 2."""
    return 0.5 * u**2

def rusanov(ul, ur):
    """Flux Rusanov: alpha lokal di setiap sisi sel."""
    alpha = np.maximum(np.abs(ul), np.abs(ur))
    return 0.5 * (q(ul) + q(ur)) - 0.5 * alpha * (ur - ul)

def minmod(a, b):
    """Limiter minmod: kemiringan terkecil jika tandanya sama."""
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a),
                                                        np.abs(b))

def van_leer(a, b):
    """Limiter van Leer: rata-rata harmonik 2ab / (a + b) jika ab > 0."""
    ab = a * b
    return np.where(ab > 0, 2 * ab / np.where(ab > 0, a + b, 1.0), 0.0)

def muscl(u, limiter):
    """Nilai kiri dan kanan di x_{j+1/2} dari rekonstruksi linear."""
    s = limiter(u - np.roll(u, 1), np.roll(u, -1) - u)
    ul = u + 0.5 * s                  # dari sel j
    ur = np.roll(u - 0.5 * s, -1)     # dari sel j + 1
    return ul, ur

def div_flux(q, dx):
    """Beda flux (q_{j+1/2} - q_{j-1/2}) / dx; q[j] adalah q_{j+1/2}."""
    return (q - np.roll(q, 1)) / dx

def f(t, u, dx, limiter, fluks):
    """Hukum kekekalan konservatif: MUSCL + flux numerik."""
    if limiter is None:               # orde satu: ul = u_j, ur = u_{j+1}
        return -div_flux(fluks(u, np.roll(u, -1)), dx)
    return -div_flux(fluks(*muscl(u, limiter)), dx)

def koef_sisi(k, rerata):
    """k di sisi sel: (k_{j-1/2}, k_{j+1/2}); sisi luar = k sel."""
    kn = np.roll(k, -1)
    if rerata == "harmonik":
        kp = 2 * k * kn / (k + kn)
    else:
        kp = 0.5 * (k + kn)
    kp[-1] = k[-1]                # sisi x = L
    km = np.roll(kp, 1)
    km[0] = k[0]                  # sisi x = 0
    return km, kp

def eksak(x, t):
    """Burgers dari u0 = 1 + sin x sebelum pecah (t < 1): Newton."""
    z = x - t
    for _ in range(50):
        z -= (z + t * (1 + np.sin(z)) - x) / (1 + t * np.cos(z))
    return 1 + np.sin(z)

print("limiter     L1, N = 100   N = 200    orde   ubah massa")
for limiter in (None, minmod, van_leer):
    e = []
    for N in (100, 200):
        dx = 2 * np.pi / N
        x = np.arange(N) * dx
        sol = solve_ivp(f, (0, 0.5), 1 + np.sin(x), rtol=1e-7,
                        atol=1e-9, args=(dx, limiter, rusanov))
        u = sol.y[:, -1]
        e.append(dx * np.abs(u - eksak(x, 0.5)).sum())
    nama = limiter.__name__ if limiter else "tanpa"
    print(f"{nama:9s}   {e[0]:.2e}      {e[1]:.2e}"
          f"   {np.log2(e[0] / e[1]):.2f}"
          f"   {u.sum() * dx - 2 * np.pi:.0e}")

k = np.r_[np.ones(4), 0.125 * np.ones(6)]        # tembaga lalu baja
for rerata in ("harmonik", "aritmetik"):
    kp = koef_sisi(k, rerata)[1]
    r = 0.05 / k[0] + (0.1 / kp[:-1]).sum() + 0.05 / k[-1]
    print(f"flux tunak, rata-rata {rerata}: {1 / r:.5f}"
          f"   (eksak {1 / (0.4 / 1 + 0.6 / 0.125):.5f})")
