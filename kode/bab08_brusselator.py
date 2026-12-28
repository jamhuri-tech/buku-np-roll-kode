import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp, cumulative_simpson
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, y, dx, a, b, Du, Dv):
    """Brusselator 1D periodik; y = [u_0..u_{N-1}, v_0..v_{N-1}]."""
    u, v = y.reshape(2, -1)
    r = u**2 * v
    du = Du * uxx(u, dx) + a - (b + 1) * u + r
    dv = Dv * uxx(v, dx) + b * u - r
    return np.concatenate([du, dv])

def laju(k, a, b, Du, Dv):
    """Nilai eigen terbesar linearisasi di (a, b/a) untuk mode e^{ikx}."""
    M = np.array([[b - 1 - Du * k**2, a**2],
                  [-b, -a**2 - Dv * k**2]])
    return np.linalg.eigvals(M).real.max()

# Grid periodik x_j = j dx, j = 0, ..., N-1
L, N = 64.0, 256
a, b, Du, Dv = 3.0, 4.5, 1.0, 10.0
dx = L / N
x = np.arange(N) * dx
b_turing = (1 + a * np.sqrt(Du / Dv))**2
print(f"ambang Turing b_c = {b_turing:.4f}, Hopf 1 + a^2 = {1 + a**2}")

# Mode tercepat dari hubungan dispersi (mode yang muat di domain)
n = np.arange(1, N // 2)
k = 2 * np.pi * n / L
sig = np.array([laju(kk, a, b, Du, Dv) for kk in k])
n_cepat = n[np.argmax(sig)]
print(f"mode tercepat n = {n_cepat}, panjang gelombang "
      f"{L / n_cepat:.3f}, laju {sig.max():.4f}")

rng = np.random.default_rng(1)
y0 = np.concatenate([a + 0.01 * rng.standard_normal(N),
                     np.full(N, b / a)])
blok = sparse.diags([1, 1, 1, 1, 1], [-N + 1, -1, 0, 1, N - 1],
                    shape=(N, N))
pola = sparse.bmat([[blok, sparse.identity(N)],
                    [sparse.identity(N), blok]])
t_g = np.linspace(0, 400, 1601)
sol = solve_ivp(f, (0, 400), y0, method="BDF", jac_sparsity=pola,
                t_eval=t_g, rtol=1e-8, atol=1e-10,
                args=(dx, a, b, Du, Dv))
u, v = sol.y.reshape(2, N, -1)
print(f"nfev {sol.nfev}, njev {sol.njev}")
for t in (10, 400):
    k_t = np.searchsorted(t_g, t)
    uh = np.abs(np.fft.rfft(u[:, k_t] - u[:, k_t].mean()))
    print(f"t = {t:3d}: mode dominan n = {np.argmax(uh)}, "
          f"maks |u - a| = {np.abs(u[:, k_t] - a).max():.4f}")

# Neraca: d<u + v>/dt = a - <u>, <.> = rata-rata di grid
rata = (u + v).mean(axis=0)
ruas = cumulative_simpson(a - u.mean(axis=0), x=t_g, initial=0)
selisih = np.abs(rata - rata[0] - ruas).max()
print(f"neraca rata-rata: maks selisih {selisih:.1e}")
print(f"<u> akhir = {u[:, -1].mean():.8f} (harus a = {a})")
print(f"maks |du/dt| akhir = "
      f"{np.abs(f(0, sol.y[:, -1], dx, a, b, Du, Dv)).max():.1e}")

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.4, 1])
ax1.plot(x, u[:, -1], label="$u$")
ax1.plot(x, v[:, -1], "--", label="$v$")
ax1.set(xlabel="$x$", xlim=(0, L), ylim=(0.8, 6), title="$t=400$")
ax1.legend(loc="upper center", ncol=2)
kh = np.linspace(0.01, 2.0, 400)
ax2.plot(kh, [laju(kk, a, b, Du, Dv) for kk in kh], "k", lw=0.8)
ax2.plot(k[:40], sig[:40], "o", ms=2.5)
ax2.axhline(0, color="gray", lw=0.5)
ax2.set(xlabel="$k$", ylabel="laju tumbuh $\\sigma(k)$", xlim=(0, 2),
        ylim=(-0.6, 0.5))
fig.savefig("../gambar/bab08_brusselator.pdf")
