import time
import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Schnakenberg pada 0 <= x, y < 1, periodik:
#   u_t = eps lap u + a - u + u^2 v,   v_t = d eps lap v + b - u^2 v
a, b, d, eps = 0.1, 0.9, 10.0, 1e-3
us, vs = a + b, b / (a + b)**2           # keadaan seimbang homogen

def buat_grid(n):
    """Grid periodik n x n: x_i = i h, y_k = k h, h = 1/n."""
    h = 1.0 / n
    x = np.arange(n) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    return X, Y, h

def lap2(u, dx, dy):
    """Laplacian 5 titik 2D periodik."""
    return ((np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0))
            / dx**2
            + (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1))
            / dy**2)

def f(t, y, shape, h, a, b, d, eps):
    """Ruas kanan; y = [u.ravel(), v.ravel()]."""
    u, v = y.reshape((2,) + shape)
    r = u**2 * v
    fu = eps * lap2(u, h, h) + a - u + r
    fv = d * eps * lap2(v, h, h) + b - r
    return np.concatenate([fu.ravel(), fv.ravel()])

def matriks_geser(kol):
    """Matriks sparse G: (G @ v)[r] = v[kol.flat[r]]; kol < 0 -> 0."""
    k = np.ravel(kol)
    r = np.arange(k.size)
    sah = k >= 0
    return sparse.csr_matrix((np.ones(sah.sum()), (r[sah], k[sah])),
                             shape=(k.size, k.size))

def pola_roll(shape, geseran, periodik=True):
    """jac_sparsity dari daftar geseran (s, axis) np.roll di dalam f."""
    idx = np.arange(np.prod(shape)).reshape(shape)
    J = sparse.identity(idx.size, format="csr")
    for s, axis in geseran:
        kol = np.roll(idx, s, axis=axis)
        if not periodik:
            asal = np.indices(shape)[axis] - s
            kol[(asal < 0) | (asal >= shape[axis])] = -1
        J = J + matriks_geser(kol)
    J.data[:] = 1.0
    return J

def jac(t, y, shape, h, a, b, d, eps):
    """Jacobian analitik: Laplacian dari matriks geser + diagonal."""
    idx = np.arange(np.prod(shape)).reshape(shape)
    G = sum(matriks_geser(np.roll(idx, s, axis=ax))
            for s, ax in [(1, 0), (-1, 0), (1, 1), (-1, 1)])
    Lh = (G - 4 * sparse.identity(idx.size)) / h**2
    u, v = y.reshape((2,) + shape)
    uv, uu = (u * v).ravel(), (u * u).ravel()
    return sparse.bmat(
        [[eps * Lh + sparse.diags(2 * uv - 1), sparse.diags(uu)],
         [sparse.diags(-2 * uv), d * eps * Lh - sparse.diags(uu)]],
        format="csc")

# Pola untuk vektor [u, v] berbentuk (2, n, n): geseran ruang pada
# sumbu 1 dan 2, ditambah (1, 0) yang menautkan u dan v di titik sama
def pola_turing(shape):
    """jac_sparsity sistem dua komponen pada grid shape."""
    return pola_roll((2,) + shape, [(1, 1), (-1, 1), (1, 2), (-1, 2),
                                    (1, 0)])

# 1) Verifikasi Jacobian analitik terhadap beda hingga (n = 6)
X, Y, h = buat_grid(6)
y = np.random.default_rng(3).uniform(0.5, 1.5, 2 * X.size)
arg = (X.shape, h, a, b, d, eps)
f0 = f(0, y, *arg)
Jfd = np.empty((y.size, y.size))
for j in range(y.size):
    w = y.copy()
    w[j] += 1e-7
    Jfd[:, j] = (f(0, w, *arg) - f0) / 1e-7
Ja = jac(0, y, *arg).toarray()
P = pola_turing(X.shape).toarray()
print(f"maks |J_analitik - J_beda_hingga| = {np.abs(Ja - Jfd).max():.1e}")
print("pola_turing mencakup Jacobian:",
      bool(np.all(P[np.abs(Jfd) > 1e-4] == 1)),
      f"(nnz pola {int(P.sum())}, nnz J {np.sum(np.abs(Jfd) > 1e-4)})")

# 2) Verifikasi laju tumbuh linear satu mode cos(2 pi m x)
def laju(k2, a, b, d, eps):
    """Nilai eigen terbesar linearisasi untuk bilangan gelombang^2 k2."""
    us, vs = a + b, b / (a + b)**2
    M = np.array([[2 * us * vs - 1 - eps * k2, us**2],
                  [-2 * us * vs, -us**2 - d * eps * k2]])
    return np.linalg.eigvals(M).real.max()

n, m, delta = 32, 3, 1e-4
X, Y, h = buat_grid(n)
y0 = np.concatenate([(us + delta * np.cos(2 * np.pi * m * X)).ravel(),
                     np.full(X.size, vs)])
arg = (X.shape, h, a, b, d, eps)
s = solve_ivp(f, (0, 60), y0, method="BDF", jac=jac,
              t_eval=np.linspace(0, 60, 61), rtol=1e-8, atol=1e-12,
              args=arg)
mode = np.cos(2 * np.pi * m * X).ravel()
amp = 2 * np.mean((s.y[:X.size] - us) * mode[:, None], axis=0)
sig = np.log(amp[60] / amp[30]) / 30
kh2 = 4 / h**2 * np.sin(np.pi * m * h)**2
print(f"laju tumbuh m={m}: terukur {sig:.6f}, "
      f"diskret {laju(kh2, a, b, d, eps):.6f}, kontinu "
      f"{laju((2 * np.pi * m)**2, a, b, d, eps):.6f}")

# 3) Empat cara pada n = 32 dari gangguan acak, 0 <= t <= 200
def kelas(r):
    """Rasio waktu sebagai kelas, supaya keluaran deterministik."""
    for batas, teks in [(1.5, "kurang dari 1.5"), (4, "1.5 sampai 4"),
                        (10, "4 sampai 10")]:
        if r < batas:
            return teks
    return "lebih dari 10"

def dengan_hitung(f, hitung):
    """Bungkus f supaya setiap panggilan menambah hitung[0]."""
    def g(t, y, *arg):
        hitung[0] += 1
        return f(t, y, *arg)
    return g

def awal_acak(X, rng, a, b):
    """Keseimbangan homogen ditambah gangguan acak 1% pada u."""
    us, vs = a + b, b / (a + b)**2
    u = us + 0.01 * rng.standard_normal(X.shape)
    return np.concatenate([u.ravel(), np.full(X.size, vs)])

X, Y, h = buat_grid(32)
y0 = awal_acak(X, np.random.default_rng(0), a, b)
arg = (X.shape, h, a, b, d, eps)
cara = {"RK45": dict(method="RK45"),
        "BDF padat": dict(method="BDF"),
        "BDF pola": dict(method="BDF", jac_sparsity=pola_turing(X.shape)),
        "BDF jac": dict(method="BDF", jac=jac)}
hasil, waktu = {}, {}
for nama, opsi in cara.items():
    hitung = [0]
    t0 = time.perf_counter()
    s = solve_ivp(dengan_hitung(f, hitung), (0, 200), y0, rtol=1e-6,
                  atol=1e-8, args=arg, **opsi)
    hasil[nama] = s, hitung[0]
    waktu[nama] = time.perf_counter() - t0
acuan = hasil["BDF jac"][0].y[:, -1]
print("cara       langkah   nfev  panggil  njev nlu   beda   waktu/pola")
for nama, (s, k) in hasil.items():
    print(f"{nama:9s}  {len(s.t) - 1:6d}  {s.nfev:5d}  {k:6d}  "
          f"{s.njev:3d} {s.nlu:3d}  "
          f"{np.abs(s.y[:, -1] - acuan).max():.0e}  "
          f"{kelas(waktu[nama] / waktu['BDF pola'])}")

# 4) Simulasi utama n = 64 dengan Jacobian analitik
X, Y, h = buat_grid(64)
arg = (X.shape, h, a, b, d, eps)
t_simpan = [0, 80, 120, 400]
sol = solve_ivp(f, (0, 400), awal_acak(X, np.random.default_rng(0), a, b),
                method="BDF", jac=jac, t_eval=t_simpan, rtol=1e-6,
                atol=1e-8, args=arg, dense_output=True)
print(f"n = 64: {2 * X.size} unknown, langkah {len(sol.sol.ts) - 1}, "
      f"nfev {sol.nfev}, njev {sol.njev}, nlu {sol.nlu}")
for k, t in enumerate(sol.t):
    u = sol.y[:X.size, k]
    print(f"t = {t:5.1f}: u in [{u.min():.4f}, {u.max():.4f}], "
          f"maks |du/dt| = {np.abs(f(t, sol.y[:, k], *arg)).max():.1e}")
lmaks = 8 * d * eps / h**2
print(f"lambda_maks difusi v = {lmaks:.0f}; RK45 perlu dt < "
      f"{3.307 / lmaks:.1e}")

# Gambar 1: pola u pada empat waktu
fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.5))
for k, ax in enumerate(axs):
    U = sol.y[:X.size, k].reshape(X.shape)
    pc = ax.pcolormesh(X[:, 0], Y[0], U.T, shading="auto",
                       rasterized=True, vmin=0.4, vmax=1.7)
    ax.set(aspect="equal", xticks=[0, 1], yticks=[0, 1],
           title=f"$t={sol.t[k]:g}$")
fig.colorbar(pc, ax=axs, label="$u$", shrink=0.8)
fig.savefig("../gambar/bab05_turing.pdf")

# Gambar 2: laju tumbuh linear dan ukuran langkah BDF
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.843, 2.1))
ts = np.linspace(0, 60, 61)
ax1.semilogy(ts, amp, "o", ms=2, label="terukur")
sig_h = laju(kh2, a, b, d, eps)
ax1.semilogy(ts, amp[30] * np.exp(sig_h * (ts - 30)), "k-", lw=0.7,
             label=r"$e^{\sigma_h t}$")
ax1.set(xlabel="$t$", ylabel="amplitudo mode $m=3$")
ax1.legend()
ax2.semilogy(sol.sol.ts[1:], np.diff(sol.sol.ts), label="BDF, $n=64$")
ax2.axhline(3.307 / lmaks, color="C1", ls="--",
            label="batas stabil RK45")
ax2.set(xlabel="$t$", ylabel=r"$\Delta t$")
ax2.legend()
fig.savefig("../gambar/bab05_langkah.pdf")
