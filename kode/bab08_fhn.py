import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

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

def f(t, y, dx, D, a, eps, gam):
    """FitzHugh-Nagumo; y = [v_0..v_N, w_0..w_N], ujung terisolasi."""
    v, w = y.reshape(2, -1)
    vm = np.roll(v, 1)
    vp = np.roll(v, -1)
    vm[0] = v[1]                  # cermin titik: v_x(0) = 0
    vp[-1] = v[-2]                # cermin titik: v_x(L) = 0
    dv = D * (vp - 2 * v + vm) / dx**2 + v * (1 - v) * (v - a) - w
    dw = eps * (v - gam * w)
    return np.concatenate([dv, dw])

def depan(x, v, aras=0.5):
    """Posisi sisi depan pulsa: titik terkanan tempat v = aras."""
    j = np.nonzero(v >= aras)[0][-1]
    return x[j] + (v[j] - aras) / (v[j] - v[j + 1]) * (x[j + 1] - x[j])

# Grid titik x_0, ..., x_N; vektor keadaan y berukuran 2 (N + 1)
L, N, D = 200.0, 1000, 1.0
a, gam = 0.1, 1.0
dx = L / N
x = np.arange(N + 1) * dx
y0 = np.concatenate([np.where(x < 5, 1.0, 0.0), np.zeros(N + 1)])
pola = pola_roll((2, N + 1), [(1, 1), (-1, 1), (1, 0), (-1, 0)],
                 periodik=False)
print(f"ukuran sistem {y0.size}, nnz pola {pola.nnz}")
opsi = dict(method="BDF", jac_sparsity=pola, rtol=1e-6, atol=1e-9)

c0 = np.sqrt(D / 2) * (1 - 2 * a)
t_g = np.linspace(0, 200, 201)
print(f"laju muka Nagumo sqrt(D/2)(1 - 2a) = {c0:.4f}")
print("   eps    laju pulsa   (c0 - laju)/c0   puncak v   nfev  njev")
simpan = {}
for eps in (0.01, 0.005, 0.002, 0.001):
    sol = solve_ivp(f, (0, 200), y0, t_eval=t_g,
                    args=(dx, D, a, eps, gam), **opsi)
    v, w = sol.y.reshape(2, N + 1, -1)
    xd = np.array([depan(x, v[:, k]) for k in range(100, 201)])
    laju = np.polyfit(t_g[100:], xd, 1)[0]
    print(f"  {eps:5.3f}    {laju:.4f}         {(c0 - laju) / c0:.3f}"
          f"         {v[:, 150].max():.3f}  {sol.nfev:4d}  {sol.njev:4d}")
    simpan[eps] = (v, w)

v, w = simpan[0.01]
fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.2, 1])
cm = ax1.pcolormesh(x, t_g, v.T, cmap="magma", vmin=-0.3, vmax=1,
                    rasterized=True)
fig.colorbar(cm, ax=ax1, label="$v$")
ax1.set(xlabel="$x$", ylabel="$t$")
ax2.plot(x, v[:, 150], label="$v$ (potensial)")
ax2.plot(x, w[:, 150], "--", label="$w$ (pemulihan)")
ax2.set(xlabel="$x$", xlim=(0, 120), title="$t=150$")
ax2.legend(loc="upper left")
fig.savefig("../gambar/bab08_fhn.pdf")
