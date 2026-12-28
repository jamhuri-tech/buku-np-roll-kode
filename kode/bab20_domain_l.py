import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, spsolve
import matplotlib.pyplot as plt

def tetangga(w):
    """[kiri, kanan, bawah, atas] dengan np.roll."""
    return [np.roll(w, s, axis=a) for a in (0, 1) for s in (1, -1)]

def matriks_mask(m):
    """Matriks tetangga antar-titik aktif dan nomor titik aktif."""
    n = np.count_nonzero(m)
    nomor = np.full(m.shape, -1)
    nomor[m] = np.arange(n)
    T = sparse.csr_matrix((n, n))
    for t in tetangga(nomor):
        ok = m & (t >= 0)
        T = T + sparse.csr_matrix((np.ones(np.count_nonzero(ok)),
                                   (nomor[ok], t[ok])), shape=(n, n))
    return T, nomor

def sistem_mask(m, g, h):
    """A dan b dari -lap u = 0 di m dengan data g di luar mask."""
    T, nomor = matriks_mask(m)
    A = (4 * sparse.identity(T.shape[0]) - T) / h**2
    b = sum(tetangga(np.where(m, 0.0, g)))[m] / h**2
    return A.tocsc(), b

def domain_l(N):
    """[-1, 1]^2 tanpa kuadran x > 0, y < 0; h = 1/N."""
    i, k = np.indices((2 * N + 1, 2 * N + 1)) - N
    m = (abs(i) < N) & (abs(k) < N) & ~((i >= 0) & (k <= 0))
    return i / N, k / N, m

def singular(X, Y):
    """r^(2/3) sin(2 theta/3), nol di kedua sisi sudut masuk."""
    th = np.arctan2(Y, X) % (2 * np.pi)
    return np.hypot(X, Y)**(2 / 3) * np.sin(2 * th / 3)

def orde(e):
    """Orde dari galat pada N yang digandakan."""
    return ["  - "] + [f"{v:.2f}" for v in np.log2(e[:-1] / e[1:])]

Ns = (8, 16, 32, 64, 128)
galat, lam, debit = [], [], []
for N in Ns:
    X, Y, m = domain_l(N)
    ue = singular(X, Y)
    A, b = sistem_mask(m, ue, 1 / N)
    e = np.abs(spsolve(A, b) - ue[m])
    galat.append([e.max(), e[np.hypot(X, Y)[m] > 0.5].max()])
    v0 = np.ones(A.shape[0])
    lam.append(np.sort(eigsh(A, 3, sigma=0, v0=v0)[0]))
    debit.append(spsolve(A, v0).sum() / N**2)
galat, lam, debit = np.array(galat), np.array(lam), np.array(debit)
print("Laplace, u = r^(2/3) sin(2 theta / 3)")
print("   N   galat maks  orde   galat r > 1/2  orde")
for N, e, a, b in zip(Ns, galat, orde(galat[:, 0]), orde(galat[:, 1])):
    print(f"{N:4d}   {e[0]:.2e}    {a}   {e[1]:.2e}       {b}")

acuan = np.array([9.6397238440219, 2 * np.pi**2])
beda = np.abs(lam[:, [0, 2]] - acuan)
print("nilai eigen selaput L")
print("   N   lambda_1   galat     orde   lambda_3   galat     orde")
for N, l, e, a, b in zip(Ns, lam, beda, orde(beda[:, 0]),
                         orde(beda[:, 1])):
    print(f"{N:4d}   {l[0]:.6f}   {e[0]:.2e}  {a}   {l[2]:.6f}"
          f"  {e[1]:.2e}  {b}")
p = 2**(4 / 3)
ek = (p * lam[1:, 0] - lam[:-1, 0]) / (p - 1)
print("ekstrapolasi lambda_1:", " ".join(f"{v:.5f}" for v in ek))
print("  acuan 9.63972")
rasio = (debit[1:-1] - debit[:-2]) / (debit[2:] - debit[1:-1])
print("-lap u = 1, integral u:", " ".join(f"{v:.6f}" for v in debit))
print("  orde dari tiga grid:",
      " ".join(f"{v:.2f}" for v in np.log2(rasio)))

N = 64
X, Y, m = domain_l(N)
A, b = sistem_mask(m, 0 * X, 1 / N)
nilai, vek = eigsh(A, 3, sigma=0, v0=np.ones(A.shape[0]))
A2, b2 = sistem_mask(m, singular(X, Y), 1 / N)
e = np.full(m.shape, np.nan)
e[m] = np.log10(np.abs(spsolve(A2, b2) - singular(X, Y)[m]) + 1e-16)
fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.95), sharey=True)
pc = axs[0].pcolormesh(X, Y, e, vmin=-5, vmax=-2, cmap="viridis",
                       shading="nearest", rasterized=True)
axs[0].set_title(r"$\log_{10}|\mathrm{galat}|$")
fig.colorbar(pc, ax=axs[0], location="bottom", ticks=[-5, -2])
for j, ax in enumerate(axs[1:]):
    w = np.full(m.shape, np.nan)
    w[m] = vek[:, j] / np.abs(vek[:, j]).max()
    if np.nansum(w * (X < 0) * (Y > 0)) < 0:
        w = -w
    pc = ax.pcolormesh(X, Y, w, vmin=-1, vmax=1, cmap="RdBu_r",
                       shading="nearest", rasterized=True)
    ax.contour(X, Y, np.where(m, w, 0), colors="k", linewidths=0.3,
               levels=[-0.6, -0.3, 0.3, 0.6])
    ax.set_title(rf"$\lambda_{j + 1}={nilai[j]:.2f}$")
    fig.colorbar(pc, ax=ax, location="bottom", ticks=[-1, 0, 1])
for ax in axs:
    ax.set(aspect="equal", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
fig.savefig("../gambar/bab20_domain_l.pdf")
