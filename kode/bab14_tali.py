import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, eigsh, splu
import matplotlib.pyplot as plt

def tali(u, dx, jenis):
    """a(u) = -u_xx dengan kondisi batas homogen (operator linear)."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    if jenis == "dirichlet":      # titik dalam x_1..x_{N-1}
        um[0] = 0.0
        up[-1] = 0.0
    elif jenis == "neumann":      # grid sel, cermin
        um[0] = u[0]
        up[-1] = u[-1]
    return -(up - 2 * u + um) / dx**2

def buat_operator(n, dx, jenis, hitung):
    """LinearOperator dari tali(); hitung[0] mencatat banyak matvec."""
    def matvec(v):
        hitung[0] += 1
        return tali(v, dx, jenis)
    return LinearOperator((n, n), dtype=float, matvec=matvec)

def matriks(n, dx, jenis):
    """Matriks sparse dari operator: terapkan tali() ke kolom I."""
    kolom = [tali(e, dx, jenis) for e in np.eye(n)]
    return sparse.csc_matrix(np.column_stack(kolom))

def balik(Am, sigma, hitung):
    """OPinv = (A - sigma I)^{-1} lewat faktorisasi LU sekali saja."""
    lu = splu((Am - sigma * sparse.eye(Am.shape[0])).tocsc())
    def matvec(b):
        hitung[0] += 1
        return lu.solve(b)
    return LinearOperator(Am.shape, dtype=float, matvec=matvec)

def balik_cg(A, hitung):
    """OPinv tanpa matriks (sigma = 0): setiap solve memakai cg."""
    def matvec(b):
        hitung[0] += 1
        return cg(A, b, rtol=1e-12, maxiter=10 * b.size)[0]
    return LinearOperator(A.shape, dtype=float, matvec=matvec)

def awal(n):
    """Vektor awal ARPACK yang tetap supaya hasil deterministik."""
    return np.random.default_rng(0).random(n)

def grid(N, L, jenis):
    """Titik yang disimpan dan sudut theta_m tiap mode (urut naik)."""
    dx = L / N
    if jenis == "dirichlet":
        x = np.arange(1, N) * dx
        m = np.arange(1, N)
        theta = m * np.pi * dx / L
    elif jenis == "neumann":
        x = (np.arange(N) + 0.5) * dx
        m = np.arange(N)
        theta = m * np.pi * dx / L
    else:
        x = np.arange(N) * dx
        m = (np.arange(N) + 1) // 2       # 0, 1, 1, 2, 2, ...
        theta = 2 * m * np.pi * dx / L
    return x, dx, theta

def mode(N, L, jenis, k, sigma=-1.0):
    """k nilai eigen terkecil dan fungsi eigen (shift-invert)."""
    x, dx, theta = grid(N, L, jenis)
    hit_a, hit_b = [0], [0]
    A = buat_operator(x.size, dx, jenis, hit_a)
    Op = balik(matriks(x.size, dx, jenis), sigma, hit_b)
    lam, V = eigsh(A, k=k, sigma=sigma, OPinv=Op, v0=awal(x.size))
    urut = np.argsort(lam)
    return x, lam[urut], V[:, urut] / np.sqrt(dx), hit_a[0], hit_b[0]

L, N, k = 1.0, 100, 6
print("jenis       lambda_1  lambda_2  lambda_3  |eigsh-diskret|"
      "  matvec  solve")
hasil = {}
for jenis in ("dirichlet", "neumann", "periodik"):
    x, lam, V, na, nb = mode(N, L, jenis, k)
    _, dx, theta = grid(N, L, jenis)
    diskret = 4 / dx**2 * np.sin(theta[:k] / 2)**2
    beda = np.abs(lam - diskret).max()
    a = np.abs(lam)               # buang tanda -0.0000 pada mode nol
    print(f"{jenis:10s}  {a[0]:8.4f}  {a[1]:8.4f}  {a[2]:8.4f}"
          f"     {beda:.1e}       {na:3d}    {nb:3d}")
    hasil[jenis] = (x, lam, V, theta[:k] / dx)

x, dx, theta = grid(N, L, "neumann")
try:
    balik(matriks(N, dx, "neumann"), 0.0, [0])
except RuntimeError as galat:
    print("neumann, sigma = 0:", galat)

print("\n   N   matvec SM   solve LU   solve cg   matvec cg"
      "   beda maks")
for N in (100, 400, 1600):
    x, dx, theta = grid(N, L, "dirichlet")
    hit, hit_cg = [0], [0]
    A = buat_operator(x.size, dx, "dirichlet", hit)
    lam_sm = eigsh(A, k=k, which="SM", v0=awal(x.size),
                   return_eigenvectors=False)
    n_sm, hit[0] = hit[0], 0
    _, lam_lu, _, _, n_lu = mode(N, L, "dirichlet", k, sigma=0.0)
    lam_cg = eigsh(A, k=k, sigma=0.0, OPinv=balik_cg(A, hit_cg),
                   v0=awal(x.size), return_eigenvectors=False)
    beda = max(np.abs(np.sort(lam_sm) - lam_lu).max(),
               np.abs(np.sort(lam_cg) - lam_lu).max())
    print(f"{N:5d}   {n_sm:9d}   {n_lu:8d}   {hit_cg[0]:8d}"
          f"   {hit[0]:9d}     {beda:.0e}")

hit = [0]
x, dx, theta = grid(100, L, "dirichlet")
A = buat_operator(x.size, dx, "dirichlet", hit)
lam = eigsh(A, k=k, sigma=0.0, v0=awal(x.size),
            return_eigenvectors=False)
print(f"N = 100, sigma = 0 tanpa OPinv: {hit[0]} matvec,"
      f" lambda_1 = {lam.min():.10f}")

print("\nDirichlet: galat relatif |lambda_m - (m pi)^2| / (m pi)^2")
print("    N      m = 1      m = 2      m = 5    orde m = 1  orde m = 5")
riwayat, lama = [], None
for N in (25, 50, 100, 200, 400):
    _, lam, _, _, _ = mode(N, L, "dirichlet", 5)
    kontinu = (np.arange(1, 6) * np.pi / L)**2
    e = np.abs(lam - kontinu) / kontinu
    orde = "" if lama is None else (f"   {np.log2(lama[0] / e[0]):8.2f}"
                                    f"    {np.log2(lama[4] / e[4]):8.2f}")
    print(f"  {N:3d}  {e[0]:.3e}  {e[1]:.3e}  {e[4]:.3e}{orde}")
    riwayat.append(e)
    lama = e
ramal = (np.pi / 25)**2 / 12
print(f"ramalan (m pi dx)^2 / 12 untuk m = 1, N = 25: {ramal:.3e}")

fig, (ax1, ax2) = plt.subplots(1, 2)
for jenis, gaya in (("dirichlet", "-"), ("neumann", "--")):
    x, lam, V, _ = hasil[jenis]
    for j, warna in zip(range(3), ("C0", "C1", "C2")):
        v = V[:, j] * np.sign(V[np.argmax(np.abs(V[:, j])), j])
        ax1.plot(x, v, gaya, color=warna)
ax1.set_xlabel("$x$")
ax1.set_ylabel(r"$\varphi_m(x)$")
Ns = np.array([25, 50, 100, 200, 400])
for j, m in ((0, 1), (1, 2), (4, 5)):
    ax2.loglog(Ns, [e[j] for e in riwayat], "o-", ms=3,
               label=f"$m={m}$")
ax2.loglog(Ns, (np.pi / Ns)**2 / 12, "k:", label=r"$(\pi/N)^2/12$")
ax2.set_xlabel("$N$")
ax2.set_ylabel("galat relatif $\\lambda_m$")
ax2.legend()
fig.savefig("../gambar/bab14_tali.pdf")
