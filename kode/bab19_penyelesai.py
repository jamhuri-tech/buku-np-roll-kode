import numpy as np
from scipy.fft import dstn, idstn
from scipy.sparse.linalg import LinearOperator, cg
import matplotlib.pyplot as plt

def geser_2d(u, s, axis, sisi, xs, ys, h):
    """np.roll(u, s, axis), lalu koreksi tepi yang datang dari batas.

    sisi: ("P", None) periodik; ("D", g) nilai u; ("N", p) turunan
    arah +x atau +y; ("R", (beta, u_inf)) dengan -u_n = beta (u -
    u_inf). g dan p: bilangan atau fungsi g(x, y). xs, ys: koordinat
    entri u. s = 1 tetangga minus (kiri, bawah), s = -1 tetangga plus.
    """
    v = np.roll(u, s, axis=axis)
    jenis, data = sisi
    if jenis == "P":
        return v
    tepi, cermin = (0, 1) if s == 1 else (-1, -2)
    w, u0 = np.moveaxis(v, axis, 0), np.moveaxis(u, axis, 0)
    c = (xs, ys)[axis]
    letak = c[tepi] - s * h if jenis == "D" else c[tepi]
    xb, yb = (letak, ys) if axis == 0 else (xs, letak)
    nilai = data(xb, yb) if callable(data) else data
    if jenis == "D":
        w[tepi] = nilai
    elif jenis == "N":
        w[tepi] = u0[cermin] - s * 2 * h * nilai
    else:
        beta, u_inf = data
        w[tepi] = u0[cermin] - 2 * h * beta * (u0[tepi] - u_inf)
    return v

def koreksi_batas_2d(u, x, y, bc):
    """Tetangga xm, xp, ym, yp dengan koreksi keempat sisi.

    bc = (kiri, kanan, bawah, atas); x, y: koordinat titik disimpan.
    """
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (geser_2d(u, 1, 0, bc[0], x, y, dx),
            geser_2d(u, -1, 0, bc[1], x, y, dx),
            geser_2d(u, 1, 1, bc[2], x, y, dy),
            geser_2d(u, -1, 1, bc[3], x, y, dy))

def lap5_bc(u, x, y, bc):
    """Laplacian 5 titik dengan kondisi batas bc."""
    xm, xp, ym, yp = koreksi_batas_2d(u, x, y, bc)
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (xm - 2 * u + xp) / dx**2 + (ym - 2 * u + yp) / dy**2

def bc_nol(bc):
    """Kondisi batas yang sama dengan data nol."""
    return tuple((j, (d[0], 0.0) if j == "R" else 0.0) for j, d in bc)

def sistem(s, x, y, bc):
    """A (LinearOperator) dan b dari -lap u = s dengan batas bc."""
    n, bc0 = s.shape, bc_nol(bc)
    A = LinearOperator((s.size, s.size), dtype=float, matvec=lambda v:
                       -lap5_bc(v.reshape(n), x, y, bc0).ravel())
    return A, (s + lap5_bc(np.zeros(n), x, y, bc)).ravel()

def jacobi(u, s, x, y, bc, merah, omega):
    """Satu sapuan Jacobi: semua titik memakai nilai lama."""
    h = x[1] - x[0]
    return (sum(koreksi_batas_2d(u, x, y, bc)) + h**2 * s) / 4

def sor(u, s, x, y, bc, merah, omega):
    """Satu sapuan SOR merah-hitam; omega = 1 adalah Gauss-Seidel."""
    h = x[1] - x[0]
    for warna in (merah, ~merah):
        gs = (sum(koreksi_batas_2d(u, x, y, bc)) + h**2 * s) / 4
        u = np.where(warna, (1 - omega) * u + omega * gs, u)
    return u

def iterasi(sapu, s, x, y, bc, omega=1.0, tol=1e-8, maks=10**6):
    """Ulangi sapuan sampai |r| / |b| < tol; kembalikan u dan riwayat."""
    I, K = np.indices(s.shape)
    merah = (I + K) % 2 == 0
    u, rw = np.zeros_like(s), [1.0]
    nb = np.linalg.norm(s + lap5_bc(u, x, y, bc))
    while rw[-1] > tol and len(rw) <= maks:
        u = sapu(u, s, x, y, bc, merah, omega)
        rw.append(np.linalg.norm(s + lap5_bc(u, x, y, bc)) / nb)
    return u, np.array(rw)

def poisson_cg(s, x, y, bc, tol=1e-8):
    """cg dengan riwayat residu; tanda tangan mirip iterasi."""
    A, b = sistem(s, x, y, bc)
    rw, nb = [1.0], np.linalg.norm(b)
    v, info = cg(A, b, rtol=tol, callback=lambda v: rw.append(
        np.linalg.norm(b - A @ v) / nb))
    if info != 0:
        raise RuntimeError(f"cg tidak konvergen, info = {info}")
    return v.reshape(s.shape), np.array(rw)

def poisson_dst(s, h):
    """Pembalik tepat -lap5 dengan u = 0 di keempat sisi."""
    lam = [4 / h**2 * np.sin(np.pi * np.arange(1, n + 1)
                             / (2 * (n + 1)))**2 for n in s.shape]
    simbol = lam[0][:, None] + lam[1][None, :]
    return idstn(dstn(s, type=1) / simbol, type=1)

def eksak(X, Y, n_suku=200):
    """Solusi -lap u = 1, u = 0 di tepi kotak satuan."""
    u = X * (1 - X) / 2
    for m in range(1, 2 * n_suku, 2):
        a = m * np.pi
        rasio = (np.exp(-a * Y) + np.exp(-a * (1 - Y))) \
            / (1 + np.exp(-a))             # cosh(a(Y-1/2)) / cosh(a/2)
        u -= 4 / a**3 * np.sin(a * X) * rasio
    return u

bc = (("D", 0.0),) * 4
hasil = {}
print("   N  metode   iterasi  ramalan   rho ukur  rho teori"
      "  |u - u_dst|")
for N in (32, 64, 128):
    h = 1.0 / N
    x = y = np.arange(1, N) * h
    s = np.ones((N - 1, N - 1))
    ud = poisson_dst(s, h)
    rho_j, w_opt = np.cos(np.pi * h), 2 / (1 + np.sin(np.pi * h))
    akar = np.tan(np.pi * h / 2)                 # 1 / akar(kondisi)
    rho_cg = (1 - akar) / (1 + akar)
    for nama, sapu, omega, rho in (
            ("Jacobi", jacobi, 1.0, rho_j), ("GS", sor, 1.0, rho_j**2),
            ("SOR", sor, w_opt, w_opt - 1), ("cg", None, 0, rho_cg)):
        if nama == "cg":
            u, rw = poisson_cg(s, x, y, bc)
        else:
            u, rw = iterasi(sapu, s, x, y, bc, omega)
        k = len(rw) - 1
        m = k // 4
        ukur = (rw[-1] / rw[-1 - m])**(1 / m)
        ramal = np.log(1e-8) / np.log(rho)
        print(f"{N:4d}  {nama:6s}  {k:8d}  {ramal:7.0f}"
              f"   {ukur:.6f}   {rho:.6f}     {np.abs(u - ud).max():.1e}")
        hasil[N, nama] = rw

print("   N    u maks      galat maks  orde   debit       galat debit")
lama = None
for N in (32, 64, 128, 256, 512):
    h = 1.0 / N
    x = np.arange(1, N) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    u = poisson_dst(np.ones_like(X), h)
    e = np.abs(u - eksak(X, Y)).max()
    m = np.arange(1, 400, 2) * np.pi
    debit = 1 / 12 - 16 * np.sum(np.tanh(m / 2) / m**5)
    orde = "    " if lama is None else f"{np.log2(lama / e):4.2f}"
    print(f"{N:4d}  {u.max():.7f}    {e:.2e}   {orde}  {h*h*u.sum():.7f}"
          f"   {h * h * u.sum() - debit:9.2e}")
    lama = e
print(f"deret: u(1/2, 1/2) = {eksak(np.array(0.5), np.array(0.5)):.7f}, "
      f"debit = {debit:.7f}")

N = 64
x = np.arange(N + 1) / N
X, Y = np.meshgrid(x, x, indexing="ij")
u = np.pad(poisson_dst(np.ones((N - 1, N - 1)), 1 / N), 1)
fig = plt.figure(figsize=(4.843, 2.3))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.plot_surface(X, Y, u, cmap="viridis", rstride=2, cstride=2, lw=0)
ax.set(xlabel="$x$", ylabel="$y$", xticks=[0, 0.5, 1],
       yticks=[0, 0.5, 1], zticks=[0, 0.03, 0.06])
ax.tick_params(pad=-2)
ax.xaxis.labelpad = ax.yaxis.labelpad = -6
ax = fig.add_subplot(1, 2, 2)
for nama in ("Jacobi", "GS", "SOR", "cg"):
    rw = hasil[128, nama]
    ax.loglog(np.arange(1, rw.size), rw[1:], label=nama)
ax.set(xlabel="iterasi $k$", ylabel="residu relatif", ylim=(1e-9, 30))
ax.legend(loc="lower left")
fig.savefig("../gambar/bab19_penyelesai.pdf")
