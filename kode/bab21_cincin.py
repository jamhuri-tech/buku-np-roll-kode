import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse.linalg import eigs, spsolve
from scipy.special import j0, y0
import matplotlib.pyplot as plt

def hantu(u, sisi, dr):
    """Ghost point grid sel di luar tepi lingkaran.

    sisi: ("D", g) nilai u; ("N", p) turunan ke arah luar domain;
    ("R", (beta, u_inf)) dengan -u_n = beta (u - u_inf). Data berupa
    bilangan atau array sepanjang theta.
    """
    jenis, data = sisi
    if jenis == "D":
        return 2 * data - u
    if jenis == "N":
        return u + dr * data
    b, u_inf = data[0] * dr, data[1]
    return ((2 - b) * u + 2 * b * u_inf) / (2 + b)

def lap_polar(u, r, dr, bc):
    """Laplacian polar 5 titik; bc = (dalam, luar), dalam None: pusat."""
    um = np.roll(u, 1, axis=0)
    up = np.roll(u, -1, axis=0)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    r, dt = r[:, None], 2 * np.pi / u.shape[1]
    radial = ((r + dr / 2) * (up - u) - (r - dr / 2) * (u - um)) / r
    sudut = np.roll(u, 1, axis=1) - 2 * u + np.roll(u, -1, axis=1)
    return radial / dr**2 + sudut / (r * dt)**2

def grid_polar(N, Nt, a=0.0, b=1.0):
    """r_i = a + (i + 1/2) dr di a < r < b dan theta_k = k dt."""
    dr = (b - a) / N
    r = a + (np.arange(N) + 0.5) * dr
    return r, dr, np.arange(Nt) * 2 * np.pi / Nt

def matriks_polar(r, dr, Nt, bc):
    """Matriks sparse lap_polar dengan data batas nol."""
    nol = [None if s is None else
           (s[0], (s[1][0], 0.0) if s[0] == "R" else 0.0) for s in bc]
    kiri, kanan = (r - dr / 2) / r, (r + dr / 2) / r
    d = np.outer(-kiri - kanan, np.ones(Nt))
    d[-1] += kanan[-1] * hantu(1.0, nol[1], dr)
    if nol[0] is not None:
        d[0] += kiri[0] * hantu(1.0, nol[0], dr)
    R = sparse.diags([kiri[1:], kanan[:-1]], [-1, 1]) / dr**2
    I = np.eye(Nt)
    T = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    T = sparse.csr_matrix(T) / (2 * np.pi / Nt)**2
    return (sparse.kron(R, sparse.eye(Nt))
            + sparse.diags(d.ravel() / dr**2)
            + sparse.kron(sparse.diags(1 / r**2), T)).tocsc()

def f(t, y, shape, r, dr, bc, D):
    """u_t = D lap u di piringan atau cincin."""
    return D * lap_polar(y.reshape(shape), r, dr, bc).ravel()

def tunak(r, dr, Nt, bc):
    """Selesaikan lap u = 0 dengan data batas bc."""
    b = lap_polar(np.zeros((r.size, Nt)), r, dr, bc)
    u = spsolve(-matriks_polar(r, dr, Nt, bc), b.ravel())
    return u.reshape(r.size, Nt)

def kalor(u, a, b, dr, bc):
    """Kalor per satuan waktu lewat sisi dalam (masuk) dan luar."""
    dt = 2 * np.pi / u.shape[-1]
    masuk = (hantu(u[0], bc[0], dr) - u[0]) / dr * a * dt
    keluar = (u[-1] - hantu(u[-1], bc[1], dr)) / dr * b * dt
    return masuk.sum(), keluar.sum()

# 1) Simetri radial: cukup satu titik di arah theta
beta = 0.5
print("pipa berisolasi, 1 < r < b, beta = 0.5: kalor q per satuan D")
print("    b     q (N = 10)   q (N = 40)   eksak      orde")
for b in (1.25, 1.5, 2.0, 3.0, 6.0):
    q = []
    for N in (10, 20, 40):
        r, dr, th = grid_polar(N, 1, 1.0, b)
        bc = (("D", 1.0), ("R", (beta, 0.0)))
        q.append(kalor(tunak(r, dr, 1, bc), 1.0, b, dr, bc)[0])
    ref = 2 * np.pi / (np.log(b) + 1 / (beta * b))
    e = np.abs(np.array(q) - ref)
    print(f"  {b:4.2f}   {q[0]:.6f}     {q[2]:.6f}     {ref:.6f}   "
          f"{np.log2(e[1] / e[2]):.2f}")
print(f"  tanpa isolasi: {2 * np.pi * beta:.6f}")

# 2) Nilai eigen terkecil cincin 1 < r < 2 dengan u = 0 di kedua tepi
kk = brentq(lambda k: j0(k) * y0(2 * k) - j0(2 * k) * y0(k), 3, 3.3)
print(f"cincin 1 < r < 2: lambda_1 = {kk**2:.6f}")
print("  galat relatif (N = 10, 20, 40):", end="")
for N in (10, 20, 40):
    r, dr, th = grid_polar(N, 4 * N, 1.0, 2.0)
    A = matriks_polar(r, dr, 4 * N, (("D", 0.0),) * 2)
    lam = eigs(-A, 1, sigma=0, v0=np.ones(r.size * 4 * N))[0][0].real
    print(f" {lam / kk**2 - 1:.2e}", end="")
print()

# 3) Angin dari kiri: beta bergantung pada theta
N, Nt, b, D = 24, 96, 2.0, 1.0
r, dr, th = grid_polar(N, Nt, 1.0, b)
bc = (("D", 1.0), ("R", (beta * (1 - 0.9 * np.cos(th)), 0.0)))
u0 = np.zeros((N, Nt))
t = np.array([0.1, 0.5, 2.0, 6.0])
sol = solve_ivp(f, (0, t[-1]), u0.ravel(), method="BDF", t_eval=t,
                jac=D * matriks_polar(r, dr, Nt, bc), rtol=1e-8,
                atol=1e-10, args=(u0.shape, r, dr, bc, D))
v = sol.y.T.reshape(-1, N, Nt)
luas = r[:, None] * dr * th[1]
print("angin dari kiri, b = 2")
print("    t     masuk     keluar    tersimpan   d/dt tersimpan   "
      "selisih")
for s, w in zip(t, v):
    masuk, keluar = kalor(w, 1.0, b, dr, bc)
    naik = np.sum(luas * D * lap_polar(w, r, dr, bc))
    print(f"  {s:3.1f}  {masuk:8.5f}  {keluar:8.5f}  "
          f"{np.sum(luas * w):8.5f}    {naik:9.5f}         "
          f"{abs(naik - masuk + keluar):.0e}")
w = tunak(r, dr, Nt, bc)
masuk, keluar = kalor(w, 1.0, b, dr, bc)
muka = (w[-1] + hantu(w[-1], bc[1], dr)) / 2
print(f"  tunak: masuk {masuk:.5f}, keluar {keluar:.5f}, selisih "
      f"{masuk - keluar:.0e}")
print(f"  suhu permukaan luar: {muka.min():.3f} (kiri) sampai "
      f"{muka.max():.3f} (kanan)")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2),
                        width_ratios=[1.1, 1])
tt = np.append(th, 2 * np.pi)
xx, yy = r[:, None] * np.cos(tt), r[:, None] * np.sin(tt)
ww = np.c_[w, w[:, 0]]
pc = axs[0].pcolormesh(xx, yy, ww, cmap="magma", vmin=0, vmax=1,
                       shading="gouraud", rasterized=True)
axs[0].contour(xx, yy, ww, np.arange(0.2, 1, 0.1), colors="w",
               linewidths=0.5)
axs[0].set(aspect="equal", xlabel="$x$", ylabel="$y$",
           xticks=[-2, -1, 0, 1, 2], yticks=[-2, -1, 0, 1, 2])
fig.colorbar(pc, ax=axs[0], label="$u$", shrink=0.85)
bb = np.linspace(1, 6, 200)
for be, w1 in ((0.3, "C0"), (0.5, "k"), (1.0, "C3")):
    axs[1].plot(bb, 2 * np.pi / (np.log(bb) + 1 / (be * bb)), "-",
                color=w1, label=rf"$\beta={be}$")
    if be < 1:
        axs[1].plot(1 / be, 2 * np.pi / (1 - np.log(be)), "o", ms=3,
                    color=w1)
axs[1].set(xlabel="jari-jari luar $b$", ylabel="kalor $q/D$",
           xlim=(1, 6), ylim=(1.5, 6.6))
axs[1].legend(loc="upper right")
fig.savefig("../gambar/bab21_cincin.pdf")
