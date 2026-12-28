import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import spsolve
from scipy.special import eval_legendre, roots_legendre
import matplotlib.pyplot as plt

def hantu(u, sisi, h):
    """Ghost point grid sel di luar satu tepi.

    sisi: ("D", g) nilai u; ("N", p) turunan ke arah luar domain;
    ("R", (beta, u_inf)) dengan -u_n = beta (u - u_inf). Data berupa
    bilangan atau array sepanjang tepi.
    """
    jenis, data = sisi
    if jenis == "D":
        return 2 * data - u
    if jenis == "N":
        return u + h * data
    b, u_inf = data[0] * h, data[1]
    return ((2 - b) * u + 2 * b * u_inf) / (2 + b)

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def grid_bola(Nt, Np):
    """theta_j = (j + 1/2) pi / Nt (dari kutub utara), phi_k = k dp."""
    return (np.arange(Nt) + 0.5) * np.pi / Nt, \
        np.arange(Np) * 2 * np.pi / Np

def sin_sisi(Nt):
    """sin(theta) di Nt + 1 sisi sel; tepat nol di kedua kutub."""
    s = np.sin(np.arange(Nt + 1) * np.pi / Nt)
    s[0] = s[-1] = 0.0
    return s[:, None]

def lap_permukaan(u):
    """Laplacian permukaan bola satuan; dua sumbu terakhir u: th, ph."""
    Nt, Np = u.shape[-2:]
    dt, dp, s = np.pi / Nt, 2 * np.pi / Np, sin_sisi(Nt)
    um, up = np.roll(u, 1, axis=-2), np.roll(u, -1, axis=-2)
    sth = np.sin((np.arange(Nt) + 0.5) * dt)[:, None]
    d = (s[1:] * (up - u) - s[:-1] * (u - um)) / (sth * dt**2)
    return d + (np.roll(u, 1, axis=-1) - 2 * u
                + np.roll(u, -1, axis=-1)) / (sth * dp)**2

def matriks_permukaan(Nt, Np):
    """Matriks sparse lap_permukaan, urutan ravel (phi tercepat)."""
    dt, dp, s = np.pi / Nt, 2 * np.pi / Np, sin_sisi(Nt)[:, 0]
    sth = np.sin((np.arange(Nt) + 0.5) * dt)
    T = sparse.diags([s[1:-1] / sth[1:], -(s[1:] + s[:-1]) / sth,
                      s[1:-1] / sth[:-1]], [-1, 0, 1]) / dt**2
    I = np.eye(Np)
    P = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    return (sparse.kron(T, sparse.eye(Np)) + sparse.kron(
        sparse.diags(1 / (sth * dp)**2),
        sparse.csr_matrix(P))).tocsc()

def lap_bola(u, r, dr, bc):
    """Laplacian bola; u (N, Nt, Np), Nt = 1 dan/atau Np = 1 boleh.

    bc = (dalam, luar); dalam None: bola pejal, pusat tanpa koreksi.
    """
    um, up = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    r = r[:, None, None]
    d = ((r + dr / 2)**2 * (up - u) - (r - dr / 2)**2 * (u - um)) / dr**2
    return (d + lap_permukaan(u)) / (r**2 + dr**2 / 12)

def matriks_bola(r, dr, Nt, Np, bc):
    """Matriks sparse lap_bola dengan data batas nol."""
    nol = [None if s is None else
           (s[0], (s[1][0], 0.0) if s[0] == "R" else 0.0) for s in bc]
    kiri, kanan = (r - dr / 2)**2 / dr**2, (r + dr / 2)**2 / dr**2
    d = -kiri - kanan
    d[-1] += kanan[-1] * hantu(1.0, nol[1], dr)
    if nol[0] is not None:
        d[0] += kiri[0] * hantu(1.0, nol[0], dr)
    R = sparse.diags([kiri[1:], d, kanan[:-1]], [-1, 0, 1])
    S = matriks_permukaan(Nt, Np)
    B = sparse.diags(np.repeat(1 / (r**2 + dr**2 / 12), Nt * Np))
    return (B @ (sparse.kron(R, sparse.eye(Nt * Np))
                 + sparse.kron(sparse.eye(r.size), S))).tocsc()

def f(t, y, A, b):
    """u_t = A u + b; b berasal dari data batas."""
    return A @ y + b

def eksak(r, th, beta, n=200):
    """Tunak: jumlah s_l / (l + beta) r^l P_l(cos th)."""
    x, w = roots_legendre(400)
    x, w = (x + 1) / 2, w / 2             # hanya sisi siang, x > 0
    u = 0.0
    for l in range(n):
        s = (2 * l + 1) / 2 * np.sum(w * x * eval_legendre(l, x))
        u = u + s / (l + beta) * np.outer(
            r**l, eval_legendre(l, np.cos(th)))
    return u

# 1) Matriks terhadap np.roll, dan keadaan tunak
r, dr = grid_sel(5, 0, 1)
u = np.random.default_rng(1).standard_normal((5, 6, 12))
bc = (None, ("R", (2.0, 0.0)))
A = matriks_bola(r, dr, 6, 12, bc)
beda = A @ u.ravel() - lap_bola(u, r, dr, bc).ravel()
print(f"matriks vs np.roll (3D): {np.abs(beda).max() * dr**2:.0e}")
print("bola yang disinari, tunak: galat maksimum dan neraca")
print("beta    N    galat      orde    keluar / masuk - 1")
for beta in (0.5, 5.0):
    lama = None
    for N in (10, 20, 40, 80):
        r, dr = grid_sel(N, 0, 1)
        th = grid_bola(N, 1)[0]
        s = np.maximum(np.cos(th), 0)[:, None]
        bc = (None, ("R", (beta, s / beta)))
        A = matriks_bola(r, dr, N, 1, bc)
        b = lap_bola(np.zeros((N, N, 1)), r, dr, bc)
        u = spsolve(A, -b.ravel()).reshape(N, N)
        e = np.abs(u - eksak(r, th, beta)).max()
        orde = f"{np.log2(lama / e):.2f}" if lama else "  - "
        lama = e
        muka = (u[-1] + hantu(u[-1], ("R", (beta, s[:, 0] / beta)),
                              dr)) / 2
        q = np.sum(np.sin(th) * beta * muka) \
            / np.sum(np.sin(th) * s[:, 0])
        print(f"{beta:3.1f}   {N:3d}   {e:.2e}   {orde}    {q - 1:8.0e}")

# 2) Dari dingin sampai tunak
N, beta = 40, 0.5
r, dr = grid_sel(N, 0, 1)
th = grid_bola(N, 1)[0]
s = np.maximum(np.cos(th), 0)[:, None]
bc = (None, ("R", (beta, s / beta)))
A = matriks_bola(r, dr, N, 1, bc)
b = lap_bola(np.zeros((N, N, 1)), r, dr, bc).ravel()
t = np.array([0, 0.05, 0.3, 1.0, 3.0, 10.0])
sol = solve_ivp(f, (0, 10), np.zeros(N * N), method="BDF", jac=A,
                args=(A, b), t_eval=t, rtol=1e-6, atol=1e-8)
u = sol.y.T.reshape(-1, N, N)
w = np.outer((r**2 + dr**2 / 12) * dr, np.sin(th)) \
    / np.sum(np.sin(th)) * 3
print(f"beta = {beta}, nfev = {sol.nfev}")
print("   t     rata-rata   siang (r~1)   malam (r~1)")
for k in range(t.size):
    print(f"{t[k]:5.2f}   {np.sum(w * u[k]):7.4f}     "
          f"{u[k, -1, 0]:7.4f}       {u[k, -1, -1]:7.4f}")

fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.55), sharey=True)
s = np.r_[0, th, np.pi]
x, z = np.outer(np.r_[0, r], np.sin(s)), np.outer(np.r_[0, r], np.cos(s))
for ax, k in zip(axs, (1, 2, 3, 5)):
    v = np.pad(u[k], 1, mode="edge")[:-1]
    v[0] = v[1].mean()
    for tanda in (1, -1):
        pc = ax.pcolormesh(z, tanda * x, v, cmap="inferno", vmin=0,
                           vmax=1, shading="gouraud", rasterized=True)
        ax.contour(z, tanda * x, v, np.arange(0.1, 1, 0.1),
                   colors="w", linewidths=0.4)
    ax.set(aspect="equal", title=f"$t={t[k]:g}$", xticks=[-1, 0, 1],
           yticks=[-1, 0, 1], xlabel="$z$", xlim=(-1.05, 1.05))
axs[0].set_ylabel("$x$")
fig.colorbar(pc, ax=axs, shrink=0.8, label="$u$")
fig.savefig("../gambar/bab23_sinar.pdf")
