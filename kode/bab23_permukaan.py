import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.special import sph_harm_y
import matplotlib.pyplot as plt

def grid_bola(Nt, Np):
    """theta_j = (j + 1/2) pi / Nt (dari kutub utara), phi_k = k dp."""
    return (np.arange(Nt) + 0.5) * np.pi / Nt, \
        np.arange(Np) * 2 * np.pi / Np

def sin_sisi(Nt):
    """sin(theta) di Nt + 1 sisi sel; tepat nol di kedua kutub."""
    s = np.sin(np.arange(Nt + 1) * np.pi / Nt)
    s[0] = s[-1] = 0.0
    return s[:, None]

def lap_permukaan(u, isi=None):
    """Laplacian permukaan bola satuan; dua sumbu terakhir u: th, ph.

    isi: None (sisa np.roll), "seberang", "cermin", atau bilangan;
    hanya untuk menunjukkan bahwa isi ghost point tidak berpengaruh.
    """
    Nt, Np = u.shape[-2:]
    dt, dp, s = np.pi / Nt, 2 * np.pi / Np, sin_sisi(Nt)
    um, up = np.roll(u, 1, axis=-2), np.roll(u, -1, axis=-2)
    if isi is not None:
        for g, j in ((um, 0), (up, -1)):
            g[..., j, :] = {
                "seberang": np.roll(u[..., j, :], Np // 2, axis=-1),
                "cermin": u[..., j, :]}.get(isi, isi)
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

def ylm(l, m, th, ph):
    """Harmonik bola nyata (bagian kosinus), maksimum 1."""
    y = sph_harm_y(l, m, th[:, None], ph).real
    return y / np.abs(y).max()

# 1) Isi ghost point di kutub, dan matriksnya
Nt, Np = 8, 16
u = np.random.default_rng(1).standard_normal((Nt, Np))
d = lap_permukaan(u)
print("beda isi ghost:", ", ".join(
    f"{isi}: {np.abs(lap_permukaan(u, isi) - d).max():.0e}"
    for isi in ("seberang", "cermin", 1e6)))
A = matriks_permukaan(Nt, Np)
W = sparse.diags(np.repeat(np.sin(grid_bola(Nt, Np)[0]), Np))
print(f"matriks vs np.roll: {np.abs(A @ u.ravel() - d.ravel()).max():.0e}"
      f", W A simetris: {abs(W @ A - (W @ A).T).max():.0e}")
print(f"np.sin(np.pi) = {np.sin(np.pi):.1e}")

# 2) Nilai eigen terhadap l (l + 1), dan sisa lokal
print("nilai eigen terkecil W^(1/2) A W^(-1/2): galat relatif maksimum")
print("   N    l = 1             l = 2             l = 3")
lama = None
for N in (8, 16, 32, 64):
    A = matriks_permukaan(N, 2 * N)
    w = np.sqrt(np.repeat(np.sin(grid_bola(N, 2 * N)[0]), 2 * N))
    S = sparse.diags(w) @ A @ sparse.diags(1 / w)
    lam = np.sort(-eigsh((S + S.T) / 2, k=16, sigma=0.5,
                         return_eigenvectors=False))
    e = [np.abs(lam[l * l:(l + 1)**2] / (l * (l + 1)) - 1).max()
         for l in (1, 2, 3)]
    o = ["  - "] * 3 if lama is None else [
        f"{v:.2f}" for v in np.log2(np.array(lama) / e)]
    lama = e
    print(f"{N:4d}   " + "   ".join(f"{a:.2e} ({b})"
                                   for a, b in zip(e, o)))
print("sisa lokal lap Y + l (l + 1) Y: nilai maksimum")
print("   N    Y_1^0      Y_1^1      Y_2^1      Y_3^2")
for N in (16, 32, 64, 128):
    th, ph = grid_bola(N, 2 * N)
    s = []
    for l, m in ((1, 0), (1, 1), (2, 1), (3, 2)):
        y = ylm(l, m, th, ph)
        s.append(np.abs(lap_permukaan(y) + l * (l + 1) * y).max())
    print(f"{N:4d}   " + "   ".join(f"{v:.2e}" for v in s))

fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.25),
                        subplot_kw=dict(projection="mollweide"))
th, ph = grid_bola(90, 181)
for ax, (l, m) in zip(axs, ((1, 0), (2, 1), (3, 2), (6, 6))):
    y = sph_harm_y(l, m, th[:, None], ph - np.pi).real
    ax.pcolormesh(ph - np.pi, np.pi / 2 - th, y, cmap="RdBu_r",
                  shading="gouraud", rasterized=True)
    ax.set(xticks=[], yticks=[], title=f"$l={l}$, $m={m}$")
fig.savefig("../gambar/bab23_harmonik.pdf")
