import numpy as np
from scipy.integrate import solve_ivp
from skimage.measure import marching_cubes, mesh_surface_area
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def lap7(u, h):
    """Laplacian 7 titik periodik, h sama di ketiga sumbu."""
    return sum(np.roll(u, 1, axis=a) - 2 * u + np.roll(u, -1, axis=a)
               for a in range(3)) / h**2

def giroid(x, y, z):
    """Fungsi eigen Laplacian dengan nilai eigen -2."""
    return (np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z)
            + np.sin(z) * np.cos(x))

def bungkus(u):
    """Tambah satu lapis periodik di ujung setiap sumbu."""
    return np.pad(u, ((0, 1),) * 3, mode="wrap")

def permukaan(u, h, taraf):
    """Isosurface u = taraf: titik (dalam x, y, z) dan segitiga."""
    v, seg, _, _ = marching_cubes(u, taraf, spacing=(h, h, h))
    return v, seg

def euler(v, seg, h, N):
    """Karakteristik Euler setelah sisi berlawanan disatukan."""
    kunci = np.round(v / h * 1e4).astype(int) % (N * 10**4)
    nomor = np.unique(kunci, axis=0, return_inverse=True)[1].ravel()
    seg = nomor[seg]
    luas0 = (seg[:, 0] == seg[:, 1]) | (seg[:, 1] == seg[:, 2]) \
        | (seg[:, 2] == seg[:, 0])
    seg = seg[~luas0]
    sisi = np.sort(np.vstack([seg[:, [0, 1]], seg[:, [1, 2]],
                              seg[:, [2, 0]]]), axis=1)
    return (np.unique(seg).size - np.unique(sisi, axis=0).shape[0]
            + seg.shape[0])

def gambar_iso(ax, u, h, taraf, warna, alpha=1.0):
    """Gambar isosurface dengan bayangan sederhana."""
    v, seg = permukaan(u, h, taraf)
    m = Poly3DCollection(v[seg], facecolors=warna, alpha=alpha,
                         shade=True, edgecolors=warna, linewidth=0.3,
                         lightsource=LightSource(225, 45))
    m.set_rasterized(True)
    ax.add_collection3d(m)

def f(t, y, shape, h):
    """u_t = lap u, periodik di ketiga sumbu."""
    return lap7(y.reshape(shape), h).ravel()

def bidang(ax, x, u, taraf):
    """Kontur di bidang x = 0, y = maks, dan z = 0."""
    opsi = dict(levels=taraf, cmap="RdBu_r")
    P, Q = np.meshgrid(x, x, indexing="ij")
    ax.contourf(P, Q, u[:, :, 0], zdir="z", offset=x[0], **opsi)
    ax.contourf(P, u[:, -1, :], Q, zdir="y", offset=x[-1], **opsi)
    ax.contourf(u[0, :, :], P, Q, zdir="x", offset=x[0], **opsi)

def rapikan(ax, x, judul):
    """Batas sumbu harus diatur sendiri untuk koleksi 3D."""
    ax.set(xlim=(x[0], x[-1]), ylim=(x[0], x[-1]), zlim=(x[0], x[-1]),
           xticks=[], yticks=[], zticks=[], xlabel="$x$", ylabel="$y$",
           zlabel="$z$", title=judul)
    for sumbu in (ax.xaxis, ax.yaxis, ax.zaxis):
        sumbu.labelpad = -14
    ax.set_box_aspect((1, 1, 1), zoom=0.92)

# 1) Panas periodik di kubus (2 pi)^3: giroid meluruh tanpa berubah
print("  N    laju (eksak 2)   luas u = 0   Euler")
for N in (16, 32, 64):
    h = 2 * np.pi / N
    x = np.arange(N) * h
    X = np.meshgrid(x, x, x, indexing="ij", sparse=True)
    u0 = giroid(*X)
    laju = -(lap7(u0, h) * u0).sum() / (u0**2).sum()
    v, seg = permukaan(bungkus(u0), h, 0.0)
    luas = mesh_surface_area(v, seg) / (2 * np.pi)**2
    print(f" {N:3d}   {laju:.6f}         {luas:.6f}    "
          f"{euler(v, seg, h, N):4d}")

# 2) Giroid berderau: difusi menghapus derau lebih dulu
N, h = 32, 2 * np.pi / 32
x = np.arange(N) * h
X = np.meshgrid(x, x, x, indexing="ij", sparse=True)
u0 = giroid(*X)
awal = u0 + np.random.default_rng(3).standard_normal(u0.shape)
waktu = [0.0, 0.05, 0.4]
sol = solve_ivp(f, (0, 0.4), awal.ravel(), t_eval=waktu, rtol=1e-6,
                atol=1e-8, args=(u0.shape, h))
laju = 8 / h**2 * np.sin(h / 2)**2                # laju diskret
print("t      luas u = 0   Euler   selisih terhadap giroid (rms)")
medan = []
for t, y in zip(waktu, sol.y.T):
    u = y.reshape(u0.shape) * np.exp(laju * t)
    v, seg = permukaan(bungkus(u), h, 0.0)
    luas = mesh_surface_area(v, seg) / (2 * np.pi)**2
    print(f"{t:4.2f}   {luas:8.4f}   {euler(v, seg, h, N):6d}   "
          f"{np.sqrt(np.mean((u - u0)**2)):.4f}")
    medan.append(u)

# 3) Tiga cara melihat medan yang sama
xb, u = np.arange(N + 1) * h, bungkus(u0)
fig = plt.figure(figsize=(4.843, 1.9))
ax = fig.add_subplot(1, 3, 1)
c = ax.contourf(xb, xb, u[:, :, 8].T, levels=np.linspace(-1.6, 1.6, 9),
                cmap="RdBu_r")
ax.contour(xb, xb, u[:, :, 8].T, levels=[0.0], colors="k")
ax.set(xticks=[], yticks=[], xlabel="$x$", ylabel="$y$", aspect="equal",
       title=r"irisan $z=\pi/2$")
ax = fig.add_subplot(1, 3, 2, projection="3d")
bidang(ax, xb, u, np.linspace(-1.6, 1.6, 9))
rapikan(ax, xb, "kontur di tiga bidang")
ax = fig.add_subplot(1, 3, 3, projection="3d")
gambar_iso(ax, u, h, 0.0, "tab:orange")
rapikan(ax, xb, r"\emph{isosurface} $u=0$")
fig.savefig("../gambar/bab24_visual.pdf")

# 4) Isosurface pada tiga waktu
fig = plt.figure(figsize=(4.843, 1.9))
for i, (t, u) in enumerate(zip(waktu, medan)):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    gambar_iso(ax, bungkus(u), h, 0.0, "tab:orange")
    rapikan(ax, xb, f"$t={t}$")
fig.savefig("../gambar/bab24_giroid.pdf")
