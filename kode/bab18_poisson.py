import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.sparse.linalg import LinearOperator, cg
import matplotlib.pyplot as plt

def grad2(u, dx, dy):
    """Gradien central difference 2D periodik: (u_x, u_y)."""
    gx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)
    gy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dy)
    return gx, gy

def div2(qx, qy, dx, dy):
    """Divergensi central difference 2D periodik: d(qx)/dx + d(qy)/dy."""
    return ((np.roll(qx, -1, axis=0) - np.roll(qx, 1, axis=0)) / (2 * dx)
            + (np.roll(qy, -1, axis=1) - np.roll(qy, 1, axis=1))
            / (2 * dy))

def lap2(u, dx, dy):
    """Laplacian 5 titik 2D periodik."""
    return ((np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0))
            / dx**2
            + (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1))
            / dy**2)

def psi_cg(w, h, rtol=1e-10, riwayat=None):
    """Selesaikan -lap2(psi) = w dengan cg; rata-rata psi nol."""
    A = LinearOperator((w.size, w.size), dtype=float, matvec=lambda v:
                       -lap2(v.reshape(w.shape), h, h).ravel())
    b = (w - w.mean()).ravel()
    nb = np.linalg.norm(b)
    cb = None
    if riwayat is not None:
        cb = lambda v: riwayat.append(np.linalg.norm(b - A @ v) / nb)
    psi, info = cg(A, b, rtol=rtol, atol=0.0, callback=cb)
    if info != 0:
        raise RuntimeError(f"cg tidak konvergen, info = {info}")
    return (psi - psi.mean()).reshape(w.shape)

def simbol5(nx, ny, h):
    """Simbol -lap2 pada susunan rfft2; entri (0, 0) diganti 1."""
    kx = 2 * np.pi * np.fft.fftfreq(nx, h)[:, None]
    ky = 2 * np.pi * np.fft.rfftfreq(ny, h)[None, :]
    s = 4 / h**2 * (np.sin(kx * h / 2)**2 + np.sin(ky * h / 2)**2)
    s[0, 0] = 1.0
    return s

def psi_fft(w, simbol):
    """Selesaikan -lap2(psi) = w dengan FFT; rata-rata psi nol."""
    wh = rfft2(w)
    wh[0, 0] = 0.0
    return irfft2(wh / simbol, s=w.shape)

def simbol_eksak(nx, ny, h):
    """Simbol -laplacian yang sebenarnya, kx^2 + ky^2."""
    kx = 2 * np.pi * np.fft.fftfreq(nx, h)[:, None]
    ky = 2 * np.pi * np.fft.rfftfreq(ny, h)[None, :]
    s = kx**2 + ky**2
    s[0, 0] = 1.0
    return s

def contoh(N):
    """psi = exp(sin x + cos y) tanpa rata-rata, dan w = -lap psi."""
    h = 2 * np.pi / N
    x = np.arange(N) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    p = np.exp(np.sin(X) + np.cos(Y))
    w = -p * (np.cos(X)**2 - np.sin(X) + np.sin(Y)**2 - np.cos(Y))
    return X, Y, h, p - p.mean(), w

print("galat maks psi dan banyak iterasi cg (rtol = 1e-10)")
print("   N   galat cg   orde  |cg-fft|  iter mulus  iter acak")
rng = np.random.default_rng(1)
lama, jejak = None, {}
for N in (32, 64, 128, 256):
    X, Y, h, pe, w = contoh(N)
    r1, r2 = [], []
    p1 = psi_cg(w, h, riwayat=r1)
    p2 = psi_fft(w, simbol5(N, N, h))
    psi_cg(rng.standard_normal((N, N)), h, riwayat=r2)
    e = np.abs(p1 - pe).max()
    orde = "    " if lama is None else f"{np.log2(lama / e):.2f}"
    print(f"{N:4d}   {e:.2e}   {orde}  {np.abs(p1 - p2).max():.1e}"
          f"  {len(r1):10d}  {len(r2):9d}")
    lama, jejak[N] = e, r2

N = 64
X, Y, h, pe, w = contoh(N)
s5 = simbol5(N, N, h)
print(f"residu |w + lap2(psi)| maks, N = {N}")
for nama, s in (("simbol 5 titik", s5),
                ("kx^2 + ky^2", simbol_eksak(N, N, h))):
    p = psi_fft(w, s)
    print(f"  {nama:14s}  residu {np.abs(w + lap2(p, h, h)).max():.1e}"
          f"  galat psi {np.abs(p - pe).max():.1e}")

A = LinearOperator((N * N, N * N), dtype=float, matvec=lambda v:
                   -lap2(v.reshape(N, N), h, h).ravel())
b = w.ravel() + 0.5                            # rata-rata tidak nol
v, info = cg(A, b, rtol=1e-10, atol=0.0, maxiter=500)
print(f"cg tanpa proyeksi, rata-rata w = 0.5: info = {info}, "
      f"residu {np.linalg.norm(b - A @ v) / np.linalg.norm(b):.1e}")

p = psi_fft(w, s5)
px, py = grad2(p, h, h)
a, b = py, -px                                 # a = psi_y, b = -psi_x
rot = grad2(b, h, h)[0] - grad2(a, h, h)[1]    # b_x - a_y, 2 h
print(f"divergensi diskret maks: {np.abs(div2(a, b, h, h)).max():.1e}")
print(f"|rot - w| maks: {np.abs(rot - w).max():.2e}")
catur = (-1.0)**np.add.outer(np.arange(N), np.arange(N))
lebar = lambda u: div2(*grad2(u, h, h), h, h)
print(f"papan catur: |div2(grad2)| = {np.abs(lebar(catur)).max():.0e}, "
      f"|lap2| h^2 = {np.abs(lap2(catur, h, h)).max() * h**2:.1f}")

fig, axs = plt.subplots(1, 3, figsize=(4.843, 2.1))
g = np.abs(w).max()
axs[0].pcolormesh(X, Y, w, cmap="RdBu_r", vmin=-g, vmax=g,
                  shading="nearest", rasterized=True)
axs[0].contour(X, Y, p, 8, colors="k", linewidths=0.5,
               linestyles="solid")
q = 6
axs[0].quiver(X[::q, ::q], Y[::q, ::q], a[::q, ::q], b[::q, ::q],
              color="0.25", width=0.008)
axs[0].set(aspect="equal", xlabel="$x$", ylabel="$y$",
           xticks=[0, 2, 4, 6], title=r"$\omega$, $\psi$, dan $(a,b)$")
for n, r in jejak.items():
    axs[1].semilogy(np.arange(1, len(r) + 1), r, label=f"$N={n}$")
axs[1].set(xlabel="iterasi cg", title="residu relatif",
           ylim=(1e-11, 1e9), yticks=[1e-10, 1e-5, 1])
axs[1].legend(loc="upper right", handlelength=1.0)
kh = np.linspace(0, np.pi, 200)
axs[2].plot(kh, kh**2, "k--", label="eksak")
axs[2].plot(kh, 4 * np.sin(kh / 2)**2, "C0", label=r"\texttt{lap2}")
axs[2].plot(kh, np.sin(kh)**2, "C3", label=r"\texttt{div2(grad2)}")
axs[2].set(xlabel=r"$\kappa_x h$", title=r"simbol $\times\,h^2$")
axs[2].set(ylim=(-0.3, 15), xticks=[0, 1, 2, 3])
axs[2].legend(loc="upper left", handlelength=1.2)
fig.savefig("../gambar/bab18_poisson.pdf")
