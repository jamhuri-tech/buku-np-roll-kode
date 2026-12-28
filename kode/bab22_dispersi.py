import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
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

def lap_silinder(u, r, dr, dz, bc):
    """Laplacian silinder; u berukuran (N, Nz) atau (N, Nt, Nz).

    bc = (dalam, luar, bawah, atas). None: entri np.roll dibiarkan,
    yaitu sumbu untuk dalam dan periodik untuk bawah dan atas.
    """
    um, up = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    zm, zp = np.roll(u, 1, axis=-1), np.roll(u, -1, axis=-1)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    if bc[2] is not None:
        zm[..., 0] = hantu(u[..., 0], bc[2], dz)
    if bc[3] is not None:
        zp[..., -1] = hantu(u[..., -1], bc[3], dz)
    r = r.reshape(-1, *[1] * (u.ndim - 1))
    d = ((r + dr / 2) * (up - u) - (r - dr / 2) * (u - um)) / r / dr**2
    d = d + (zm - 2 * u + zp) / dz**2
    if u.ndim == 3:
        dt = 2 * np.pi / u.shape[1]
        d = d + (np.roll(u, 1, axis=1) - 2 * u
                 + np.roll(u, -1, axis=1)) / (r * dt)**2
    return d

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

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

def matriks_silinder(r, dr, Nt, Nz, dz, bc):
    """Matriks sparse lap_silinder, data batas nol; Nt = 1: (r, z)."""
    I = np.eye(Nz)
    Z = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    for tepi, lawan, sisi in ((0, -1, bc[2]), (-1, 0, bc[3])):
        if sisi is not None:
            nol = (sisi[1][0], 0.0) if sisi[0] == "R" else 0.0
            Z[tepi, lawan] = 0.0
            Z[tepi, tepi] += hantu(1.0, (sisi[0], nol), dz)
    P = matriks_polar(r, dr, Nt, bc[:2])
    return (sparse.kron(P, sparse.eye(Nz)) + sparse.kron(
        sparse.eye(r.size * Nt), sparse.csr_matrix(Z / dz**2))).tocsc()

def f(t, y, shape, r, dr, dz, bc, pe):
    """u_t = lap u - Pe (1 - 2 r^2) u_z, kerangka yang ikut bergerak."""
    u = y.reshape(shape)
    uz = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dz)
    lap = lap_silinder(u, r, dr, dz, bc)
    return (lap - pe * (1 - 2 * r[:, None]**2) * uz).ravel()

def jacobian(r, dr, Nz, dz, bc, pe):
    """Matriks f; u_z periodik dari np.roll pada matriks identitas."""
    I = np.eye(Nz)
    K = (np.roll(I, -1, axis=0) - np.roll(I, 1, axis=0)) / (2 * dz)
    w = sparse.diags(pe * (1 - 2 * r**2))
    return matriks_silinder(r, dr, 1, Nz, dz, bc) \
        - sparse.kron(w, sparse.csr_matrix(K), format="csc")

def jalan(N, Nz, L, t, pe, s0):
    """Gumpalan Gauss selebar s0 yang memenuhi penampang pipa."""
    r, dr = grid_sel(N, 0, 1)
    z, dz = grid_sel(Nz, -L / 2, L / 2)
    bc = (None, ("N", 0.0), None, None)
    u0 = np.tile(np.exp(-z**2 / (2 * s0**2)), (N, 1))
    sol = solve_ivp(f, (0, t[-1]), u0.ravel(), method="BDF", t_eval=t,
                    jac=jacobian(r, dr, Nz, dz, bc, pe), rtol=1e-7,
                    atol=1e-10, args=(u0.shape, r, dr, dz, bc, pe))
    return r, z, sol.y.T.reshape(-1, N, Nz)

def rata(u, r):
    """Rata-rata penampang dengan bobot r."""
    return np.tensordot(r, u, (0, -2)) / r.sum()

def ragam(c, z):
    """Letak tengah dan ragam profil c(z)."""
    tengah = np.sum(c * z, axis=-1) / np.sum(c, axis=-1)
    return tengah, np.sum(c * z**2, axis=-1) / np.sum(c, axis=-1) \
        - tengah**2

# 1) Difusivitas efektif dari laju pertumbuhan ragam
t = np.array([0.02, 0.1, 0.3, 1.0, 1.2])
print("difusivitas efektif D_ef / D = (d ragam / dt) / 2, t = 1 "
      "sampai 1.2")
print("    Pe    N   Nz    D_ef / D    1 + Pe^2/48   selisih   massa")
simpan = {}
for pe in (2.0, 10.0, 50.0):
    teori = 1 + pe**2 / 48
    for N in (8, 16, 32):
        L = 14 * np.sqrt(2 * teori * t[-1])
        r, z, v = jalan(N, 16 * N, L, t, pe, L / 40)
        c = np.array([rata(u, r) for u in v])
        s = ragam(c, z)[1]
        d_ef = (s[-1] - s[-2]) / (t[-1] - t[-2]) / 2
        massa = c[-1].sum() / c[0].sum() - 1
        print(f"  {pe:4.0f}  {N:3d}  {16 * N:3d}   {d_ef:9.5f}   "
              f"{teori:9.5f}    {d_ef / teori - 1:9.1e}   "
              f"{abs(massa):.0e}")
    simpan[pe] = (r, z, v, c, s)

# 2) Seberapa cepat profilnya menjadi Gauss
r, z, v, c, s = simpan[50.0]
print("Pe = 50: rata-rata penampang dibandingkan dengan Gauss")
for ti, ci, si in zip(t, c, s):
    m = ragam(ci, z)[0]
    g = np.exp(-(z - m)**2 / (2 * si)) / np.sqrt(2 * np.pi * si)
    ci = ci / (ci.sum() * (z[1] - z[0]))
    print(f"  t = {ti:4.2f}: ragam {si:7.2f}, selisih maksimum / puncak "
          f"{np.abs(ci - g).max() / g.max():.3f}")

fig, axs = plt.subplots(4, 1, figsize=(4.843, 3.6), sharex=True,
                        height_ratios=[1, 1, 1, 1.7])
for ax, i in zip(axs, (0, 1, 3)):
    pc = ax.pcolormesh(z, np.r_[-r[::-1], r],
                       np.r_[v[i][::-1], v[i]] / v[i].max(),
                       cmap="magma_r", vmin=0, vmax=1,
                       shading="gouraud", rasterized=True)
    ax.set(ylabel="$r$", yticks=[-1, 0, 1])
    ax.text(0.985, 0.75, f"$t={t[i]:g}$", transform=ax.transAxes,
            ha="right")
for i, w in ((0, "C0"), (1, "C2"), (3, "C3")):
    m = ragam(c[i], z)[0]
    g = np.exp(-(z - m)**2 / (2 * s[i])) / np.sqrt(2 * np.pi * s[i])
    axs[3].plot(z, c[i] / (c[i].sum() * (z[1] - z[0])), "-", color=w,
                label=f"$t={t[i]:g}$")
    axs[3].plot(z, g, "k:", lw=0.8)
axs[3].set(xlabel="$z$", ylabel="rata-rata", xlim=(z[0], z[-1]),
           ylim=(0, None))
axs[3].legend(loc="upper right")
fig.savefig("../gambar/bab22_dispersi.pdf")
