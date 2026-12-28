import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.special import j0, j1, jn_zeros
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

def f(t, y, shape, r, dr, dz, bc, D, vektor):
    """u_t = D lap u; komponen vektor: u_t = D (lap u - u / r^2)."""
    u = y.reshape(shape)
    d = lap_silinder(u, r, dr, dz, bc)
    if vektor:
        d = d - u / r[:, None]**2
    return D * d.ravel()

def jalan(u0, t, r, dr, dz, bc, D, vektor=False):
    """Solusi pada waktu-waktu t, array (len(t), N, Nz)."""
    A = matriks_silinder(r, dr, 1, u0.shape[1], dz, bc)
    if vektor:
        A = A - sparse.diags(np.repeat(1 / r**2, u0.shape[1]))
    sol = solve_ivp(f, (0, t[-1]), u0.ravel(), method="BDF", t_eval=t,
                    jac=D * A, rtol=1e-8, atol=1e-10,
                    args=(u0.shape, r, dr, dz, bc, D, vektor))
    return sol.y.T.reshape(-1, *u0.shape)

# 1) Matriks, bobot volume, dan mode eksak
L, D = 2.5, 1.0
nol, tutup = ("D", 0.0), ("N", 0.0)
r, dr = grid_sel(12, 0, 1)
z, dz = grid_sel(20, 0, L)
bc = (None, ("R", (2.0, 0.0)), nol, tutup)
u = np.random.default_rng(1).standard_normal((12, 20))
A = matriks_silinder(r, dr, 1, 20, dz, bc)
W = sparse.diags(np.repeat(r, 20))
beda = A @ u.ravel() - lap_silinder(u, r, dr, dz, bc).ravel()
print(f"matriks vs np.roll: {np.abs(beda).max() * dr**2:.0e}")
print(f"simetri: |A - A^T| = {abs(A - A.T).max():.1f}, "
      f"|WA - (WA)^T| = {abs(W @ A - (W @ A).T).max():.0e}")
kasus = (("u = 0 di semua tepi", nol, j0, jn_zeros(0, 1)[0], np.sin),
         ("terisolasi", tutup, j0, jn_zeros(1, 1)[0], np.cos),
         ("putaran v, v = 0", nol, j1, jn_zeros(1, 1)[0], np.sin))
print("mode Bessel kali sinus, t = 0.05: galat maksimum (orde)")
print("                          N = 10      N = 20             "
      "N = 40")
for nama, sisi, bessel, al, g in kasus:
    e, kz = [], np.pi / L
    for N in (10, 20, 40):
        r, dr = grid_sel(N, 0, 1)
        z, dz = grid_sel(2 * N, 0, L)
        p = np.outer(bessel(al * r), g(kz * z))
        v = jalan(p, [0.05], r, dr, dz, (None, sisi, sisi, sisi), D,
                  bessel is j1)[0]
        e.append(np.abs(v - p * np.exp(-D * (al**2 + kz**2) * 0.05))
                 .max())
    print(f"  {nama:22s}  {e[0]:.2e}    {e[1]:.2e} "
          f"({np.log2(e[0] / e[1]):.2f})    {e[2]:.2e} "
          f"({np.log2(e[1] / e[2]):.2f})")

# 2) Kaleng di dalam uap: hasil kali silinder panjang dan pelat
def silinder(r, t, D):
    """Silinder tak hingga, u = 1 di awal dan u = 0 di r = 1."""
    a = jn_zeros(0, 60)
    return (2 * j0(np.outer(r, a)) / (a * j1(a))) @ np.exp(-D * a**2 * t)

def pelat(z, t, D, L):
    """Pelat 0 < z < L, u = 1 di awal dan u = 0 di kedua muka."""
    k = (2 * np.arange(60) + 1) * np.pi / L
    return (4 / (L * k) * np.sin(np.outer(z, k))) @ np.exp(-D * k**2 * t)

t = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
bc = (None, nol, nol, nol)
print("kaleng, u = 1 di awal: galat maksimum terhadap hasil kali "
      "deret")
print("   N    t = 0.02   t = 0.1    t = 0.5    u di pusat, t = 0.5")
for N in (10, 20, 40):
    r, dr = grid_sel(N, 0, 1)
    z, dz = grid_sel(2 * N, 0, L)
    v = jalan(np.ones((N, 2 * N)), t, r, dr, dz, bc, D)
    e = [np.abs(v[i] - np.outer(silinder(r, t[i], D),
                                pelat(z, t[i], D, L))).max()
         for i in (0, 2, 6)]
    print(f"  {N:3d}   " + "   ".join(f"{s:.2e}" for s in e)
          + f"   {v[-1][0, N]:.5f}")

# Tanpa deret: solusi diskret pun hasil kali dua masalah 1D
bc_r, bc_z = (None, nol, None, None), (None, tutup, nol, nol)
c = jalan(np.ones((N, 1)), t, r, dr, dz, bc_r, D)[:, :, 0]
p = jalan(np.ones((1, 2 * N)), t, 0.5 * np.ones(1), 1.0, dz, bc_z,
          D)[:, 0, :]
print("solusi diskret 2D vs hasil kali dua solusi diskret 1D: "
      f"{np.abs(v - c[:, :, None] * p[:, None, :]).max():.0e}")

tt = np.linspace(0.0, 1.0, 2001)[1:]
pusat_c = np.array([silinder(np.zeros(1), s, D)[0] for s in tt])
pusat_p = np.array([pelat(np.array([L / 2]), s, D, L)[0] for s in tt])
print("waktu sampai u = 0.1 di pusat (r^2/D):")
for nama, w in (("kaleng", pusat_c * pusat_p),
                ("silinder panjang", pusat_c)):
    print(f"  {nama:17s} {tt[np.argmax(w < 0.1)]:.3f}")
rata = np.average(v[-1].mean(axis=1), weights=r)
print(f"rata-rata suhu t = 0.5: berbobot r {rata:.5f}, "
      f"tanpa bobot {v[-1].mean():.5f}")

fig, axs = plt.subplots(1, 4, figsize=(4.843, 2.5),
                        width_ratios=[1, 1, 1, 1.75])
rr = np.r_[-r[::-1], r]
for ax, i in zip(axs, (0, 2, 4)):
    w = np.r_[v[i][::-1], v[i]]
    pc = ax.pcolormesh(rr, z, w.T, cmap="magma_r", vmin=0, vmax=1,
                       shading="gouraud", rasterized=True)
    ax.contour(rr, z, w.T, np.arange(0.2, 1, 0.2), colors="w",
               linewidths=0.5)
    ax.axvline(0, color="k", lw=0.4, ls="-.")
    ax.set(aspect="equal", title=f"$t={t[i]}$", xticks=[-1, 0, 1],
           xlabel="$r$", yticks=[0, 1, 2])
axs[0].set_ylabel("$z$")
fig.colorbar(pc, ax=axs[:3], orientation="horizontal", shrink=0.7,
             label="$u$")
axs[3].semilogy(tt, pusat_c * pusat_p, "k-", label="deret")
axs[3].semilogy(tt, pusat_c, "C0--", label="silinder panjang")
axs[3].semilogy(t, v[:, 0, N], "C3o", ms=3, label="$N=40$")
axs[3].set(xlabel="$t$", ylabel="$u$ di pusat", xlim=(0, 0.6),
           ylim=(0.003, 1.4))
axs[3].legend(loc="lower left")
fig.savefig("../gambar/bab22_pejal.pdf")
