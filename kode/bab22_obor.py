import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import jnp_zeros, jv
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

def saring(u, lebih=1):
    """Buang mode sudut m > i + lebih; u (N, Nt) atau (N, Nt, Nz)."""
    c = np.fft.rfft(u, axis=1)
    i, m = np.indices(c.shape[:2])
    c[m > i + lebih] = 0.0
    return np.fft.irfft(c, u.shape[1], axis=1)

def grid(N, L):
    """N sel radial, 2N sudut, 2N sel aksial."""
    r, dr = grid_sel(N, 0, 1)
    z, dz = grid_sel(2 * N, 0, L)
    return r, dr, np.arange(2 * N) * np.pi / N, z, dz

def f_obor(t, y, shape, r, dr, th, z, dz, omega, q0):
    """u_t = lap u; flux obor di r = 1 berputar dengan laju omega."""
    sudut = np.exp((np.cos(th - omega * t) - 1) / 0.3**2)
    q = q0 * sudut[:, None] * np.exp(-(z - 1)**2 / (2 * 0.3**2))
    bc = (None, ("N", q), ("N", 0.0), ("N", 0.0))
    return saring(lap_silinder(y.reshape(shape), r, dr, dz, bc)).ravel()

# 1) Obor mengelilingi silinder pejal yang terisolasi
N, L, t_akhir = 24, 2.0, 0.5
r, dr, th, z, dz = grid(N, L)
shape = (N, 2 * N, 2 * N)
sudut = np.exp((np.cos(th) - 1) / 0.3**2)
aksial = np.exp(-(z - 1)**2 / (2 * 0.3**2))
q0 = 1 / (sudut.sum() * aksial.sum() * th[1] * dz)   # daya total 1
vol = r[:, None, None] * dr * th[1] * dz
t = np.linspace(0, t_akhir, 101)
simpan = {}
print("obor berputar, N = 24, sampai t = 0.5")
print("  omega   nfev   kalor / masukan - 1   suhu puncak   "
      "beda sekeliling")
for omega in (0.0, 4 * np.pi, 40 * np.pi):
    sol = solve_ivp(f_obor, (0, t_akhir), np.zeros(np.prod(shape)),
                    method="RK45", t_eval=t, rtol=1e-5, atol=1e-8,
                    args=(shape, r, dr, th, z, dz, omega, q0))
    v = sol.y.T.reshape(-1, *shape)
    muka = v[:, -1, :, N]
    simpan[omega] = v
    print(f"  {omega:6.2f}  {sol.nfev:5d}        "
          f"{abs(np.sum(vol * v[-1]) / t_akhir - 1):.0e}             "
          f"{v[-1].max():.4f}        {np.ptp(muka[-1]):.4f}")
print(f"  suhu rata-rata akhir {t_akhir / (np.pi * L):.4f}")

# 2) Gelombang bunyi di tabung tertutup
def f_bunyi(t, y, shape, r, dr, dz, saringan):
    """u_tt = lap u dengan dinding keras di semua sisi."""
    u, v = y.reshape(2, *shape)
    keras = ("N", 0.0)
    d = lap_silinder(u, r, dr, dz, (None, keras, keras, keras))
    return np.r_[v.ravel(), (saring(d) if saringan else d).ravel()]

m, al = 1, jnp_zeros(1, 1)[0]
om = np.hypot(al, np.pi / L)
print("mode bunyi (1, 1, 1): omega =", f"{om:.5f}")
print("   N    galat t = 2   orde   nfev tersaring   nfev penuh")
lama = None
for N in (8, 16, 32):
    r, dr, th, z, dz = grid(N, L)
    p = (jv(m, al * r)[:, None, None] * np.cos(m * th)[:, None]
         * np.cos(np.pi * z / L))
    nfev = []
    for saringan in (True, False):
        if N == 32 and not saringan:
            nfev.append("-")
            continue
        sol = solve_ivp(f_bunyi, (0, 2.0), np.r_[p.ravel(),
                                                 0 * p.ravel()],
                        method="DOP853", t_eval=[2.0], rtol=1e-6,
                        atol=1e-8,
                        args=(p.shape, r, dr, dz, saringan))
        nfev.append(sol.nfev)
        if saringan:
            u = sol.y[:p.size, 0].reshape(p.shape)
            e = np.abs(u - p * np.cos(2 * om)).max()
    o = "  - " if lama is None else f"{np.log2(lama / e):.2f}"
    lama = e
    print(f"  {N:3d}   {e:.2e}      {o}      {nfev[0]:5d}          "
          f"{nfev[1]:>5}")

N = 24
r, dr, th, z, dz = grid(N, L)
fig = plt.figure(figsize=(4.843, 3.5))
atas, bawah = fig.subfigures(2, 1, height_ratios=[1.1, 1])
a = atas.subplots(1, 3, sharey=True)
nama = dict(zip(simpan, (r"$\omega=0$", r"$\omega=4\pi$",
                         r"$\omega=40\pi$")))
for ax, omega in zip(a, simpan):
    u = simpan[omega][-1][-1]
    u = np.r_[np.roll(u, N, axis=0), u[N:N + 1]]      # -180 ... 180
    pc = ax.pcolormesh(np.linspace(-180, 180, 2 * N + 1), z, u.T,
                       cmap="magma", vmin=0, vmax=0.6,
                       shading="gouraud", rasterized=True)
    ax.set(xlabel=r"$\theta$ (derajat)", xticks=[-90, 0, 90],
           title=nama[omega])
a[0].set_ylabel("$z$")
atas.colorbar(pc, ax=a, label="$u$ di permukaan")
b = bawah.subplots(1, 2, width_ratios=[1, 1.9])
u = simpan[4 * np.pi][-1][:, :, N]
tt = np.append(th, 2 * np.pi)
r0 = np.append(0.0, r)[:, None]                  # tutup lubang pusat
u = np.vstack([np.full(2 * N, u[0].mean()), u])
pc = b[0].pcolormesh(r0 * np.cos(tt), r0 * np.sin(tt),
                     np.c_[u, u[:, 0]], cmap="magma", vmin=0, vmax=0.6,
                     shading="gouraud", rasterized=True)
b[0].set(aspect="equal", xlabel="$x$", ylabel="$y$",
         xticks=[-1, 0, 1], yticks=[-1, 0, 1])
for omega, w in zip(simpan, ("C3", "k", "C0")):
    b[1].plot(t, simpan[omega][:, -1, 0, N], "-", color=w,
              label=nama[omega])
b[1].set(xlabel="$t$", ylabel=r"$u$ di $\theta=0$", xlim=(0, 0.5),
         ylim=(0, None))
b[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
fig.savefig("../gambar/bab22_obor.pdf")
