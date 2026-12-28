import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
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

def siapkan(N, Nz, L):
    """Grid berselang: v di tengah sel r, psi dan zeta di sisi sel."""
    r, dr = grid_sel(N, 1, 2)
    dz = L / Nz
    s = 1 + np.arange(N + 1) * dr                  # termasuk dinding
    p = s[1:-1]
    lam, V = eigh_tridiagonal(-2 / dr**2 - 1 / p**2, r[1:-1]
                              / np.sqrt(p[1:] * p[:-1]) / dr**2)
    k2 = (2 / dz * np.sin(np.pi * np.arange(Nz // 2 + 1) / Nz))**2
    akar = np.sqrt(p)[:, None]
    alat = V.T * akar.T, V / akar, lam[:, None] - k2
    return r[:, None], s[:, None], dr, dz, alat

def cari_psi(zeta, alat):
    """lap psi - psi / r^2 = -zeta di sisi dalam; psi = 0 di dinding."""
    maju, balik, simbol = alat
    c = maju @ np.fft.rfft(-zeta, axis=1)
    psi = np.fft.irfft(balik @ (c / simbol), zeta.shape[1], axis=1)
    return np.pad(psi, ((1, 1), (0, 0)))

def dz2(u, dz):
    """Beda sentral periodik ke arah z."""
    return (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dz)

def d2z(u, dz):
    """Turunan kedua periodik ke arah z."""
    return (np.roll(u, 1, axis=1) - 2 * u
            + np.roll(u, -1, axis=1)) / dz**2

def rerata(u):
    """Rata-rata dua baris r yang bersebelahan."""
    return (u[1:] + u[:-1]) / 2

def momen(v, r, s, dr):
    """r^3 (v / r)_r di sisi sel; v = 1 di r = 1 dan v = 0 di r = 2."""
    om = v / r
    dalam = hantu(om[0], ("D", 1.0), dr)
    luar = hantu(om[-1], ("D", 0.0), dr)
    return s**3 * np.diff(np.vstack([dalam, om, luar]), axis=0) / dr

def f(t, y, N, r, s, dr, dz, nu, alat):
    """Navier-Stokes simetri aksial untuk v dan zeta."""
    y = y.reshape(2 * N - 1, -1)
    v, zeta = y[:N], y[N:]
    psi = cari_psi(zeta, alat)
    u, w = -dz2(psi, dz), np.diff(s * psi, axis=0) / (r * dr)
    q = nu * momen(v, r, s, dr)
    q[1:-1] -= (s**2 * u)[1:-1] * rerata(v)
    vt = np.diff(q, axis=0) / (r**2 * dr) + nu * d2z(v, dz) \
        - dz2(w * v, dz)
    dalam = -(8 * psi[1] - psi[2]) / (2 * dr**2)
    luar = -(8 * psi[-2] - psi[-3]) / (2 * dr**2)
    penuh, p = np.vstack([dalam, zeta, luar]), s[1:-1]
    q = nu * r * np.diff(penuh, axis=0) / dr
    a = rerata(s * u) * rerata(penuh / s)
    zt = np.diff(q, axis=0) / (p * dr) \
        + nu * (d2z(zeta, dz) - zeta / p**2) \
        - np.diff(a, axis=0) / dr - dz2(rerata(w) * zeta, dz) \
        + dz2(rerata(v)**2, dz) / p
    return np.concatenate([vt.ravel(), zt.ravel()])

def jalan(N, re, t, L, bibit):
    """Mulai dari aliran Couette ditambah gangguan kecil di v."""
    r, s, dr, dz, alat = siapkan(N, 2 * N, L)
    z = np.arange(2 * N) * dz
    v = (4 / r - r) / 3 + bibit * np.sin(np.pi * (r - 1)) \
        * np.cos(2 * np.pi * z / L)
    y0 = np.r_[v.ravel(), np.zeros((N - 1) * 2 * N)]
    sol = solve_ivp(f, (0, t[-1]), y0, method="RK45", t_eval=t,
                    rtol=1e-6, atol=1e-6 * bibit,
                    args=(N, r, s, dr, dz, 1 / re, alat))
    return r, s, dr, z, alat, sol.y.T.reshape(-1, 2 * N - 1, 2 * N)

# 1) Bilangan Reynolds kritis dari Jacobian satu mode
def laju_tumbuh(N, re, L):
    """Laju tumbuh terbesar gangguan cos kz (v) dan sin kz (zeta)."""
    r, s, dr, dz, alat = siapkan(N, 2 * N, L)
    z, n, h = np.arange(2 * N) * dz, 2 * N - 1, 1e-5
    c, d = np.cos(2 * np.pi * z / L), np.sin(2 * np.pi * z / L)
    dasar = np.zeros((n, 2 * N))
    dasar[:N] = (4 / r - r) / 3
    J, args = np.zeros((n, n)), (N, r, s, dr, dz, 1 / re, alat)
    for j in range(n):
        e = np.zeros((n, 2 * N))
        e[j] = h * (c if j < N else d)
        df = (f(0, dasar + e, *args) - f(0, dasar - e, *args)) / (2 * h)
        df = df.reshape(n, -1) / N
        J[:, j] = np.r_[df[:N] @ c, df[N:] @ d]
    return np.linalg.eigvals(J).real.max()

print("Re kritis, panjang gelombang 2 pi / 3.162 (acuan 68.19)")
print("   N    laju di Re = 66   laju di Re = 70   Re kritis   selisih"
      "   orde")
lama, L_k = None, 2 * np.pi / 3.162
for N in (8, 16, 32, 64):
    a, b = [laju_tumbuh(N, re, L_k) for re in (66, 70)]
    kritis = brentq(lambda re: laju_tumbuh(N, re, L_k), 66, 71,
                    xtol=1e-4)
    e = kritis - 68.19
    o = "  - " if lama is None else f"{np.log2(lama / e):.2f}"
    lama = e
    print(f"  {N:3d}      {a:9.6f}         {b:9.6f}       {kritis:.3f}"
          f"      {e:.3f}   {o}")

# 2) Vorteks jenuh dan momen gaya pada kedua silinder
print("keadaan jenuh, L = 2: momen gaya dibagi momen Couette")
print("    Re    N   silinder dalam   silinder luar   |zeta| maks")
simpan = {}
for re, N, t_akhir in ((60, 16, 200), (70, 16, 600), (72, 16, 400),
                       (74, 16, 300), (100, 16, 200), (150, 16, 200),
                       (150, 24, 200)):
    r, s, dr, z, alat, y = jalan(N, re, np.array([t_akhir]), 2.0, 0.05)
    v, zeta = y[0][:N], y[0][N:]
    g = -momen(v, r, s, dr).mean(axis=1) * 3 / 8
    simpan[re] = (r[:, 0], s[:, 0], z, v, cari_psi(zeta, alat))
    print(f"  {re:4d}  {N:3d}      {g[0]:.6f}         {g[-1]:.6f}"
          f"        {np.abs(zeta).max():.4f}")

fig, axs = plt.subplots(1, 4, figsize=(4.843, 2.9), sharey=True)
for ax, re in zip(axs[:3], (60, 74, 150)):
    r, s, z, v, psi = simpan[re]
    zz, ulang = np.r_[z, z + 2, 4.0], lambda u: np.c_[u, u, u[:, :1]]
    pc = ax.pcolormesh(r, zz, ulang(v).T, cmap="viridis", vmin=0,
                       vmax=1, shading="gouraud", rasterized=True)
    b = np.abs(s[:, None] * psi).max()
    if b > 1e-3:
        ax.contour(s, zz, ulang(s[:, None] * psi).T,
                   b * np.array([-0.8, -0.5, -0.2, 0.2, 0.5, 0.8]),
                   colors="w", linewidths=0.6)
    ax.set(xlabel="$r$", title=rf"$\mathrm{{Re}}={re}$", xlim=(1, 2),
           ylim=(0, 4), xticks=[1, 1.5, 2], aspect="equal")
    ax.set_xticklabels(["1", "1.5", "2"])
axs[0].set_ylabel("$z$")
fig.colorbar(pc, ax=axs[:3], orientation="horizontal", label="$v$",
             shrink=0.7)
r, s, z, v, psi = simpan[150]
ax = axs[3]
ax.axis("off")
ax = ax.inset_axes([0.25, 0.0, 0.85, 1.0])
ax.plot(r, v.mean(axis=1), "C3-", label="150")
ax.plot(r, (4 / r - r) / 3, "k--", label="Couette")
ax.set(xlabel="$r$", title="rata-rata $v$", xlim=(1, 2), ylim=(0, 1),
       xticks=[1, 1.5, 2])
ax.set_xticklabels(["1", "1.5", "2"])
ax.legend(loc="upper right", handlelength=1.2)
fig.savefig("../gambar/bab22_vorteks.pdf")
