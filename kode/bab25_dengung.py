import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import fsolve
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

def lap3(u, h, bc):
    """Laplacian 7 titik; bc = (x-, x+, y-, y+, z-, z+).

    None: entri np.roll dibiarkan (periodik). Data batas: bilangan
    atau array 2D seukuran sisinya.
    """
    d = np.zeros_like(u)
    for axis in range(3):
        um, up = np.roll(u, 1, axis=axis), np.roll(u, -1, axis=axis)
        w = np.moveaxis(u, axis, 0)
        if bc[2 * axis] is not None:
            np.moveaxis(um, axis, 0)[0] = hantu(
                w[0], bc[2 * axis], h[axis])
        if bc[2 * axis + 1] is not None:
            np.moveaxis(up, axis, 0)[-1] = hantu(
                w[-1], bc[2 * axis + 1], h[axis])
        d += (um - 2 * u + up) / h[axis]**2
    return d

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def dinding(v, axis, sisi):
    """v di dinding, diekstrapolasi dari dua lapis sel terdekat."""
    w = np.moveaxis(v, axis, 0)
    return 1.5 * w[-sisi] - 0.5 * w[1 - 3 * sisi]

def lapis(v, axis, sisi):
    """v di lapis sel yang menempel dinding (orde 1)."""
    return np.moveaxis(v, axis, 0)[-sisi]

def f(t, y, shape, h, c, xi, tepi):
    """p_t = v, v_t = c^2 lap p, p_n = -(xi/c) p_t di dinding.

    xi: enam admitansi. Entri terakhir y: energi yang diserap.
    """
    p, v = y[:-1].reshape((2,) + shape)
    bc, serap = [], 0.0
    for a in range(6):
        pn = -xi[a] / c * tepi(v, a // 2, a % 2)
        bc.append(("N", pn))
        serap -= c**2 * (pn * lapis(v, a // 2, a % 2)).sum() * h**2
    return np.concatenate([v.ravel(), c**2 * lap3(p, (h,) * 3,
                                                  bc).ravel(), [serap]])

def energi(p, v, h, c):
    """Energi diskret; selisih hanya antarsel di dalam ruangan."""
    e = (v**2).sum()
    for a in range(3):
        e += c**2 * (np.diff(p, axis=a)**2).sum() / h**2
    return e * h**3 / 2

def grid(h, L):
    """Bentuk array dan koordinat ketiga sumbu."""
    n = tuple(round(l / h) for l in L)
    return n, [grid_sel(n[a], 0, L[a])[0] for a in range(3)]

# 1) Satu mode teredam dengan solusi eksak (c = 1, balok kecil)
L, xi = (1.0, 0.8, 0.6), 0.3

def sisa(z):
    """k tan(k L / 2) = i omega xi di ketiga sumbu, c = 1."""
    k = z[:3] + 1j * z[3:]
    w = np.sqrt((k**2).sum())
    r = k * np.sin(k * L / 2) - 1j * w * xi * np.cos(k * L / 2)
    return np.concatenate([r.real, r.imag])

z = np.array([2 * np.pi, 1.0, 1.0, 0.1, 0.3, 0.3])
z = fsolve(sisa, z, xtol=1e-13)
kap = z[:3] + 1j * z[3:]
om = np.sqrt((kap**2).sum())
print(f"omega = {om.real:.6f} + {om.imag:.6f} i, sisa "
      f"{np.abs(sisa(z)).max():.0e}")
print("galat maks p pada t = 2")
print("   h        satu lapis   orde   ekstrapolasi   orde")
lama = None
for h in (0.1, 0.05, 0.025):
    n, s = grid(h, L)
    X = [np.cos(k * (q - l / 2)) for k, q, l in zip(kap, s, L)]
    e = X[0][:, None, None] * X[1][:, None] * X[2]
    y0 = np.concatenate([e.real.ravel(), (1j * om * e).real.ravel(),
                         [0.0]])
    galat = []
    for tepi in (lapis, dinding):
        sol = solve_ivp(f, (0, 2), y0, method="DOP853", t_eval=[2.0],
                        rtol=1e-8, atol=1e-10,
                        args=(n, h, 1.0, (xi,) * 6, tepi))
        p = sol.y[:e.size, 0]
        galat.append(np.abs(p - (e * np.exp(2j * om)).real.ravel()
                            ).max())
    o = ["    "] * 2 if lama is None else \
        [f"{np.log2(a / b):4.2f}" for a, b in zip(lama, galat)]
    print(f"{h:6.3f}    {galat[0]:.3e}    {o[0]}   {galat[1]:.3e}"
          f"      {o[1]}")
    lama = galat

# 2) Waktu dengung ruangan 5 x 4 x 3 m
def alfa(xi):
    """Koefisien serap rata-rata semua arah datang."""
    g = lambda th: 4 * xi * np.cos(th) / (np.cos(th) + xi)**2 \
        * np.sin(2 * th)
    return quad(g, 0, np.pi / 2)[0]

L, c, w, h = (5.0, 4.0, 3.0), 343.0, 0.25, 0.125
luas = np.array([12.0, 12.0, 15.0, 15.0, 20.0, 20.0])
kasus = {"merata": np.full(6, 0.05),
         "lantai": np.array([0.0, 0.0, 0.0, 0.0, 0.31, 0.0])}
n, s = grid(h, L)
r2 = ((s[0] - 1.5)[:, None, None]**2 + (s[1] - 1.2)[:, None]**2
      + (s[2] - 1.0)**2)
p0 = np.exp(-r2 / (2 * w**2))
y0 = np.concatenate([p0.ravel(), np.zeros(p0.size + 1)])
waktu = np.linspace(0, 0.4, 81)
kurva = {}
print("kasus    serapan   Sabine    Eyring    T awal    T akhir   "
      "neraca   nfev")
for nama, xi in kasus.items():
    serapan = sum(a * alfa(q) for a, q in zip(luas, xi))
    sabine = 24 * np.log(10) / c * np.prod(L) / serapan
    rata = serapan / luas.sum()
    eyring = -sabine * rata / np.log(1 - rata)
    e, catat = [], []
    y, nfev = y0, 0
    for a, b in zip(waktu[:-1:20], waktu[20::20]):
        t = waktu[(waktu >= a - 1e-9) & (waktu <= b + 1e-9)]
        sol = solve_ivp(f, (a, b), y, method="DOP853", t_eval=t,
                        rtol=1e-6, atol=1e-6,
                        args=(n, h, c, xi, dinding))
        for q in sol.y.T[len(e) > 0:]:
            p, v = q[:-1].reshape((2,) + n)
            e.append(energi(p, v, h, c))
            catat.append(q[-1])
        y, nfev = sol.y[:, -1].copy(), nfev + sol.nfev
    e = np.array(e) / e[0]
    neraca = np.abs(e + np.array(catat) / energi(p0, 0 * p0, h, c)
                    - 1).max()
    kurva[nama] = 10 * np.log10(e), sabine, eyring
    T = []
    for pilih in (waktu <= 0.1, waktu >= 0.3):
        miring = np.polyfit(waktu[pilih], kurva[nama][0][pilih], 1)[0]
        T.append(-60 / miring)
    print(f"{nama:8s}  {serapan:5.2f}   {sabine:.3f} s   "
          f"{eyring:.3f} s   {T[0]:.3f} s   {T[1]:.3f} s   "
          f"{neraca:.0e}   {nfev}")

fig, ax = plt.subplots(1, 2, figsize=(4.843, 2.2), sharey=True)
for a, (nama, (db, sabine, eyring)) in zip(ax, kurva.items()):
    a.plot(waktu, db, label="simulasi")
    a.plot(waktu, -60 * waktu / sabine, "k:", label="Sabine")
    a.plot(waktu, -60 * waktu / eyring, "C3--", lw=0.7, label="Eyring")
    a.set(xlabel="$t$ (s)", title=nama, xlim=(0, 0.4), ylim=(-60, 0))
    a.legend()
ax[0].set_ylabel("energi (dB)")
fig.savefig("../gambar/bab25_dengung.pdf")
