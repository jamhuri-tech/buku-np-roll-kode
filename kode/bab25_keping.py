import numpy as np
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

def nolkan(bc):
    """bc yang sama dengan semua data batas nol."""
    return tuple(None if s is None else
                 (s[0], (s[1][0], 0.0) if s[0] == "R" else 0.0)
                 for s in bc)

def matriks_1d(N, h, kiri, kanan):
    """Matriks turunan kedua satu sumbu, data batas nol (N >= 3)."""
    I = np.eye(N)
    T = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    for tepi, lawan, sisi in ((0, -1, kiri), (-1, 0, kanan)):
        if sisi is not None:
            T[tepi, lawan] = 0.0
            T[tepi, tepi] += hantu(1.0, sisi, h)
    return T / h**2

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def kali(V, u, axis):
    """Kalikan matriks V dengan array u sepanjang satu sumbu."""
    return np.moveaxis(np.tensordot(V, u, axes=(1, axis)), 0, axis)

def mode_3d(shape, h, bc):
    """Nilai eigen lap3 (array 3D) dan vektor eigen tiap sumbu."""
    bc = nolkan(bc)
    lam, V = zip(*[np.linalg.eigh(matriks_1d(shape[a], h[a],
                                             *bc[2 * a:2 * a + 2]))
                   for a in range(3)])
    return lam[0][:, None, None] + lam[1][:, None] + lam[2], V

def terapkan(g, u, V):
    """g(A) u, dengan g array nilai fungsi pada nilai eigen."""
    for a in range(3):
        u = kali(V[a].T, u, a)
    u = g * u
    for a in range(3):
        u = kali(V[a], u, a)
    return u

def tutup(x, h, a, b):
    """Bagian setiap sel yang tertutup selang a < x < b."""
    return np.clip(np.minimum(x + h / 2, b)
                   - np.maximum(x - h / 2, a), 0, h) / h

def masalah(n, L, keping, p, beta, terdekat=False):
    """Grid, bc, dan mode; keping = ((a, b), (c, d)) di sisi z = 0."""
    sumbu, h = zip(*[grid_sel(n[a], 0, L[a]) for a in range(3)])
    muka = [tutup(sumbu[a], h[a], *keping[a]) for a in range(2)]
    if terdekat:                              # sel penuh atau kosong
        muka = [np.round(m) for m in muka]
    data = p * np.outer(*muka)                # u_n di sisi z = 0
    bc = (("N", 0.0),) * 4 + (("N", data), ("R", (beta, 0.0)))
    return sumbu, h, bc, *mode_3d(n, h, bc)

def deret(x, y, z, L, keping, p, beta, n=400):
    """Suhu tunak eksak: deret kosinus ganda di x dan y."""
    kx, ky = [np.arange(n) * np.pi / L[a] for a in range(2)]
    c = []
    for k, (a, b), l in zip((kx, ky), keping, L):
        w = np.empty(n)
        w[0] = (b - a) / l
        w[1:] = 2 * (np.sin(k[1:] * b) - np.sin(k[1:] * a)) \
            / (k[1:] * l)
        c.append(w)
    g = np.hypot(kx[:, None], ky)
    g[0, 0] = 1.0                             # diisi terpisah
    r, s = beta / g, L[2] - z
    A = np.exp(-g * z) * ((1 + np.exp(-2 * g * s))
                          + r * (1 - np.exp(-2 * g * s)))
    A /= g * ((1 - np.exp(-2 * g * L[2]))
              + r * (1 + np.exp(-2 * g * L[2])))
    A[0, 0] = 1 / beta + s
    A *= p * np.outer(*c)
    return np.cos(np.outer(x, kx)) @ A @ np.cos(np.outer(ky, y))

# 1) Pelat aluminium 8 x 6 x 1 cm, keping 2 x 1.5 cm, daya 20 W
L, keping = (8.0, 6.0, 1.0), ((2.0, 4.0), (1.5, 3.0))
k, D, beta, daya = 2.0, 0.84, 0.025, 20.0     # W/(cm K), cm^2/s, 1/cm
p = daya / (2.0 * 1.5) / k                    # K/cm
print("  sel/cm       titik   galat maks   orde   galat di atas   orde")
lama = None
for m in (4, 8, 16, 32):
    n = (8 * m, 6 * m, m)
    (x, y, z), h, bc, lam, V = masalah(n, L, keping, p, beta)
    u = terapkan(-1 / lam, lap3(np.zeros(n), h, bc), V)
    beda = [np.abs(u[:, :, j] - deret(x, y, z[j], L, keping, p, beta))
            for j in (0, -1)]
    e = [q.max() for q in beda]
    o = ["    "] * 2 if lama is None else \
        [f"{np.log2(a / b):4.2f}" for a, b in zip(lama, e)]
    print(f"{m:8d}   {np.prod(n):9d}   {e[0]:.3e}   {o[0]}   "
          f"{e[1]:.3e}      {o[1]}")
    lama = e
i, j = np.unravel_index(beda[0].argmax(), beda[0].shape)
print(f"letak galat maks: x = {x[i]:.3f}, y = {y[j]:.3f}")

# 2) Neraca daya dan suhu rata-rata per bidang
atas = u[:, :, -1]
qk = k * (atas - hantu(atas, bc[5], h[2])) / h[2]
print(f"daya keluar di sisi atas: {qk.sum() * h[0] * h[1]:.9f} W")
rata = u.mean(axis=(0, 1))
teori = p * 2.0 * 1.5 / (L[0] * L[1]) * (1 / beta + L[2] - z)
print(f"rata-rata per bidang vs rumus 1D: "
      f"{np.abs(rata - teori).max():.0e} K")
bawah = deret(np.array([3.0]), np.array([2.25]), 0.0, L, keping, p,
              beta, 3000)[0, 0]
print(f"suhu di tengah keping {bawah:.3f} K, rata-rata sisi bawah "
      f"{teori[0] + (teori[0] - teori[1]) / 2:.3f} K")

# 3) Tepi keping yang tidak jatuh di tepi sel
geser = ((2.3, 4.3), (1.7, 3.2))
print("keping digeser: galat maks di sisi atas")
for nama, dekat in (("sel terdekat", True), ("bagian sel", False)):
    e = []
    for m in (4, 8, 16, 32):
        n = (8 * m, 6 * m, m)
        (x, y, z), h, bc, lam, V = masalah(n, L, geser, p, beta, dekat)
        w = terapkan(-1 / lam, lap3(np.zeros(n), h, bc), V)[:, :, -1]
        e.append(np.abs(w - deret(x, y, z[-1], L, geser, p, beta)
                        ).max())
    print(f"  {nama:12s} ", "  ".join(f"{v:.2e}" for v in e))

# 4) Pemanasan dari dingin: u = (exp(D A t) - I) A^{-1} b
n = (64, 48, 8)
(x, y, z), h, bc, lam, V = masalah(n, L, keping, p, beta)
b = lap3(np.zeros(n), h, bc)
i, j = 24, 18                                 # sel di atas keping
waktu = np.array([0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000])
riwayat = []
print("    t (s)   di keping   rata-rata   tergumpal")
for t in waktu:
    u = terapkan(np.expm1(D * lam * t) / lam, b, V)
    riwayat.append((u[i, j, 0], u[0, -1, 0], u.mean()))
    kira = p * 3 / 48 / beta * -np.expm1(-D * beta * t / L[2])
    print(f"{t:8.1f}   {riwayat[-1][0]:8.4f}   {riwayat[-1][2]:9.4f}"
          f"   {kira:9.4f}")

fig, ax = plt.subplots(1, 3, figsize=(4.843, 2.0),
                       width_ratios=(1.25, 1.25, 1))
for a, w, judul in ((ax[0], u[:, :, 0], "dekat sisi bawah"),
                    (ax[1], u[:, :, -1], "dekat sisi atas")):
    c = a.contourf(x, y, w.T, cmap="inferno",
                   levels=np.arange(7, 12.1, 0.5))
    a.plot([2, 4, 4, 2, 2], [1.5, 1.5, 3, 3, 1.5], "c-", lw=0.7)
    a.set(aspect="equal", xlabel="$x$ (cm)", title=judul)
ax[0].set_ylabel("$y$ (cm)")
fig.colorbar(c, ax=list(ax[:2]), orientation="horizontal",
             label="$u$ (K)", shrink=0.8)
ax[2].semilogx(waktu, np.array(riwayat), "o-", ms=2)
ax[2].legend(["keping", "pojok", "rata-rata"], loc="upper left")
ax[2].set(xlabel="$t$ (s)", title="$u$ (K)", ylim=(-1, 26))
fig.savefig("../gambar/bab25_keping.pdf")
