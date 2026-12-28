import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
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

def pulsa(r, t, c, w):
    """Pulsa Gauss selebar w dari titik asal, tanpa dinding."""
    g = lambda s: s * np.exp(-s**2 / (2 * w**2))
    r = np.maximum(r, 1e-6)
    return (g(r - c * t) + g(r + c * t)) / (2 * r)

def bayangan(sumbu, x0, L, t, c, w, m=1):
    """Jumlah pulsa dari sumber dan bayangannya di dinding keras."""
    letak = [[s * q + 2 * j * l for j in range(-m, m + 1)
              for s in (1, -1)] for q, l in zip(x0, L)]
    p = np.zeros([q.size for q in sumbu])
    for a in letak[0]:
        for b in letak[1]:
            for d in letak[2]:
                r = np.sqrt((sumbu[0] - a)[:, None, None]**2
                            + (sumbu[1] - b)[:, None]**2
                            + (sumbu[2] - d)**2)
                if r.min() < c * np.max(t) + 7 * w:
                    p = p + pulsa(r, t, c, w)
    return p

def siapkan(h):
    """Ruangan 5 x 4 x 3 m dengan langkah h dan modenya."""
    n = tuple(round(l / h) for l in L)
    sumbu = [grid_sel(n[a], 0, L[a])[0] for a in range(3)]
    lam, V = mode_3d(n, (h,) * 3, bc)
    return sumbu, np.sqrt(np.maximum(-lam, 0.0)), V

def f(t, y, shape, h, bc, c):
    """p_t = v, v_t = c^2 lap p."""
    p, v = y.reshape((2,) + shape)
    return np.concatenate([v.ravel(), c**2 * lap3(p, h, bc).ravel()])

def energi(p, v, h, c):
    """Energi diskret; selisih hanya antarsel di dalam ruangan."""
    e = (v**2).sum()
    for a in range(3):
        e += c**2 * (np.diff(p, axis=a)**2).sum() / h**2
    return e * h**3 / 2

# 1) Pulsa di ruangan berdinding keras, dibandingkan bayangan
L, c, w = (5.0, 4.0, 3.0), 343.0, 0.25        # m, m/s, m
bc, x0 = (("N", 0.0),) * 6, (1.5, 1.2, 1.0)
print("galat rms terhadap bayangan (t dalam ms)")
print("   h (m)    titik     t = 2      t = 6      t = 12")
lama = None
for h in (0.2, 0.1, 0.05):
    sumbu, kap, V = siapkan(h)
    p0 = bayangan(sumbu, x0, L, 0.0, c, w)
    e = [np.sqrt(((terapkan(np.cos(c * kap * t), p0, V)
                   - bayangan(sumbu, x0, L, t, c, w))**2).mean())
         for t in (0.002, 0.006, 0.012)]
    print(f"   {h:.2f}   {p0.size:7d}   ",
          "  ".join(f"{q:.2e} " for q in e))
    if lama is not None:
        orde = np.log2(np.array(lama) / e)
    lama = e
print("orde terakhir       ", "  ".join(f"{q:8.2f} " for q in orde))

# 2) DOP853 pada sistem PDB yang sama, dan energinya
h = 0.2
sumbu, kap, V = siapkan(h)
p0 = bayangan(sumbu, x0, L, 0.0, c, w)
arg = (p0.shape, (h,) * 3, bc, c)
y0 = np.concatenate([p0.ravel(), np.zeros(p0.size)])
sol = solve_ivp(f, (0, 0.05), y0, method="DOP853", t_eval=[0.0, 0.05],
                rtol=1e-8, atol=1e-6, args=arg)
p, v = sol.y[:, 1].reshape((2,) + p0.shape)
beda = np.abs(p - terapkan(np.cos(c * kap * 0.05), p0, V)).max()
e0, e1 = energi(p0, 0 * p0, h, c), energi(p, v, h, c)
print(f"DOP853 vs mode {beda:.0e}, energi berubah {abs(e1/e0 - 1):.0e},"
      f" nfev {sol.nfev}")

# 3) Rekaman di satu titik: jumlah mode, tanpa langkah waktu
def rekam(p0, kap, V, i, waktu):
    """p(t) di sel i untuk semua waktu."""
    a = p0
    for s in range(3):
        a = kali(V[s].T, a, s)
    a = a * V[0][i[0]][:, None, None] * V[1][i[1]][:, None] * V[2][i[2]]
    besar = np.abs(a) > 1e-9 * np.abs(a).max()
    return np.array([a[besar] @ np.cos(c * kap[besar] * t)
                     for t in waktu])

h = 0.05
sumbu, kap, V = siapkan(h)
p0 = bayangan(sumbu, x0, L, 0.0, c, w)
i = (81, 63, 35)
mik = [np.array([sumbu[a][i[a]]]) for a in range(3)]
waktu = np.arange(0, 0.02, 1e-4)
p = rekam(p0, kap, V, i, waktu)
q = np.array([bayangan(mik, x0, L, t, c, w)[0, 0, 0] for t in waktu])
r = np.sqrt(sum((m[0] - s)**2 for m, s in zip(mik, x0)))
print(f"jarak sumber ke mikrofon {r:.3f} m, tiba pada "
      f"{1e3 * r / c:.2f} ms")
print(f"rekaman vs bayangan: galat maks {np.abs(p - q).max():.1e}, "
      f"puncak {q.max():.4f}")

# 4) Nada ruangan: puncak spektrum dan rumus
panjang, dt = 4.0, 5e-4
tt = np.arange(0, panjang, dt)
s = rekam(p0, kap, V, i, tt) * np.hanning(tt.size)
spek = np.abs(np.fft.rfft(s, 8 * s.size))
frek = np.fft.rfftfreq(8 * s.size, dt)
puncak = find_peaks(spek, height=0.01 * spek.max())[0]
m = np.array(np.meshgrid(*[np.arange(6)] * 3, indexing="ij"))
fr = c / 2 * np.sqrt(sum((m[a] / L[a])**2 for a in range(3)))
fh = c / (np.pi * h) * np.sqrt(sum(
    np.sin(m[a] * np.pi * h / (2 * L[a]))**2 for a in range(3)))
urut = np.argsort(fr, axis=None)[1:]
print("mode        rumus (Hz)   diskret    puncak spektrum")
for j in urut[:9]:
    lmn = tuple(int(b) for b in np.unravel_index(j, fr.shape))
    dekat = frek[puncak][np.abs(frek[puncak] - fh[lmn]).argmin()]
    print(f"{lmn!s}   {fr[lmn]:8.3f}   {fh[lmn]:8.3f}   {dekat:8.3f}")
x = 100 / c
suku = 4 * np.pi / 3 * 60 * x**3, np.pi / 4 * 94 * x**2, 48 / 8 * x
print(f"mode di bawah 100 Hz: {(fr < 100).sum() - 1}, taksiran "
      + " + ".join(f"{q:.1f}" for q in suku) + f" = {sum(suku):.1f}")

# 5) Gambar
fig = plt.figure(figsize=(4.843, 3.6))
atas, bawah = fig.subfigures(2, 1)
ax = atas.subplots(1, 3, sharey=True)
for a, t in zip(ax, (0.002, 0.005, 0.009)):
    p2 = terapkan(np.cos(c * kap * t), p0, V)[:, :, 20]
    a.pcolormesh(sumbu[0], sumbu[1], p2.T, cmap="RdBu_r", vmin=-0.1,
                 vmax=0.1, rasterized=True)
    a.plot(mik[0], mik[1], "k+", ms=5)
    a.set(aspect="equal", title=f"$t={1e3 * t:.0f}$ ms",
          xlabel="$x$ (m)")
ax[0].set_ylabel("$y$ (m)")
a, b = bawah.subplots(1, 2)
a.plot(1e3 * waktu, p, label="mode")
a.plot(1e3 * waktu[::4], q[::4], "k.", ms=2, label="bayangan")
a.set(xlabel="$t$ (ms)", title="$p$ di mikrofon", xlim=(0, 20))
a.legend()
b.semilogy(frek, spek / spek.max(), lw=0.7)
b.plot(fr.ravel()[urut[:24]], np.full(24, 2.0), "r|", ms=4)
b.set(xlim=(20, 100), ylim=(1e-4, 4), xlabel="frekuensi (Hz)",
      title="spektrum dan rumus mode")
fig.savefig("../gambar/bab25_ruang.pdf")
