import numpy as np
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

def akar(bi, n):
    """n akar positif pertama dari nu tan(nu) = bi."""
    g = lambda nu: nu * np.sin(nu) - bi * np.cos(nu)
    return np.array([brentq(g, m * np.pi, (m + 0.5) * np.pi)
                     for m in range(n)])

def deret(x, t, L, D, beta, n=60):
    """Pendinginan 1D di 0 < x < L, u = 1 di awal, Robin di ujung."""
    nu = akar(beta * L / 2, n)
    c = 4 * np.sin(nu) / (2 * nu + np.sin(2 * nu))
    X = np.cos(np.outer(np.atleast_1d(x) * 2 / L - 1, nu))
    return X @ (c * np.exp(-D * (2 * nu / L)**2 * t))

# 1) Balok baja (cm, detik), suhu nisbi u: 1 di awal, 0 di air
L, D, beta = (10.0, 6.0, 4.0), 0.12, 0.2
bc = (("R", (beta, 0.0)),) * 6

def siapkan(k):
    """Grid dengan k sel per cm; mode dan kondisi awal."""
    n = tuple(int(q * k) for q in L)
    sumbu, h = zip(*[grid_sel(n[a], 0, L[a]) for a in range(3)])
    return sumbu, h, *mode_3d(n, h, bc), np.ones(n)

print("galat maks terhadap hasil kali tiga deret")
print("   grid          t = 10     t = 60     t = 300")
lama = None
for k in (2, 4, 8, 16):
    sumbu, h, lam, V, u0 = siapkan(k)
    e = []
    for t in (10.0, 60.0, 300.0):
        a, b, c = [deret(sumbu[i], t, L[i], D, beta) for i in range(3)]
        eksak = a[:, None, None] * b[:, None] * c
        e.append(np.abs(terapkan(np.exp(D * lam * t), u0, V)
                        - eksak).max())
    print(f"{u0.shape!s:15s}", "  ".join(f"{v:.2e}" for v in e))
    if lama is not None:
        orde = np.log2(np.array(lama) / e)
    lama = e
print("orde terakhir  ", "  ".join(f"{v:8.2f}" for v in orde))

# 2) Neraca panas: isi yang hilang = panas lewat keenam sisi
sumbu, h, lam, V, u0 = siapkan(8)
t, vol = 60.0, np.prod(h)
u = terapkan(np.exp(D * lam * t), u0, V)
w = terapkan(np.expm1(D * lam * t) / (D * lam), u0, V)  # integral u dt
keluar = []
for a in range(3):
    tepi = np.moveaxis(w, a, 0)[0]
    q = D * (tepi - hantu(tepi, bc[2 * a], h[a])) / h[a]
    keluar.append(2 * q.sum() * vol / h[a])           # dua sisi
print(f"isi yang hilang {(u0 - u).sum() * vol:.10f} cm^3")
print(f"lewat sisi      {sum(keluar):.10f} cm^3")
print("bagian sisi x, y, z:", np.round(np.array(keluar)
                                       / sum(keluar), 3))

# 3) Pusat, pojok, dan model tergumpal
titik = lambda s, t: np.prod([deret(s * L[a], t, L[a], D, beta)[0]
                              for a in range(3)])
luas = 2 * (L[0] * L[1] + L[1] * L[2] + L[0] * L[2])
laju = D * beta * luas / np.prod(L)
print("    t    pusat    pojok    rata-rata   tergumpal")
for t in (10.0, 30.0, 60.0, 120.0, 240.0):
    rata = terapkan(np.exp(D * lam * t), u0, V).mean()
    print(f"{t:5.0f}   {titik(0.5, t):.4f}   {titik(0.0, t):.4f}"
          f"    {rata:.4f}      {np.exp(-laju * t):.4f}")
t1 = brentq(lambda t: titik(0.5, t) - 0.1, 1, 1000)
print(f"pusat mencapai 0.1 pada t = {t1:.1f} s; tergumpal: "
      f"{np.log(10) / laju:.1f} s")
for g, nama in ((1.0, "beta"), (100.0, "100 beta")):
    b = [deret(0.5 * L[a], 60.0, L[a], D, g * beta)[0]
         for a in range(3)]
    print(f"faktor 1D di pusat, t = 60, {nama:8s}:", np.round(b, 3))

# 4) Gambar: bidang tengah z = 2 cm dan kurva pendinginan
fig = plt.figure(figsize=(4.843, 2.1))
for i, t in enumerate((10.0, 60.0)):
    ax = fig.add_subplot(1, 3, i + 1)
    u = terapkan(np.exp(D * lam * t), u0, V)[:, :, u0.shape[2] // 2]
    c = ax.contourf(sumbu[0], sumbu[1], u.T, cmap="inferno",
                    levels=np.linspace(0, 1, 21))
    ax.set(aspect="equal", xlabel="$x$ (cm)", title=f"$t={t:.0f}$ s")
    if i == 0:
        ax.set_ylabel("$y$ (cm)")
fig.colorbar(c, ax=fig.axes, orientation="horizontal", shrink=0.8,
             ticks=[0, 0.5, 1], label="$u$ di bidang $z=2$ cm")
ax = fig.add_subplot(1, 3, 3)
tt = np.linspace(1, 300, 100)
ax.plot(tt, [titik(0.5, t) for t in tt], label="pusat")
ax.plot(tt, [titik(0.0, t) for t in tt], label="pojok")
ax.plot(tt, np.exp(-laju * tt), "k:", label="tergumpal")
ax.set(xlabel="$t$ (s)", title="$u$", xlim=(0, 300), ylim=(0, 1))
ax.legend()
fig.savefig("../gambar/bab25_balok.pdf")
