import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import spsolve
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

def sisi_harmonik(k, axis):
    """k di sisi kanan setiap sel: rata-rata harmonik dua sel."""
    tetangga = np.roll(k, -1, axis=axis)
    return 2 * k * tetangga / (k + tetangga)

def koefisien(k, r, dr, dz, rerata=sisi_harmonik):
    """r k / dr^2 di sisi radial dan k / dz^2 di sisi aksial."""
    ar = (r + dr / 2)[:, None] * rerata(k, 0) / dr**2
    az = rerata(k, 1) / dz**2
    az[:, -1] = 0.0                           # kedua ujung terisolasi
    return ar, az

def div_k(u, k, ar, az, r, dr, bi):
    """div(k grad u); u = 1 di tepi dalam, -k u_r = bi u di luar."""
    um, up = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    a_luar, a_dalam = ar.copy(), np.roll(ar, 1, axis=0)
    um[0] = hantu(u[0], ("D", 1.0), dr)
    up[-1] = hantu(u[-1], ("R", (bi / k[-1], 0.0)), dr)
    a_dalam[0] = (r[0] - dr / 2) * k[0] / dr**2
    a_luar[-1] = (r[-1] + dr / 2) * k[-1] / dr**2
    d = (a_luar * (up - u) - a_dalam * (u - um)) / r[:, None]
    q = az * (np.roll(u, -1, axis=1) - u)
    return d + q - np.roll(q, 1, axis=1)

def matriks_5warna(op, N, Nz):
    """Matriks operator afin 5 titik dari enam penerapan np.roll."""
    i, l = np.indices((N, Nz))
    warna, nomor = (i + 2 * l) % 5, np.arange(N * Nz).reshape(N, Nz)
    b = op(np.zeros((N, Nz)))
    baris, kolom, nilai = [], [], []
    for c in range(5):
        d = op((warna == c).astype(float)) - b
        for di, dl in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            ii, ll = i + di, l + dl
            ok = (ii >= 0) & (ii < N) & (ll >= 0) & (ll < Nz)
            ok[ok] = warna[ii[ok], ll[ok]] == c
            baris.append(nomor[ok])
            kolom.append(nomor[ii[ok], ll[ok]])
            nilai.append(d[ok])
    A = sparse.csc_matrix((np.concatenate(nilai), (
        np.concatenate(baris), np.concatenate(kolom))), (N * Nz, N * Nz))
    return A, b

def kalor(u, k, r, dr, dz, bi):
    """Kalor masuk lewat r = 1 dan keluar lewat r = b, per z."""
    masuk = k[0] * (hantu(u[0], ("D", 1.0), dr) - u[0]) / dr
    luar = hantu(u[-1], ("R", (bi / k[-1], 0.0)), dr)
    keluar = k[-1] * (u[-1] - luar) / dr
    return (2 * np.pi * (r[0] - dr / 2) * masuk,
            2 * np.pi * (r[-1] + dr / 2) * keluar)

# 1) Tanpa klem: hambatan berurutan
b, r_antar, k_iso, bi = 2.0, 1.2, 0.001, 0.01
hambat = np.log(r_antar) + np.log(b / r_antar) / k_iso + 1 / (bi * b)
q_eksak = 2 * np.pi / hambat

def aritmetik(k, axis):
    return (k + np.roll(k, -1, axis=axis)) / 2

print("dinding logam dan isolasi: kalor per satuan panjang")
print("   N    harmonik    galat     orde    aritmetik   galat"
      "     orde")
lama = None
for N in (10, 20, 40, 80):
    r, dr = grid_sel(N, 1, b)
    k = np.where(r < r_antar, 1.0, k_iso)[:, None] * np.ones((1, 3))
    q = []
    for rerata in (sisi_harmonik, aritmetik):
        ar, az = koefisien(k, r, dr, 1.0, rerata)
        A, d = matriks_5warna(lambda v: div_k(v, k, ar, az, r, dr, bi),
                              N, 3)
        u = spsolve(-A, d.ravel()).reshape(N, 3)
        q.append(kalor(u, k, r, dr, 1.0, bi)[0][0])
    e = np.abs(np.array(q) / q_eksak - 1)
    o = ["  - "] * 2 if lama is None else [
        f"{v:.2f}" for v in np.log2(lama / e)]
    lama = e
    print(f"  {N:3d}   {q[0]:.7f}   {e[0]:.1e}   {o[0]}    "
          f"{q[1]:.7f}   {e[1]:.1e}   {o[1]}")
print(f"  eksak {q_eksak:.7f}; pipa telanjang "
      f"{2 * np.pi / (np.log(r_antar) + 1 / (bi * r_antar)):.7f}")

# 2) Klem logam menembus isolasi di 0 < z < 0.1
def klem(N, Nz, L):
    """Grid, k, kapasitas panas, matriks, dan data batas."""
    r, dr = grid_sel(N, 1, b)
    z, dz = grid_sel(Nz, 0, L)
    logam = (r[:, None] < r_antar) | (z < 0.1)
    k = np.where(logam, 1.0, k_iso)
    kap = np.where(logam, 1.0, 0.025)
    ar, az = koefisien(k, r, dr, dz)
    A, d = matriks_5warna(lambda v: div_k(v, k, ar, az, r, dr, bi),
                          N, Nz)
    return r, dr, z, dz, k, kap, A, d

L = 2.0
print("dengan klem: kalor total separuh ruas, 0 < z < 2")
print("     grid     masuk       keluar      tambahan   setara panjang")
for N in (20, 40, 80):
    r, dr, z, dz, k, kap, A, d = klem(N, 2 * N, L)
    u = spsolve(-A, d.ravel()).reshape(N, 2 * N)
    masuk, keluar = [np.sum(q) * dz for q in kalor(u, k, r, dr, dz, bi)]
    tambah = masuk - L * q_eksak
    print(f"  {N:3d} x {2 * N:3d}  {masuk:.7f}   {keluar:.7f}   "
          f"{tambah:.6f}   {tambah / q_eksak:.2f}")
muka = (u[-1] + hantu(u[-1], ("R", (bi / k[-1], 0.0)), dr)) / 2
print(f"  suhu permukaan: {muka[0]:.3f} di klem, {muka[-1]:.3f} di z = 2")

# 3) Pemanasan sejak uap dialirkan
def f(t, y, shape, k, kap, ar, az, r, dr, bi):
    """kap u_t = div(k grad u)."""
    return (div_k(y.reshape(shape), k, ar, az, r, dr, bi) / kap).ravel()

N, Nz = 40, 80
r, dr, z, dz, k, kap, A, d = klem(N, Nz, L)
ar, az = koefisien(k, r, dr, dz)
tunak = spsolve(-A, d.ravel()).reshape(N, Nz)
t = np.array([0.1, 1.0, 10.0, 60.0])
sol = solve_ivp(f, (0, t[-1]), np.zeros(N * Nz), method="BDF", t_eval=t,
                jac=sparse.diags(1 / kap.ravel()) @ A, rtol=1e-7,
                atol=1e-10, args=(kap.shape, k, kap, ar, az, r, dr, bi))
v = sol.y.T.reshape(-1, N, Nz)
vol = 2 * np.pi * r[:, None] * dr * dz
print("pemanasan, N = 40: jarak ke keadaan tunak dan neraca kalor")
print("     t    jarak     masuk     keluar    tersimpan   selisih")
for s, w in zip(t, v):
    masuk, keluar = [np.sum(q) * dz for q in kalor(w, k, r, dr, dz, bi)]
    laju = f(s, w.ravel(), w.shape, k, kap, ar, az, r, dr, bi)
    naik = np.sum(vol * kap * laju.reshape(N, Nz))
    print(f"  {s:4.1f}   {np.abs(w - tunak).max():.1e}   {masuk:.5f}   "
          f"{keluar:.5f}   {naik:.5f}     "
          f"{abs(masuk - keluar - naik):.0e}")

fig, axs = plt.subplots(1, 3, figsize=(4.843, 2.5), sharey=True,
                        width_ratios=[1, 1, 0.9])
zz, uu = np.r_[-z[::-1], z], lambda w: np.c_[w[:, ::-1], w]
for ax, w, judul in ((axs[0], v[1], "$t=1$"), (axs[1], tunak, "tunak")):
    pc = ax.pcolormesh(r, zz, uu(w).T, cmap="magma", vmin=0, vmax=1,
                       shading="nearest", rasterized=True)
    ax.contour(r, zz, uu(w).T, np.arange(0.2, 1, 0.2), colors="w",
               linewidths=0.5)
    ax.plot([r_antar, r_antar, b], [2, 0.1, 0.1], "c-", lw=0.6)
    ax.plot([r_antar, r_antar, b], [-2, -0.1, -0.1], "c-", lw=0.6)
    ax.set(xlabel="$r$", title=judul, xlim=(1, 2), ylim=(-1.5, 1.5),
           xticks=[1.2, 1.5, 1.8])
axs[0].set_ylabel("$z$")
fig.colorbar(pc, ax=axs[:2], label="$u$", orientation="horizontal",
             shrink=0.7)
axs[2].plot(np.r_[muka[::-1], muka],
            (np.arange(320) - 159.5) * L / 160, "k-")
axs[2].axvline(q_eksak / (2 * np.pi * b * bi), color="C0", ls="--",
               lw=0.8)
axs[2].set(xlabel="$u$ di permukaan", xlim=(0, 1),
           xticks=[0.2, 0.5, 0.8])
fig.savefig("../gambar/bab22_dinding.pdf")
