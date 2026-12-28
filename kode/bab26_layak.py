import sys
import time
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f_roll(t, y, shape, c, r):
    """u_t = lap u + r u (1 - u), Neumann nol; c[a] = 1 / h[a]**2."""
    u = y.reshape(shape)
    d = r * u * (1 - u)
    for a in range(3):
        um, up = np.roll(u, 1, axis=a), np.roll(u, -1, axis=a)
        w = np.moveaxis(u, a, 0)
        np.moveaxis(um, a, 0)[0] = w[0]
        np.moveaxis(up, a, 0)[-1] = w[-1]
        d += (um - 2 * u + up) * c[a]
    return d.ravel()

class FOut:
    """Hitungan yang sama tanpa alokasi: irisan dan out=."""
    def __init__(self, shape, salin):
        self.d, self.w = np.empty(shape), np.empty(shape)
        self.salin = salin

    def __call__(self, t, y, shape, c, r):
        u, d, w = y.reshape(shape), self.d, self.w
        np.subtract(1, u, out=d)
        np.multiply(d, u, out=d)
        np.multiply(d, r, out=d)
        for a in range(3):
            depan = (slice(None),) * a + (slice(1, None),)
            belakang = (slice(None),) * a + (slice(None, -1),)
            q = w[belakang]                       # beda di sisi sel
            np.subtract(u[depan], u[belakang], out=q)
            np.multiply(q, c[a], out=q)
            np.add(d[belakang], q, out=d[belakang])
            np.subtract(d[depan], q, out=d[depan])
        return d.ravel().copy() if self.salin else d.ravel()

def matriks_1d(N, c):
    """Turunan kedua grid sel, Neumann nol di kedua ujung."""
    I = np.eye(N)
    T = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    T[0, -1] = T[-1, 0] = 0.0
    T[0, 0] = T[-1, -1] = -1.0
    return T * c

def kali(V, u, a):
    """Kalikan matriks V dengan array u sepanjang sumbu a."""
    return np.moveaxis(np.tensordot(V, u, axes=(1, a)), 0, a)

def sbdf2(u, t_akhir, n, c, r):
    """Difusi implisit lewat pemisahan mode, reaksi eksplisit."""
    lam, V = zip(*[np.linalg.eigh(matriks_1d(m, q))
                   for m, q in zip(u.shape, c)])
    lam = lam[0][:, None, None] + lam[1][:, None] + lam[2]
    dt = t_akhir / n
    def balik(b, a):
        for i in range(3):
            b = kali(V[i].T, b, i)
        b = b / (a - dt * lam)
        for i in range(3):
            b = kali(V[i], b, i)
        return b
    R = lambda u: r * u * (1 - u)
    lama, u = u, balik(u + dt * R(u), 1.0)
    for _ in range(n - 1):
        b = 2 * u - lama / 2 + dt * (2 * R(u) - R(lama))
        lama, u = u, balik(b, 1.5)
    return u

def siapkan(N):
    """Balok 1 x 0.9 x 0.8 dan kondisi awal yang mulus."""
    L = (1.0, 0.9, 0.8)
    x = [np.cos(np.pi * (np.arange(N) + 0.5) / N) for _ in L]
    X, Y, Z = np.meshgrid(*x, indexing="ij", sparse=True)
    return (0.3 + 0.2 * X * Y + 0.1 * Z,
            ((N, N, N), tuple((N / p)**2 for p in L), 20.0))

def jam(jalan):
    """Hasil dan waktu tercepat dari tiga kali jalan."""
    waktu = []
    for _ in range(3):
        w0 = time.perf_counter()
        hasil = jalan()
        waktu.append(time.perf_counter() - w0)
    return hasil, min(waktu)

# 1) Jebakan: buffer yang dipakai ulang oleh solve_ivp
u0, args = siapkan(12)
print("N = 12, RK45, rtol = 1e-6: langkah ditolak, nfev, selisih")
for t_akhir in (0.02, 0.1):
    a = None
    for nama, fun in (("np.roll", f_roll),
                      ("out=, disalin", FOut(u0.shape, True)),
                      ("out=, buffer", FOut(u0.shape, False))):
        sol = solve_ivp(fun, (0, t_akhir), u0.ravel(), rtol=1e-6,
                        atol=1e-8, args=args)
        y = sol.y[:, -1]
        a = y if a is None else a
        tolak = (sol.nfev - 2) // 6 - (sol.t.size - 1)
        print(f"  t = {t_akhir:4.2f}  {nama:14s} {tolak:3d}  "
              f"{sol.nfev:4d}   {np.abs(y - a).max():.0e}")

# 2) Galat waktu dan ongkos, N = 32
N, t_akhir = 32, 0.1
u0, args = siapkan(N)
acuan = solve_ivp(f_roll, (0, t_akhir), u0.ravel(), method="DOP853",
                  t_eval=[t_akhir], rtol=1e-11, atol=1e-13,
                  args=args).y[:, -1]
hasil = {}
def catat(nama, ket, jalan):
    """Simpan (galat, detik) dan cetak bagian yang deterministik."""
    (u, kerja), detik = jam(jalan)
    e = np.abs(u.ravel() - acuan).max()
    hasil.setdefault(nama, []).append((e, detik))
    print(f"  {nama:14s} {ket:12s} {kerja:5d}   {e:.1e}")
    print(f"  {nama:14s} {ket:12s} {detik:.3f} s", file=sys.stderr)

print("N = 32, sampai t = 0.1: evaluasi atau langkah, galat waktu")
fout = FOut(u0.shape, True)
for nama, fun, metode in (("RK45", f_roll, "RK45"),
                          ("RK45, out=", fout, "RK45"),
                          ("RK23", f_roll, "RK23"),
                          ("DOP853", f_roll, "DOP853")):
    for tol in (1e-3, 1e-6):
        def jalan():
            sol = solve_ivp(fun, (0, t_akhir), u0.ravel(), rtol=tol,
                            atol=tol / 100, method=metode,
                            t_eval=[t_akhir], args=args)
            return sol.y[:, -1], sol.nfev
        catat(nama, f"rtol={tol:.0e}", jalan)
for n in (20, 80, 320):
    catat("SBDF2, mode", f"n = {n}", lambda: (
        sbdf2(u0, t_akhir, n, *args[1:]), n))

# 3) Harga satu evaluasi, dan bagian integratornya
y = u0.ravel()
for nama, fun in (("f_roll", f_roll), ("FOut", fout)):
    w = jam(lambda: [fun(0.0, y, *args) for _ in range(300)])[1] / 300
    print(f"  {nama:8s} {w * 1e6:7.1f} us per evaluasi",
          file=sys.stderr)

# 4) Gambar
fig, ax = plt.subplots(figsize=(4.843, 2.4))
for (nama, isi), gaya in zip(hasil.items(),
                             ("o-", "s-", "^-", "v-", "D-")):
    e, detik = zip(*isi)
    ax.loglog(detik, e, gaya, ms=3.5, label=nama)
ax.set(xlabel="detik", ylabel="galat waktu")
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.savefig("../gambar/bab26_layak.pdf")
