import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def f_v(t, y, dr, serap):
    """v_tt = v_rr untuk v = r u, y = (v, v_t); c = 1."""
    v, w = y.reshape(2, -1)
    vm, vp = np.roll(v, 1), np.roll(v, -1)
    vm[0] = -v[0]                         # v ganjil di pusat
    # v_r = -v_t (gelombang keluar) atau v = 0 di tepi luar
    tepi = 1.5 * w[-1] - 0.5 * w[-2]
    vp[-1] = v[-1] - dr * tepi if serap else -v[-1]
    return np.concatenate([w, (vm - 2 * v + vp) / dr**2])

def f_d(t, y, r, dr, d):
    """u_tt = (r^(d-1) u_r)_r / r^(d-1), bentuk flux di d dimensi."""
    u, w = y.reshape(2, -1)
    um, up = np.roll(u, 1), np.roll(u, -1)
    um[0] = u[0]                          # hanya berperan untuk d = 1
    up[-1] = -u[-1]
    kiri, kanan = np.abs(r - dr / 2), r + dr / 2
    vol = (kanan**d - kiri**d) / (d * dr)
    a = (kanan**(d - 1) * (up - u) - kiri**(d - 1) * (u - um))
    return np.concatenate([w, a / (vol * dr**2)])

def awal(r):
    """Tekanan 1 di dalam balon berjari-jari 1, tepi agak halus."""
    return 0.5 * (np.tanh((r + 1) / 0.1) - np.tanh((r - 1) / 0.1))

def eksak(r, t):
    """d'Alembert untuk v = r u; awal(r) genap."""
    v = lambda s: s * awal(s)
    return (v(r + t) + v(r - t)) / (2 * r)

def jalan(f, y0, t, *args):
    sol = solve_ivp(f, (0, t[-1]), np.concatenate([y0, 0 * y0]),
                    method="DOP853", t_eval=t, rtol=1e-8, atol=1e-10,
                    args=args)
    return sol.y[:y0.size]

# 1) v = r u terhadap bentuk flux; tepi luar belum tersentuh
print("balon meletus, 0 < r < 5, t = 3: galat maksimum u")
print("   N   v = r u     orde   flux        orde")
lama = None
for N in (100, 200, 400, 800):
    r, dr = grid_sel(N, 0, 5)
    t = np.array([3.0])
    ua = jalan(f_v, r * awal(r), t, dr, False)[:, 0] / r
    ub = jalan(f_d, awal(r), t, r, dr, 3)[:, 0]
    e = [np.abs(u - eksak(r, 3.0)).max() for u in (ua, ub)]
    o = ["  - "] * 2 if lama is None else [
        f"{v:.2f}" for v in np.log2(np.array(lama) / e)]
    lama = e
    print(f"{N:4d}   {e[0]:.2e}   {o[0]}   {e[1]:.2e}   {o[1]}")

# 2) Tepi serap di r = 3: yang tersisa setelah gelombang lewat
print("domain 0 < r < 3, t = 5: |u| maksimum yang tersisa")
print("   N   v_r = -v_t   v = 0")
for N in (60, 120, 240, 480):
    r, dr = grid_sel(N, 0, 3)
    s = [np.abs(jalan(f_v, r * awal(r), np.array([5.0]), dr, b)[:, 0]
                / r).max() for b in (True, False)]
    print(f"{N:4d}   {s[0]:.2e}     {s[1]:.2e}")

# 3) Rekaman di r = 3 untuk satu, dua, dan tiga dimensi
N, t = 800, np.linspace(0, 7, 281)
r, dr = grid_sel(N, 0, 10)
i = 240                                   # r[240] = 3.006
rekam = {d: jalan(f_d, awal(r), t, r, dr, d)[i] for d in (1, 2, 3)}
print(f"tekanan di r = {r[i]:.2f} pada t = 5, 6, 7:")
for d in (1, 2, 3):
    print(f"  {d} dimensi", " ".join(
        f"{rekam[d][k]:9.5f}" for k in (200, 240, 280)))

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.1))
s = np.linspace(0.005, 5, 800)
for k, w in enumerate((0.0, 0.5, 1.0, 2.0, 3.5)):
    axs[0].plot(s, eksak(s, w), color=f"C{k}", label=f"$t={w:g}$")
r4, d4 = grid_sel(400, 0, 5)
u = jalan(f_v, r4 * awal(r4), np.array([0.5, 1.0, 2.0, 3.5]), d4,
          False) / r4[:, None]
for k in range(4):
    axs[0].plot(r4[::12], u[::12, k], ".", ms=2.5, color=f"C{k + 1}")
axs[0].set(xlabel="$r$", ylabel="$u$", ylim=(-2, 1.4))
axs[0].legend(loc="lower right")
for d in (1, 2, 3):
    axs[1].plot(t, rekam[d], label=f"{d} dimensi")
axs[1].axhline(0, color="0.6", lw=0.5)
axs[1].set(xlabel="$t$", ylabel="$u$ di $r=3$", ylim=(-0.3, 0.95))
axs[1].legend(loc="upper right")
fig.savefig("../gambar/bab23_gelombang.pdf")
