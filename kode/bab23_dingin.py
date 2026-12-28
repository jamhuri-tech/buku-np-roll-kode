import numpy as np
from scipy.integrate import solve_ivp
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

def lap_radial(u, r, dr, luar, rata=True):
    """(r^2 u_r)_r / r^2 untuk u (N,) atau (N, k); pusat tanpa koreksi.

    rata=True: r^2 di penyebut adalah rata-ratanya di dalam sel.
    """
    um, up = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    up[-1] = hantu(u[-1], luar, dr)
    r = r.reshape(-1, *[1] * (u.ndim - 1))
    r2 = r**2 + (dr**2 / 12 if rata else 0.0)
    return ((r + dr / 2)**2 * (up - u)
            - (r - dr / 2)**2 * (u - um)) / (r2 * dr**2)

def lap_v(v, r, dr, luar):
    """v_rr untuk v = r u; v ganjil, jadi v = 0 di pusat."""
    vm, vp = np.roll(v, 1, axis=0), np.roll(v, -1, axis=0)
    vm[0] = hantu(v[0], ("D", 0.0), dr)
    vp[-1] = hantu(v[-1], luar, dr)
    return (vm - 2 * v + vp) / dr**2

def f(t, y, A):
    """u_t = A u; A matriks operator dengan data batas nol."""
    return A @ y

def akar_robin(beta, n):
    """n akar pertama z cot z = 1 - beta, satu di setiap (k pi)."""
    g = lambda z: z * np.cos(z) - (1 - beta) * np.sin(z)
    eps = 1e-9
    return np.array([brentq(g, k * np.pi + eps, (k + 1) * np.pi - eps)
                     for k in range(n)])

def deret(r, t, beta=np.inf, n=60):
    """Bola yang mendingin dari u = 1; beta = inf: u = 0 di r = 1."""
    if np.isinf(beta):
        z = np.arange(1, n + 1) * np.pi
    else:
        z = akar_robin(beta, n)
    a = 4 * (np.sin(z) - z * np.cos(z)) / (2 * z - np.sin(2 * z))
    s = np.sinc(np.outer(np.atleast_1d(r), z) / np.pi)
    return s @ (a * np.exp(-z**2 * t))

# 1) Uji pada u = r^2, yang Laplaciannya 6
r, dr = grid_sel(6, 0, 1)
print("Laplacian r^2, seharusnya 6:")
for rata in (False, True):
    d = lap_radial(r**2, r, dr, ("D", 1.0), rata)
    print(f"  rata={rata!s:5s}", " ".join(f"{v:7.4f}" for v in d[:5]))

print("-lap u = 6, u = 0 di r = 1: galat maksimum u")
print("   N   r_i^2       orde   rata-rata   orde   v = r u     orde")
lama = None
for N in (10, 20, 40, 80, 160):
    r, dr = grid_sel(N, 0, 1)
    I, nol, e = np.eye(N), ("D", 0.0), []
    for A, s, bagi in (
            (lap_radial(I, r, dr, nol, False), 6 + 0 * r, 1),
            (lap_radial(I, r, dr, nol), 6 + 0 * r, 1),
            (lap_v(I, r, dr, nol), 6 * r, r)):
        u = np.linalg.solve(A, -s) / bagi
        e.append(np.abs(u - (1 - r**2)).max())
    o = ["  - "] * 3 if lama is None else [
        f"{v:.2f}" for v in np.log2(np.array(lama) / e)]
    lama = e
    print(f"{N:4d}   " + "   ".join(f"{a:.2e}   {b}"
                                   for a, b in zip(e, o)))

# 2) Bola yang mendingin: Dirichlet dan Robin
print("u_t = lap u dari u = 1, t = 0.1: galat maksimum")
print("           u langsung                v = r u")
print("   N   Dirichlet   beta = 2     Dirichlet   beta = 2")
for N in (10, 20, 40, 80):
    r, dr = grid_sel(N, 0, 1)
    I, e = np.eye(N), []
    for cara in ("u", "v"):
        for beta in (np.inf, 2.0):
            b = beta if cara == "u" else beta - 1
            luar = ("D", 0.0) if np.isinf(beta) else ("R", (b, 0.0))
            op, y0 = (lap_radial, 1 + 0 * r) if cara == "u" \
                else (lap_v, r)
            A = op(I, r, dr, luar)
            sol = solve_ivp(f, (0, 0.1), y0, method="BDF", jac=A,
                            t_eval=[0.1], args=(A,), rtol=1e-8,
                            atol=1e-10)
            u = sol.y[:, 0] / (1 if cara == "u" else r)
            e.append(np.abs(u - deret(r, 0.1, beta)).max())
    print(f"{N:4d}   {e[0]:.2e}    {e[1]:.2e}     {e[2]:.2e}    "
          f"{e[3]:.2e}")

# 3) Telur rebus: air 100, telur 5 derajat, matang bila pusat 70
def matang(t, y, A):
    """Nol ketika u di pusat (parabola melalui dua sel) = 30/95."""
    return y[0] - (y[1] - y[0]) / 8 - 30 / 95

matang.terminal = True
N = 40
r, dr = grid_sel(N, 0, 1)
A = lap_radial(np.eye(N), r, dr, ("D", 0.0))
sol = solve_ivp(f, (0, 1), np.ones(N), method="BDF", jac=A, args=(A,),
                rtol=1e-8, atol=1e-10, events=matang,
                dense_output=True)
t70 = sol.t_events[0][0]
ref = brentq(lambda t: deret(0.0, t)[0] - 30 / 95, 0.05, 0.5)
print(f"pusat mencapai 70 derajat: t = {t70:.4f} (deret {ref:.4f})")
print("jari-jari (cm)  waktu (menit)")
for b in (1.8, 2.0, 2.2, 2.4):
    print(f"     {b:.1f}         {t70 * b**2 / 1.4e-3 / 60:5.1f}")
q0 = 4 * np.pi * np.sum((r**2 + dr**2 / 12) * dr)
q1 = 4 * np.pi * np.sum((r**2 + dr**2 / 12) * dr * sol.y[:, -1])
print(f"kalor awal / (4 pi / 3) - 1 = {q0 * 3 / 4 / np.pi - 1:.0e}; "
      f"kalor yang sudah masuk {100 * (1 - q1 / q0):.0f} persen")
print(f"suhu rata-rata saat itu {100 - 95 * q1 / q0:.0f} derajat")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.1))
s = np.linspace(0, 1, 200)
for k, t in enumerate((0.01, 0.03, 0.1, t70)):
    axs[0].plot(s, 100 - 95 * deret(s, t, n=200), color=f"C{k}",
                label=f"$t={t:.2f}$")
    axs[0].plot(r[::3], 100 - 95 * sol.sol(t)[::3], ".", ms=3,
                color=f"C{k}")
axs[0].axhline(70, color="0.6", lw=0.6, ls="--")
axs[0].set(xlabel="$r$", ylabel="suhu", ylim=(0, 135))
axs[0].legend(loc="upper left", ncol=2, fontsize=7)
t = np.linspace(1e-3, 0.4, 200)
axs[1].plot(t, 2 * np.sum([(-1)**(n + 1) * np.exp(-(n * np.pi)**2 * t)
                           for n in range(1, 60)], axis=0), "k",
            label="Dirichlet")
for beta, w in ((10.0, "C0"), (2.0, "C1"), (0.5, "C2")):
    axs[1].plot(t, [deret(0.0, v, beta)[0] for v in t], color=w,
                label=rf"$\beta={beta:g}$")
axs[1].set(xlabel="$t$", ylabel="$u$ di pusat", ylim=(0, 1.05))
axs[1].legend(loc="lower left", fontsize=7, handlelength=1.2)
fig.savefig("../gambar/bab23_dingin.pdf")
