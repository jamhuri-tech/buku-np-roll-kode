import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f(t, y, dx, Du, Dv, a, b):
    """Mangsa u, pemangsa v; y = [u_0..u_N, v_0..v_N], terisolasi."""
    u, v = y.reshape(2, -1)
    um, up = np.roll(u, 1), np.roll(u, -1)
    vm, vp = np.roll(v, 1), np.roll(v, -1)
    um[0], up[-1] = u[1], u[-2]   # cermin titik untuk u
    vm[0], vp[-1] = v[1], v[-2]   # cermin titik untuk v
    du = Du * (up - 2 * u + um) / dx**2 + u * (1 - u) - u * v
    dv = Dv * (vp - 2 * v + vm) / dx**2 + b * v * (u - a)
    return np.concatenate([du, dv])

def depan(x, v, aras):
    """Posisi sisi depan: titik terkanan tempat v = aras."""
    j = np.nonzero(v >= aras)[0][-1]
    return x[j] + (v[j] - aras) / (v[j] - v[j + 1]) * (x[j + 1] - x[j])

# Grid titik x_0, ..., x_N; mangsa penuh, pemangsa hanya di kiri
L, N = 400.0, 1600
Du, Dv, a, b = 1.0, 1.0, 0.4, 1.0
dx = L / N
x = np.arange(N + 1) * dx
y0 = np.concatenate([np.ones(N + 1), 0.1 * np.exp(-x**2)])
blok = sparse.diags([1, 1, 1], [-1, 0, 1], shape=(N + 1, N + 1))
pola = sparse.bmat([[blok, sparse.identity(N + 1)],
                    [sparse.identity(N + 1), blok]])
t_g = np.linspace(0, 200, 201)
sol = solve_ivp(f, (0, 200), y0, method="BDF", jac_sparsity=pola,
                t_eval=t_g, rtol=1e-8, atol=1e-10,
                args=(dx, Du, Dv, a, b))
u, v = sol.y.reshape(2, N + 1, -1)
print(f"nfev {sol.nfev}, njev {sol.njev}")

# Laju invasi: linearisasi v_t = Dv v_xx + b (1 - a) v di depan muka
c_min = 2 * np.sqrt(Dv * b * (1 - a))
lam = np.sqrt(b * (1 - a) / Dv)
xd = np.array([depan(x, v[:, k], 0.5 * (1 - a))
               for k in range(20, 201)])
laju = np.gradient(xd, t_g[20:])
print(f"c_min = 2 sqrt(Dv b (1 - a)) = {c_min:.4f}")
print("    t   laju terukur   c_min - 3/(2 lam t)")
for t in (50, 100, 200):
    print(f"  {t:3d}     {laju[t - 20]:.4f}          "
          f"{c_min - 1.5 / (lam * t):.4f}")

# Di belakang muka: keadaan hidup berdampingan (a, 1 - a)
bel = x < 0.5 * xd[-1]
print(f"di belakang muka (x < {0.5 * xd[-1]:.0f}):")
print(f"  maks |u - a| = {np.abs(u[bel, -1] - a).max():.1e}, "
      f"maks |v - (1 - a)| = {np.abs(v[bel, -1] - (1 - a)).max():.1e}")
print(f"di depan muka: min u = {u[x > xd[-1] + 40, -1].min():.6f}")

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(4.843, 2.8))
for t in (50, 100, 150, 200):
    ax1.plot(x, u[:, t], color=plt.cm.viridis(t / 250), lw=0.9)
    ax2.plot(x, v[:, t], color=plt.cm.viridis(t / 250), lw=0.9,
             label=f"$t={t}$")
for ax, nama in ((ax1, "mangsa $u$"), (ax2, "pemangsa $v$")):
    ax.axhline(a if ax is ax1 else 1 - a, color="k", lw=0.5, ls=":")
    ax.set(ylabel=nama, ylim=(0, 1.05))
ax2.set(xlabel="$x$", xlim=(0, L))
ax2.legend(ncol=4, loc="upper right")
fig.savefig("../gambar/bab08_predator.pdf")
