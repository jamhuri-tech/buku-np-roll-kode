import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f(t, u, dx, D, a):
    """Nagumo u_t = D u_xx + u (1 - u) (u - a), ujung terisolasi."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[1]                  # cermin titik: u_x(0) = 0
    up[-1] = u[-2]                # cermin titik: u_x(L) = 0
    return D * (up - 2 * u + um) / dx**2 + u * (1 - u) * (u - a)

def posisi(x, u, aras=0.5):
    """Posisi muka gelombang: x tempat u turun melewati aras."""
    j = np.argmax(u < aras)
    s = (u[j - 1] - aras) / (u[j - 1] - u[j])
    return x[j - 1] + s * (x[j] - x[j - 1])

def u_muka(x, xi, D):
    """Profil eksak 1 / (1 + exp((x - xi) / sqrt(2 D)))."""
    return 1 / (1 + np.exp((x - xi) / np.sqrt(2 * D)))

# Grid titik x_0, ..., x_N (Neumann), muka awal di x = 50
L, N, D = 100.0, 800, 1.0
dx = L / N
x = np.arange(N + 1) * dx
pola = sparse.diags([1, 1, 1], [-1, 0, 1], shape=(N + 1, N + 1))
opsi = dict(method="BDF", jac_sparsity=pola, rtol=1e-9, atol=1e-11)
u0 = np.where(x < 50, 1.0, 0.0)
t_g = np.linspace(0, 40, 81)
print("   a    laju terukur   sqrt(D/2)(1 - 2a)   galat profil")
hasil = {}
for a in (0.1, 0.25, 0.4, 0.5, 0.6):
    sol = solve_ivp(f, (0, 40), u0, t_eval=t_g, args=(dx, D, a),
                    **opsi)
    xf = np.array([posisi(x, u) for u in sol.y.T])
    laju = (xf[-1] - xf[40]) / (t_g[-1] - t_g[40])
    c = np.sqrt(D / 2) * (1 - 2 * a)
    g = np.abs(sol.y[:, -1] - u_muka(x, xf[-1], D)).max()
    print(f"  {a:4.2f}    {laju:+.5f}        {c:+.5f}"
          f"          {g:.1e}")
    hasil[a] = (sol, xf)

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.3, 1])
for a, gaya in ((0.1, "-"), (0.5, "--"), (0.6, ":")):
    sol, xf = hasil[a]
    for k in (0, 40, 80):
        ax1.plot(x, sol.y[:, k], gaya, color=f"C{k // 40}", lw=0.9)
    ax2.plot(t_g, xf, gaya, color="k", label=f"$a={a}$")
ax1.set(xlabel="$x$", ylabel="$u$", xlim=(20, 85))
ax2.set(xlabel="$t$", ylabel="posisi muka $x_f$")
ax2.legend()
fig.savefig("../gambar/bab08_nagumo.pdf")
