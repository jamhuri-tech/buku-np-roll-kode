import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, gmres
import matplotlib.pyplot as plt

def operator(u, dx, D, c, g0, gL, skema):
    """a(u) = -D u_xx + c u_x (c > 0), Dirichlet g0, gL (afin)."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = g0
    up[-1] = gL
    if skema == "sentral":
        ux = (up - um) / (2 * dx)
    else:
        ux = (u - um) / dx                 # upwind, c > 0
    return -D * (um - 2 * u + up) / dx**2 + c * ux

def eksak(x, D, c):
    """Solusi -D u'' + c u' = 1, u(0) = u(1) = 0."""
    return (x - np.expm1(c * x / D) / np.expm1(c / D)) / c

def selesaikan(N, D, c, skema, metode=gmres):
    """Bangun LinearOperator dan selesaikan; kembalikan x, u, info, k."""
    dx = 1.0 / N
    x = np.arange(1, N) * dx
    n = N - 1
    A = LinearOperator((n, n), dtype=float, matvec=lambda v:
                       operator(v, dx, D, c, 0, 0, skema))
    b = np.ones(n) - operator(np.zeros(n), dx, D, c, 0, 0, skema)
    k = []
    opsi = {"restart": n, "callback_type": "pr_norm"} \
        if metode is gmres else {}
    u, info = metode(A, b, rtol=1e-10, maxiter=4 * n,
                     callback=lambda *a: k.append(1), **opsi)
    return x, u, info, len(k)

D, c = 0.01, 1.0
xe = np.linspace(0, 1, 100001)
print(f"Pe_L = c / D = {c / D:.0f}, maks u eksak "
      f"{eksak(xe, D, c).max():.4f}")
print("   N  Pe_sel  skema     info  iterasi  maks u   galat")
galat = {"sentral": [], "upwind": []}
Ns = (20, 40, 80, 160, 320, 640)
for N in Ns:
    for skema in ("sentral", "upwind"):
        x, u, info, k = selesaikan(N, D, c, skema)
        g = np.abs(u - eksak(x, D, c)).max()
        galat[skema].append(g)
        print(f"{N:4d}  {c / (N * D):5.2f}   {skema:8s} {info:4d}  {k:6d}"
              f"   {u.max():.4f}   {g:.2e}")
for skema in galat:
    o = np.log2(np.array(galat[skema][:-1]) / galat[skema][1:])
    print(f"orde {skema}: " + " ".join(f"{v:.2f}" for v in o))
x, u, info, k = selesaikan(160, D, c, "sentral", metode=cg)
print(f"cg pada operator tak simetris (N = 160): info {info}, "
      f"galat {np.abs(u - eksak(x, D, c)).max():.1e}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
axs[0].plot(xe, eksak(xe, D, c), "k-", lw=0.6, label="eksak")
for N, skema, gaya in ((20, "sentral", "o-"), (20, "upwind", "s-"),
                       (160, "sentral", ".-")):
    x, u, info, k = selesaikan(N, D, c, skema)
    axs[0].plot(np.append(x, 1), np.append(u, 0), gaya, ms=2, lw=0.6,
                label=f"{skema}, $N={N}$")
axs[0].set(xlabel="$x$", ylabel="$u$", xlim=(0.6, 1))
axs[0].legend(loc="lower left")
for skema in galat:
    axs[1].loglog(Ns, galat[skema], "o-", ms=3, label=skema)
axs[1].set(xlabel="$N$", ylabel="galat maksimum")
axs[1].legend()
fig.savefig("../gambar/bab13_konveksi.pdf")
