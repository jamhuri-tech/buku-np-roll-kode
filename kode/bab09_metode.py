import numpy as np
from scipy.integrate import solve_ivp
from scipy import sparse
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, y, dx, c):
    """u_t = v, v_t = c^2 u_xx; y = [u, v] (vektor blok)."""
    u, v = y.reshape(2, -1)
    return np.concatenate([v, c**2 * uxx(u, dx)])

def energi(u, v, dx, c):
    """e_h = dx sum(v_j^2 / 2 + c^2 (u_{j+1} - u_j)^2 / (2 dx^2))."""
    d = (np.roll(u, -1) - u) / dx
    return dx * np.sum(0.5 * v**2 + 0.5 * c**2 * d**2)

L, c, N, t_akhir = 10.0, 1.0, 200, 200.0
dx = L / N
x = np.arange(N) * dx
s = x - L / 2
y0 = np.concatenate([np.exp(-4 * s**2), np.zeros(N)])
e0 = energi(y0[:N], y0[N:], dx, c)
# Pola Jacobian [[0, I], [c^2 A, 0]]; A tridiagonal periodik
A = sparse.diags([1] * 5, [-N + 1, -1, 0, 1, N - 1], shape=(N, N))
I = sparse.identity(N)
pola = sparse.bmat([[None, I], [A, None]])

def semidiskret(u0, t, dx, c):
    """Solusi eksak sistem PDB: tiap mode Fourier u0_k cos(omega_k t)."""
    k = 2 * np.pi * np.fft.fftfreq(u0.size, dx)
    omega = 2 * c / dx * np.abs(np.sin(k * dx / 2))
    return np.fft.ifft(np.fft.fft(u0) * np.cos(omega * t)).real

# Nilai eigen terbesar 2 c / dx, semuanya pada sumbu imajiner
print(f"|lambda| maks = 2 c / dx = {2 * c / dx:.0f}")
u_ref = semidiskret(y0[:N], t_akhir, dx, c)
t_eval = np.linspace(0, t_akhir, 401)
hasil = {}
print("  rtol  metode    nfev   e akhir/e0   galat waktu  puncak u")
for rtol in (1e-3, 1e-6):
    for metode in ("RK45", "DOP853", "Radau", "BDF"):
        implisit = metode in ("Radau", "BDF")
        ekstra = {"jac_sparsity": pola} if implisit else {}
        sol = solve_ivp(f, (0, t_akhir), y0, method=metode,
                        args=(dx, c), t_eval=t_eval, rtol=rtol,
                        atol=rtol * 1e-3, **ekstra)
        u, v = sol.y.reshape(2, N, -1)
        e = np.array([energi(u[:, k], v[:, k], dx, c)
                      for k in range(t_eval.size)]) / e0
        hasil[rtol, metode] = (e, u[:, -1])
        galat = np.abs(u[:, -1] - u_ref).max()
        print(f"{rtol:6.0e}  {metode:7s} {sol.nfev:6d}   {e[-1]:.6f}"
              f"    {galat:.2e}    {u[:, -1].max():.4f}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
for metode, gaya in (("RK45", "-"), ("DOP853", "--"),
                     ("Radau", "-."), ("BDF", ":")):
    e, u = hasil[1e-3, metode]
    axs[0].plot(t_eval, e, gaya, label=metode)
    e, u = hasil[1e-6, metode]
    axs[1].semilogy(t_eval[1:], np.abs(e[1:] - 1), gaya, label=metode)
axs[0].set(xlabel="$t$", ylabel="$e_h(t)/e_h(0)$", ylim=(0.997, 1.0045),
           title="\\texttt{rtol=1e-3}")
axs[0].legend(loc="upper left", ncol=2)
axs[1].set(xlabel="$t$", ylabel="$|e_h(t)/e_h(0)-1|$",
           title="\\texttt{rtol=1e-6}")
fig.savefig("../gambar/bab09_metode.pdf")
