import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def grad2(u, dx, dy):
    """Gradien central difference 2D periodik: (u_x, u_y)."""
    gx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)
    gy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dy)
    return gx, gy

def div2(qx, qy, dx, dy):
    """Divergensi central difference 2D periodik: d(qx)/dx + d(qy)/dy."""
    return ((np.roll(qx, -1, axis=0) - np.roll(qx, 1, axis=0)) / (2 * dx)
            + (np.roll(qy, -1, axis=1) - np.roll(qy, 1, axis=1))
            / (2 * dy))

def simbol5(nx, ny, h):
    """Simbol -lap2 pada susunan rfft2; entri (0, 0) diganti 1."""
    kx = 2 * np.pi * np.fft.fftfreq(nx, h)[:, None]
    ky = 2 * np.pi * np.fft.rfftfreq(ny, h)[None, :]
    s = 4 / h**2 * (np.sin(kx * h / 2)**2 + np.sin(ky * h / 2)**2)
    s[0, 0] = 1.0
    return s

def psi_fft(w, simbol):
    """Selesaikan -lap2(psi) = w dengan FFT; rata-rata psi nol."""
    wh = rfft2(w)
    wh[0, 0] = 0.0
    return irfft2(wh / simbol, s=w.shape)

def j1(p, w, h):
    """p_x w_y - p_y w_x (bentuk adveksi)."""
    px, py = grad2(p, h, h)
    wx, wy = grad2(w, h, h)
    return px * wy - py * wx

def j2(p, w, h):
    """(p w_y)_x - (p w_x)_y."""
    wx, wy = grad2(w, h, h)
    return div2(p * wy, -p * wx, h, h)

def j3(p, w, h):
    """(w p_x)_y - (w p_y)_x (bentuk flux)."""
    px, py = grad2(p, h, h)
    return div2(-w * py, w * px, h, h)

def arakawa(p, w, h):
    """Jacobian Arakawa: rata-rata ketiga bentuk."""
    px, py = grad2(p, h, h)
    wx, wy = grad2(w, h, h)
    return (px * wy - py * wx
            + div2(p * wy - w * py, w * px - p * wx, h, h)) / 3

skema = {"j1": j1, "j2": j2, "j3": j3, "arakawa": arakawa}
print("galat maks terhadap J(psi, w) eksak")
print("   N   " + "  ".join(f"{n:>8s}" for n in skema))
for N in (32, 64, 128):
    h = 2 * np.pi / N
    x = np.arange(N) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    p, w = np.sin(X) * np.sin(Y), np.exp(np.cos(X) + np.sin(2 * Y))
    jac = w * (np.cos(X) * np.sin(Y) * 2 * np.cos(2 * Y)
               + np.sin(X) * np.cos(Y) * np.sin(X))
    print(f"{N:4d}   " + "  ".join(
        f"{np.abs(j(p, w, h) - jac).max():.2e}" for j in skema.values()))

print("identitas jumlah untuk p, w acak, N = 32 (relatif)")
rng = np.random.default_rng(2)
p, w = rng.standard_normal((2, 32, 32))
for nama, j in skema.items():
    v = j(p, w, 1.0)
    s = [(np.sum(q * v) / np.sum(np.abs(q * v))) for q in (1 + 0 * p,
                                                           p, w)]
    print(f"  {nama:8s} jumlah J {s[0]:8.1e}   psi J {s[1]:8.1e}"
          f"   w J {s[2]:8.1e}")

def f(t, y, shape, h, simbol, jac):
    """Persamaan Euler: w_t = J(psi, w)."""
    w = y.reshape(shape)
    return jac(psi_fft(w, simbol), w, h).ravel()

def acak(N, k0, benih):
    """Vortisitas acak di pita |k| ~ k0; kecepatan rms 1."""
    rng = np.random.default_rng(benih)
    k = np.fft.fftfreq(N, 1 / N)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    kk = np.hypot(kx, ky)
    amp = kk * np.exp(-((kk - k0) / 1.5)**2) * (kk < 2 * k0)
    fase = np.exp(2j * np.pi * rng.random((N, N)))
    return np.real(np.fft.ifft2(amp * fase))

N = 64
h = 2 * np.pi / N
s5 = simbol5(N, N, h)
w0 = acak(N, 4, 3)
w0 -= w0.mean()
ener = lambda w: 0.5 * h**2 * np.sum(psi_fft(w, s5) * w)
enst = lambda w: 0.5 * h**2 * np.sum(w**2)
w0 *= np.sqrt(2 * np.pi**2 / ener(w0))         # |(a, b)| rms = 1
t_eval = np.linspace(0, 20, 201)
print(f"Euler, N = {N}, t = 20: perubahan relatif")
print("  skema      energi     enstrofi   maks |w|/awal  nfev")
hasil = {}
for nama, j in skema.items():
    batas = lambda t, y, *_: np.abs(y).max() - 50 * np.abs(w0).max()
    batas.terminal = True
    sol = solve_ivp(f, (0, 20), w0.ravel(), method="DOP853",
                    t_eval=t_eval, rtol=1e-8, atol=1e-10, events=batas,
                    args=(w0.shape, h, s5, j))
    ws = sol.y.T.reshape(-1, N, N)
    e = np.array([ener(w) for w in ws])
    z = np.array([enst(w) for w in ws])
    hasil[nama] = (sol.t, e / e[0], z / z[0], ws[-1])
    akhir = "" if sol.status == 0 else f"  berhenti t = {sol.t[-1]:.1f}"
    print(f"  {nama:8s} {e[-1] / e[0] - 1:9.1e}  {z[-1] / z[0] - 1:9.1e}"
          f"  {np.abs(ws[-1]).max() / np.abs(w0).max():9.2f}"
          f"  {sol.nfev:8d}{akhir}")

fig, axs = plt.subplots(1, 3, figsize=(4.843, 2.1))
for (nama, (t, e, z, w)), g in zip(hasil.items(), ("-", "-", "-", "--")):
    axs[0].plot(t, e, g, label=nama)
    axs[1].semilogy(t, z, g, label=nama)
axs[0].set(xlabel="$t$", title="energi$/$awal", ylim=(0.0, 2.5))
axs[1].set(xlabel="$t$", title="enstrofi$/$awal")
fig.legend(*axs[0].get_legend_handles_labels(), ncol=4,
           loc="outside lower center")
g = np.abs(w0).max()
x = np.arange(N) * h
axs[2].pcolormesh(x, x, hasil["arakawa"][3].T, cmap="RdBu_r", vmin=-g,
                  vmax=g, shading="nearest", rasterized=True)
axs[2].set(aspect="equal", title=r"$\omega$, arakawa, $t=20$",
           xticks=[], yticks=[])
fig.savefig("../gambar/bab18_arakawa.pdf")
