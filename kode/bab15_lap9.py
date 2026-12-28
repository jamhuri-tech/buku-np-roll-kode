import numpy as np
import matplotlib.pyplot as plt

def lap2(u, dx, dy):
    """Laplacian 5 titik 2D periodik."""
    return ((np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0))
            / dx**2
            + (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1))
            / dy**2)

def lap9(u, h):
    """Laplacian 9 titik kompak 2D periodik, dx = dy = h."""
    sisi = (np.roll(u, 1, axis=0) + np.roll(u, -1, axis=0)
            + np.roll(u, 1, axis=1) + np.roll(u, -1, axis=1))
    sudut = sum(np.roll(u, s, axis=(0, 1))
                for s in [(1, 1), (1, -1), (-1, 1), (-1, -1)])
    return (4 * sisi + sudut - 20 * u) / (6 * h**2)

def turunan(z):
    """p, p'', p'''' untuk p(z) = exp(sin z)."""
    s, c = np.sin(z), np.cos(z)
    p = np.exp(s)
    return p, (c**2 - s) * p, (c**4 - 6 * c**2 * s - 4 * c**2
                               + 3 * s**2 + s) * p

def manufaktur(X, Y):
    """u = exp(sin x + cos y), f = lap u, g = lap lap u."""
    p, p2, p4 = turunan(X)
    q, q2, q4 = turunan(Y + np.pi / 2)        # cos y = sin(y + pi/2)
    return p * q, p2 * q + p * q2, p4 * q + 2 * p2 * q2 + p * q4

z = np.linspace(0, 2 * np.pi, 2001)
dz = z[1] - z[0]
p, p2, p4 = turunan(z)
e2 = np.abs(np.gradient(np.gradient(p2, dz), dz) - p4)[5:-5].max()
print(f"periksa p'''' dengan beda hingga: {e2:.1e}")

print("  N   lap2-f    lap9-f    lap9-(f+h2g/12)  lap9-(f+h2Lf/12)")
lama, hasil = None, []
for N in [16, 32, 64, 128]:
    h = 2 * np.pi / N
    X, Y = np.meshgrid(np.arange(N) * h, np.arange(N) * h,
                       indexing="ij")
    u, f, g = manufaktur(X, Y)
    e = np.array([np.abs(lap2(u, h, h) - f).max(),
                  np.abs(lap9(u, h) - f).max(),
                  np.abs(lap9(u, h) - (f + h**2 / 12 * g)).max(),
                  np.abs(lap9(u, h) - (f + h**2 / 12 * lap2(f, h, h)))
                  .max()])
    print(f"{N:4d}  " + "  ".join(f"{v:.2e}" for v in e))
    if lama is not None:
        print("      orde " + "  ".join(f"{v:.2f}"
                                       for v in np.log2(lama / e)))
    lama = e
    hasil.append([h] + list(e))
hasil = np.array(hasil)

N, m1, m2 = 32, 3, 5                  # uji simbol pada satu mode grid
h = 2 * np.pi / N
X, Y = np.meshgrid(np.arange(N) * h, np.arange(N) * h, indexing="ij")
w = np.exp(1j * (m1 * X + m2 * Y))
xi, eta = m1 * h, m2 * h
s5 = -4 / h**2 * (np.sin(xi / 2)**2 + np.sin(eta / 2)**2)
s9 = -(20 - 8 * np.cos(xi) - 8 * np.cos(eta)
       - 4 * np.cos(xi) * np.cos(eta)) / (6 * h**2)
print(f"simbol lap2: {np.abs(lap2(w, h, h) - s5 * w).max():.1e}, "
      f"lap9: {np.abs(lap9(w, h) - s9 * w).max():.1e}")

theta = np.linspace(0, np.pi / 2, 91)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.1))
label = [r"\texttt{lap2}", r"\texttt{lap9}",
         r"\texttt{lap9}, koreksi $\nabla^2 f$",
         r"\texttt{lap9}, koreksi \texttt{lap2(f)}"]
for j, (lab, gaya) in enumerate(zip(label, ["o-", "s-", "^-", "x--"])):
    axs[0].loglog(hasil[:, 0], hasil[:, j + 1], gaya, ms=3, label=lab)
axs[0].loglog(hasil[:, 0], 0.3 * hasil[:, 0]**2, "k:", lw=0.7)
axs[0].loglog(hasil[:, 0], 0.05 * hasil[:, 0]**4, "k-.", lw=0.7)
axs[0].text(0.05, 3e-3, "$h^2$")
axs[0].text(0.05, 1.5e-6, "$h^4$")
axs[0].set_xticks(hasil[:, 0], [rf"$2\pi/{n}$" for n in (16, 32, 64,
                                                          128)])
axs[0].minorticks_off()
axs[0].set_xlabel("$h$")
axs[0].set_ylabel("galat maksimum")
axs[0].legend(fontsize=6.5, loc="lower right")
for kh, gaya in [(np.pi / 4, "-"), (np.pi / 2, "--")]:
    xi, eta = kh * np.cos(theta), kh * np.sin(theta)
    s5 = 4 * (np.sin(xi / 2)**2 + np.sin(eta / 2)**2)
    s9 = (20 - 8 * np.cos(xi) - 8 * np.cos(eta)
          - 4 * np.cos(xi) * np.cos(eta)) / 6
    axs[1].plot(np.degrees(theta), s5 / kh**2, "C0" + gaya)
    axs[1].plot(np.degrees(theta), s9 / kh**2, "C1" + gaya)
axs[1].plot([], [], "C0", label=r"\texttt{lap2}")
axs[1].plot([], [], "C1", label=r"\texttt{lap9}")
axs[1].plot([], [], "k-", label=r"$\kappa h=\pi/4$")
axs[1].plot([], [], "k--", label=r"$\kappa h=\pi/2$")
axs[1].set_xlabel(r"arah gelombang $\theta$ (derajat)")
axs[1].set_ylabel(r"$-\sigma/\kappa^2$")
axs[1].set_xticks([0, 15, 30, 45, 60, 75, 90])
axs[1].set_ylim(0.79, 1.03)
axs[1].legend(fontsize=6.5, ncol=2, loc="upper center")
fig.savefig("../gambar/bab15_lap9.pdf")
