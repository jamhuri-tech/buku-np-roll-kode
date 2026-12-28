import numpy as np
import matplotlib.pyplot as plt

def ux(u, dx):
    """Turunan pertama central difference, batas periodik."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def uxxx(u, dx):
    """Turunan ketiga central difference orde 2, periodik."""
    return (np.roll(u, -2) - 2 * np.roll(u, -1)
            + 2 * np.roll(u, 1) - np.roll(u, 2)) / (2 * dx**3)

def uxxxx(u, dx):
    """Turunan keempat central difference orde 2, periodik."""
    return (np.roll(u, -2) - 4 * np.roll(u, -1) + 6 * u
            - 4 * np.roll(u, 1) + np.roll(u, 2)) / dx**4

def ux4(u, dx):
    """Turunan pertama central difference orde 4, periodik."""
    return (-np.roll(u, -2) + 8 * np.roll(u, -1)
            - 8 * np.roll(u, 1) + np.roll(u, 2)) / (12 * dx)

def uxx4(u, dx):
    """Turunan kedua central difference orde 4, periodik."""
    return (-np.roll(u, -2) + 16 * np.roll(u, -1) - 30 * u
            + 16 * np.roll(u, 1) - np.roll(u, 2)) / (12 * dx**2)

def ux_maju(u, dx):
    """Turunan pertama beda maju orde 1, periodik."""
    return (np.roll(u, -1) - u) / dx

def ux_mundur(u, dx):
    """Turunan pertama beda mundur orde 1, periodik."""
    return (u - np.roll(u, 1)) / dx

def ux_upwind(u, dx, c):
    """u_x upwind untuk suku c u_x (c skalar atau array)."""
    return np.where(c > 0, ux_mundur(u, dx), ux_maju(u, dx))

# Bilangan gelombang termodifikasi: operator pada exp(i k x)
N = 512
dx = 2 * np.pi / N
x = np.arange(N) * dx
theta = np.arange(N // 2 + 1) * dx               # k dx, 0 sampai pi
simbol = {}
for nama, op in [("ux", ux), ("ux4", ux4), ("uxx", uxx), ("uxx4", uxx4),
                 ("upwind", lambda u, dx: ux_upwind(u, dx, 1.0))]:
    simbol[nama] = np.array([op(np.exp(1j * k * x), dx)[0]
                             for k in range(N // 2 + 1)])
fase = {"ux": simbol["ux"].imag * dx, "ux4": simbol["ux4"].imag * dx,
        "uxx": np.sqrt(-simbol["uxx"].real) * dx,
        "uxx4": np.sqrt(-simbol["uxx4"].real) * dx}
print("titik per panjang gelombang agar k*/k > 0.99:")
for nama, kb in fase.items():
    th = theta[1:][kb[1:] / theta[1:] < 0.99][0]
    print(f"  {nama:5s}: {2 * np.pi / th:5.1f}")
d = simbol["upwind"][N // 4] * dx                # k dx = pi/2
print(f"upwind, k dx = pi/2: fase {d.imag:.4f}, redaman {d.real:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2)
ax1.plot(theta, theta, "k--", lw=0.8, label="eksak")
ax1.plot(theta, fase["ux"], label="orde 2")
ax1.plot(theta, fase["ux4"], label="orde 4")
ax1.set(xlabel=r"$k\Delta x$", ylabel=r"$k^*\Delta x$ untuk $u_x$")
ax2.plot(theta, theta, "k--", lw=0.8, label="eksak")
ax2.plot(theta, fase["uxx"], label="orde 2")
ax2.plot(theta, fase["uxx4"], label="orde 4")
ax2.set(xlabel=r"$k\Delta x$",
        ylabel=r"$\sqrt{-\lambda}\,\Delta x$ untuk $u_{xx}$")
for ax in (ax1, ax2):
    ax.set(xlim=(0, np.pi), ylim=(0, np.pi))
    ax.set_xticks([0, np.pi / 2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax.legend()
fig.savefig("../gambar/bab03_bilangan_gelombang.pdf")

def tengah(a):
    """Nilai di titik tengah: hasil[j] = (a_j + a_{j+1}) / 2."""
    return 0.5 * (a + np.roll(a, -1))

def div_flux(q, dx):
    """Beda flux (q_{j+1/2} - q_{j-1/2}) / dx; q[j] adalah q_{j+1/2}."""
    return (q - np.roll(q, 1)) / dx

# Fungsi uji periodik di [0, 2*pi): u = exp(sin x), turunannya eksak
def turunan_eksak(x):
    s, c, e = np.sin(x), np.cos(x), np.exp(np.sin(x))
    D, Dx = 1 + 0.5 * c, -0.5 * s
    return {"u_x": c * e,
            "u_xx": (c**2 - s) * e,
            "u_xxx": -(s + 3) * s * c * e,
            "u_xxxx": (s**4 + 6 * s**3 + 5 * s**2 - 5 * s - 3) * e,
            "(D u_x)_x": Dx * c * e + D * (c**2 - s) * e}

def operator_numerik(u, dx, x):
    """Semua operator kamus, kunci sama dengan turunan_eksak."""
    D = 1 + 0.5 * np.cos(x)
    q = -tengah(D) * (np.roll(u, -1) - u) / dx   # q_{j+1/2}
    return {"u_x": ux(u, dx), "u_x maju": ux_maju(u, dx),
            "u_x orde4": ux4(u, dx), "u_xx": uxx(u, dx),
            "u_xx orde4": uxx4(u, dx), "u_xxx": uxxx(u, dx),
            "u_xxxx": uxxxx(u, dx), "(D u_x)_x": -div_flux(q, dx)}

daftar_N = [16, 32, 64, 128, 256]
galat = {}
for N in daftar_N:
    dx = 2 * np.pi / N
    x = np.arange(N) * dx
    eks = turunan_eksak(x)
    for nama, nilai in operator_numerik(np.exp(np.sin(x)), dx, x).items():
        acuan = eks[nama.replace(" maju", "").replace(" orde4", "")]
        galat.setdefault(nama, []).append(np.max(np.abs(nilai - acuan)))

print(f"{'operator':12s}" + "".join(f"{N:>10d}" for N in daftar_N)
      + "   orde")
for nama, e in galat.items():
    orde = np.log2(e[-2] / e[-1])
    print(f"{nama:12s}" + "".join(f"{v:10.2e}" for v in e)
          + f"   {orde:4.2f}")

h = 2 * np.pi / np.array(daftar_N)
label = {"u_x": "$u_x$", "u_x maju": "$u_x$ maju",
         "u_x orde4": "$u_x$ orde 4", "u_xx": "$u_{xx}$",
         "u_xx orde4": "$u_{xx}$ orde 4", "u_xxx": "$u_{xxx}$",
         "u_xxxx": "$u_{xxxx}$", "(D u_x)_x": "$(D\\,u_x)_x$"}
gaya = {"u_x maju": "v-", "u_x orde4": "s-", "u_xx orde4": "D-"}
fig, ax = plt.subplots(figsize=(4.843, 2.9))
for nama, e in galat.items():
    ax.loglog(h, e, gaya.get(nama, "o-"), ms=3, label=label[nama])
for p, y0 in [(1, 0.15), (2, 3e-2), (4, 3e-3)]:
    ax.loglog(h, y0 * (h / h[0])**p, "k:", lw=0.7)
    ax.text(h[-1] / 1.08, y0 * (h[-1] / h[0])**p, f"$\\Delta x^{p}$",
            ha="right", va="center")
ax.set(xlabel=r"$\Delta x$", ylabel="galat maksimum",
       xlim=(h[-1] / 1.8, h[0] * 1.15))
fig.legend(loc="outside right upper")
fig.savefig("../gambar/bab03_uji_orde.pdf")
