import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt

def grid_bola(Nt, Np):
    """theta_j = (j + 1/2) pi / Nt (dari kutub utara), phi_k = k dp."""
    return (np.arange(Nt) + 0.5) * np.pi / Nt, \
        np.arange(Np) * 2 * np.pi / Np

def roll_th(u, s, kutub="seberang", tanda=1):
    """np.roll(u, s, axis=0), lalu koreksi di kedua kutub.

    kutub: "seberang" (putar setengah lingkaran), "cermin", atau
    "polos" (sisa np.roll). tanda = -1 untuk komponen vektor.
    """
    v = np.roll(u, s, axis=0)
    if kutub == "polos":
        return v
    putar = u.shape[1] // 2 if kutub == "seberang" else 0
    for j in range(abs(s)):
        asal, tujuan = (s - 1 - j, j) if s > 0 else (s + j, -1 - j)
        v[tujuan] = tanda * np.roll(u[asal], putar)
    return v

def uth(u, kutub="seberang", tanda=1):
    """u_theta orde 2."""
    return (roll_th(u, -1, kutub, tanda)
            - roll_th(u, 1, kutub, tanda)) * u.shape[0] / (2 * np.pi)

def uph(u):
    """u_phi orde 2; phi periodik."""
    return (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) \
        * u.shape[1] / (4 * np.pi)

def xyz(th, ph):
    """Titik di bola satuan."""
    s = np.sin(th)[:, None]
    return s * np.cos(ph), s * np.sin(ph), np.cos(th)[:, None] + 0 * ph

def tabel(judul, kolom, ukuran, galat):
    """Cetak galat dan orde untuk beberapa ukuran grid."""
    print(judul)
    print("   N   " + "".join(f"{k:18s}" for k in kolom).rstrip())
    lama = None
    for N in ukuran:
        e = np.array(galat(N))
        o = ["  - "] * e.size if lama is None else [
            f"{v:5.2f}" for v in np.log2(lama / e)]
        lama = e
        print(f"{N:4d}   " + "  ".join(f"{a:.2e} ({b:>5s})"
                                      for a, b in zip(e, o)))

isi = ("seberang", "cermin", "polos")

# 1) Turunan pertama: u = e^(x + z) sin(2y) dibatasi pada bola
def uji(th, ph):
    """u, u_theta, dan s = u - lap u di permukaan bola."""
    x, y, z = xyz(th, ph)
    u = np.exp(x + z) * np.sin(2 * y)     # u_x = u_z = u
    v = 2 * np.exp(x + z) * np.cos(2 * y)              # u_y
    # lap permukaan = lap 3D - u_rr - 2 u_r di r = 1
    ur = (x + z) * u + y * v
    urr = (x + z)**2 * u - 4 * y**2 * u + 2 * (x + z) * y * v
    lap = -2 * u - urr - 2 * ur
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    return u, (c * np.cos(ph) - s) * u + c * np.sin(ph) * v, u - lap

def galat_gradien(N):
    u, v, _ = uji(*grid_bola(N, 2 * N))
    return [np.abs(uth(u, k) - v).max() for k in isi]

tabel("u_theta: galat maksimum (orde)", isi, (16, 32, 64, 128),
      galat_gradien)

# 2) Komponen vektor: turunan theta dari v_theta = u_theta
def galat_vektor(N):
    th, ph = grid_bola(N, 2 * N)
    _, v, _ = uji(th, ph)
    h = 1e-5
    ref = (uji(th + h, ph)[1] - uji(th - h, ph)[1]) / (2 * h)
    return [np.abs(uth(v, "seberang", t) - ref).max() for t in (-1, 1)]

tabel("(v_theta)_theta untuk vektor v = grad u", ("tanda -1", "tanda +1"),
      (16, 32, 64, 128), galat_vektor)

# 3) Stencil orde 4 untuk u - lap u = s
def matriks_geser(kol):
    """Matriks sparse G: (G @ v)[r] = v[kol.flat[r]]."""
    k = np.ravel(kol)
    return sparse.csr_matrix((np.ones(k.size), (np.arange(k.size), k)),
                             shape=(k.size, k.size))

def matriks4(Nt, Np, kutub):
    """u_thth + cot(th) u_th + u_phph / sin^2(th), orde 4."""
    th = grid_bola(Nt, Np)[0][:, None]
    dt, dp = np.pi / Nt, 2 * np.pi / Np
    idx = np.arange(Nt * Np).reshape(Nt, Np)
    a, b = 1 / (12 * dt**2), 1 / (12 * dt * np.tan(th))
    kol = {2: -a + b, 1: 16 * a - 8 * b, 0: -30 * a + 0 * b,
           -1: 16 * a + 8 * b, -2: -a - b}
    kali = lambda c: sparse.diags((c * np.ones((Nt, Np))).ravel())
    A = sum(kali(c) @ matriks_geser(roll_th(idx, s, kutub))
            for s, c in kol.items())
    c = 1 / (12 * (np.sin(th) * dp)**2)
    for s, w in ((0, -30), (1, 16), (-1, 16), (2, -1), (-2, -1)):
        A = A + kali(w * c) @ matriks_geser(np.roll(idx, s, axis=1))
    return A.tocsc()

def galat_orde4(N):
    u, _, s = uji(*grid_bola(N, 2 * N))
    e = []
    for k in isi:
        A = sparse.eye(u.size, format="csc") - matriks4(N, 2 * N, k)
        e.append(np.abs(spsolve(A, s.ravel()) - u.ravel()).max())
    return e

tabel("u - lap u = s, stencil orde 4", isi, (8, 16, 32, 64),
      galat_orde4)

# 4) Rotasi benda padat melewati kedua kutub: sumbu putar = sumbu x
def f(t, y, th, ph, kutub):
    """u_t = -(v_th u_th + v_ph u_ph / sin(th)), bentuk adveksi."""
    u = y.reshape(th.size, ph.size)
    return (np.sin(ph) * uth(u, kutub) + np.cos(ph)
            / np.tan(th)[:, None] * uph(u)).ravel()

def f_flux(t, y, th, ph):
    """Bentuk flux: -((sin(th) v_th u)_th + (v_ph u)_ph) / sin(th)."""
    u, dt, dp = y.reshape(th.size, ph.size), th[1] - th[0], ph[1]
    s = np.sin(np.arange(1, th.size + 1) * dt)[:, None]
    s[-1] = 0.0
    q = -s * np.sin(ph) * (u + np.roll(u, -1, axis=0)) / 2
    p = -np.cos(th)[:, None] * np.cos(ph + dp / 2) \
        * (u + np.roll(u, -1, axis=1)) / 2
    d = (q - np.roll(q, 1, axis=0)) / dt \
        + (p - np.roll(p, 1, axis=1)) / dp
    return -(d / np.sin(th)[:, None]).ravel()

def pulsa(th, ph, t):
    """Gauss berpusat di (0, cos t, sin t), melewati kutub t = pi/2."""
    x, y, z = xyz(th, ph)
    return np.exp((y * np.cos(t) + z * np.sin(t) - 1) / 0.4**2)

print("satu putaran lewat kedua kutub: galat (nfev), selisih massa")
print("   N   seberang                cermin"
      "                 flux")
gambar = {}
for N in (16, 32, 64):
    th, ph = grid_bola(N, 2 * N)
    y0, bobot, teks = pulsa(th, ph, 0), np.sin(th)[:, None], []
    for nama, g, arg in (("seberang", f, ("seberang",)),
                         ("cermin", f, ("cermin",)),
                         ("flux", f_flux, ())):
        sol = solve_ivp(g, (0, 2 * np.pi), y0.ravel(), rtol=1e-5,
                        atol=1e-7, t_eval=[np.pi / 2, 2 * np.pi],
                        args=(th, ph, *arg))
        v = sol.y.T.reshape(2, *y0.shape)
        m = np.sum(bobot * v[1]) / np.sum(bobot * y0) - 1
        teks.append(f"{np.abs(v[1] - y0).max():.2e} ({sol.nfev}) "
                    f"{m:.0e}".ljust(22))
        gambar[N, nama] = v
    print(f"{N:4d}   " + " ".join(teks).rstrip())

def tampak(ax, u, th, ph, mata, **opsi):
    """Gambar u di belahan bola yang terlihat dari arah mata."""
    mata = np.array(mata) / np.linalg.norm(mata)
    kanan = np.cross([0, 0, 1.0], mata)
    kanan /= np.linalg.norm(kanan)
    atas = np.cross(mata, kanan)
    a, b = np.meshgrid(np.linspace(-1, 1, 161), np.linspace(-1, 1, 161))
    c = np.sqrt(np.maximum(1 - a**2 - b**2, 0))
    x, y, z = (a[..., None] * kanan + b[..., None] * atas
               + c[..., None] * mata).transpose(2, 0, 1)
    j = np.clip(np.arccos(np.clip(z, -1, 1)) / np.pi * th.size, 0,
                th.size - 1).astype(int)
    k = np.rint(np.arctan2(y, x) / (2 * np.pi) * ph.size).astype(int)
    w = np.where(a**2 + b**2 <= 1, u[j, k % ph.size], np.nan)
    pc = ax.imshow(w, origin="lower", extent=(-1, 1, -1, 1), **opsi)
    s = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(s), np.sin(s), "k-", lw=0.5)
    ax.plot(0, atas[2], "k+", ms=4, mew=0.5)
    ax.set(xticks=[], yticks=[], aspect="equal")
    ax.axis("off")
    return pc

th, ph = grid_bola(64, 128)
fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.35))
v, w = gambar[64, "seberang"], gambar[64, "cermin"]
panel = ((pulsa(th, ph, 0), "$t=0$"), (v[0], r"$t=\pi/2$"),
         (v[1], r"$t=2\pi$"), (w[0], r"$t=\pi/2$, cermin"))
for ax, (u, judul) in zip(axs, panel):
    pc = tampak(ax, u, th, ph, (0.3, 0.8, 0.8), vmin=-1, vmax=1,
                cmap="RdBu_r")
    ax.set_title(judul)
fig.colorbar(pc, ax=axs, shrink=0.8, ticks=[-1, 0, 1])
fig.savefig("../gambar/bab23_kutub.pdf")
