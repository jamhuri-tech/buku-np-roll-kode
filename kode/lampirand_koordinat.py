import numpy as np
from scipy.special import jn_zeros, jv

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

def grid_polar(N, Nt, a=0.0, b=1.0):
    """r_i = a + (i + 1/2) dr di a < r < b dan theta_k = k dt."""
    dr = (b - a) / N
    r = a + (np.arange(N) + 0.5) * dr
    return r, dr, np.arange(Nt) * 2 * np.pi / Nt

def lap_polar(u, r, dr, bc):
    """Laplacian polar 5 titik; bc = (dalam, luar), dalam None: pusat."""
    um = np.roll(u, 1, axis=0)
    up = np.roll(u, -1, axis=0)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    r, dt = r[:, None], 2 * np.pi / u.shape[1]
    radial = ((r + dr / 2) * (up - u) - (r - dr / 2) * (u - um)) / r
    sudut = np.roll(u, 1, axis=1) - 2 * u + np.roll(u, -1, axis=1)
    return radial / dr**2 + sudut / (r * dt)**2

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def lap_silinder(u, r, dr, dz, bc):
    """Laplacian silinder; u berukuran (N, Nz) atau (N, Nt, Nz).

    bc = (dalam, luar, bawah, atas). None: entri np.roll dibiarkan,
    yaitu sumbu untuk dalam dan periodik untuk bawah dan atas.
    """
    um, up = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    zm, zp = np.roll(u, 1, axis=-1), np.roll(u, -1, axis=-1)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    if bc[2] is not None:
        zm[..., 0] = hantu(u[..., 0], bc[2], dz)
    if bc[3] is not None:
        zp[..., -1] = hantu(u[..., -1], bc[3], dz)
    r = r.reshape(-1, *[1] * (u.ndim - 1))
    d = ((r + dr / 2) * (up - u) - (r - dr / 2) * (u - um)) / r / dr**2
    d = d + (zm - 2 * u + zp) / dz**2
    if u.ndim == 3:
        dt = 2 * np.pi / u.shape[1]
        d = d + (np.roll(u, 1, axis=1) - 2 * u
                 + np.roll(u, -1, axis=1)) / (r * dt)**2
    return d

def grid_bola(Nt, Np):
    """theta_j = (j + 1/2) pi / Nt (dari kutub utara), phi_k = k dp."""
    return (np.arange(Nt) + 0.5) * np.pi / Nt, \
        np.arange(Np) * 2 * np.pi / Np

def sin_sisi(Nt):
    """sin(theta) di Nt + 1 sisi sel; tepat nol di kedua kutub."""
    s = np.sin(np.arange(Nt + 1) * np.pi / Nt)
    s[0] = s[-1] = 0.0
    return s[:, None]

def lap_permukaan(u):
    """Laplacian permukaan bola satuan; dua sumbu terakhir u: th, ph."""
    Nt, Np = u.shape[-2:]
    dt, dp, s = np.pi / Nt, 2 * np.pi / Np, sin_sisi(Nt)
    um, up = np.roll(u, 1, axis=-2), np.roll(u, -1, axis=-2)
    sth = np.sin((np.arange(Nt) + 0.5) * dt)[:, None]
    d = (s[1:] * (up - u) - s[:-1] * (u - um)) / (sth * dt**2)
    return d + (np.roll(u, 1, axis=-1) - 2 * u
                + np.roll(u, -1, axis=-1)) / (sth * dp)**2

def lap_bola(u, r, dr, bc):
    """Laplacian bola; u (N, Nt, Np), Nt = 1 dan/atau Np = 1 boleh.

    bc = (dalam, luar); dalam None: bola pejal, pusat tanpa koreksi.
    """
    um, up = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    r = r[:, None, None]
    d = ((r + dr / 2)**2 * (up - u) - (r - dr / 2)**2 * (u - um)) / dr**2
    return (d + lap_permukaan(u)) / (r**2 + dr**2 / 12)

def saring_kutub(u, lebih=1):
    """Buang mode m > j + lebih, j nomor baris dari kutub terdekat."""
    Nt, Np = u.shape[-2:]
    c = np.fft.rfft(u, axis=-1)
    j, m = np.indices(c.shape[-2:])
    c[..., m > np.minimum(j, Nt - 1 - j) + lebih] = 0.0
    return np.fft.irfft(c, Np, axis=-1)

def galat(op, u, lam):
    """Selesaikan op(w) = -lam u dan bandingkan w dengan u."""
    A = np.column_stack([op(e.reshape(u.shape)).ravel()
                         for e in np.eye(u.size)])
    w = np.linalg.solve(A, -lam * u.ravel())
    return np.abs(w - u.ravel()).max()

def uji_polar(N):
    """Mode J_1(a r) cos theta, nol di r = 1."""
    a = jn_zeros(1, 1)[0]
    r, dr, th = grid_polar(N, 2 * N)
    u = np.outer(jv(1, a * r), np.cos(th))
    return galat(lambda u: lap_polar(u, r, dr, (None, ("D", 0.0))),
                 u, a**2)

def uji_silinder(N):
    """Mode J_0(a r) sin(pi z), nol di dinding dan kedua alas."""
    a = jn_zeros(0, 1)[0]
    (r, dr), (z, dz) = grid_sel(N, 0.0, 1.0), grid_sel(N, 0.0, 1.0)
    u = np.outer(jv(0, a * r), np.sin(np.pi * z))
    bc = (None, ("D", 0.0), ("D", 0.0), ("D", 0.0))
    return galat(lambda u: lap_silinder(u, r, dr, dz, bc),
                 u, a**2 + np.pi**2)

def uji_bola(N):
    """Mode j_1(a r) cos theta, nol di r = 1; a akar tan a = a."""
    a = 4.493409457909064
    (r, dr), (th, _) = grid_sel(N, 0.0, 1.0), grid_bola(N, 1)
    j1 = np.sin(a * r) / (a * r)**2 - np.cos(a * r) / (a * r)
    u = (j1[:, None] * np.cos(th))[:, :, None]
    return galat(lambda u: lap_bola(u, r, dr, (None, ("D", 0.0))),
                 u, a**2)

for uji in (uji_polar, uji_silinder, uji_bola):
    e = [uji(N) for N in (8, 16, 32)]
    print(f"{uji.__name__:13s}" + "  ".join(f"{v:.2e}" for v in e)
          + f"   orde {np.log2(e[1] / e[2]):.2f}")
th, ph = grid_bola(16, 32)
u = np.outer(np.sin(th), np.cos(ph))             # harmonik l = m = 1
print(f"saring_kutub mengubah harmonik l = 1: "
      f"{np.abs(saring_kutub(u) - u).max():.0e}")
