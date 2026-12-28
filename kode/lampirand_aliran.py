import numpy as np
from scipy.fft import irfft2, rfft2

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

def arakawa(p, w, h):
    """Jacobian Arakawa: rata-rata ketiga bentuk."""
    px, py = grad2(p, h, h)
    wx, wy = grad2(w, h, h)
    return (px * wy - py * wx
            + div2(p * wy - w * py, w * px - p * wx, h, h)) / 3

def tetangga(w):
    """[kiri, kanan, bawah, atas] dengan np.roll."""
    return [np.roll(w, s, axis=a) for a in (0, 1) for s in (1, -1)]

def potong(jarak, m):
    """theta: jarak ke batas dibagi h, ke keempat arah; 1 di dalam."""
    th = []
    for jt, mt in zip(tetangga(jarak), tetangga(m)):
        beda = np.where(m & ~mt, jarak - jt, -1.0)
        th.append(np.where(m & ~mt, jarak / beda, 1.0))
    return th

def titik_potong(X, Y, th, h):
    """Koordinat titik potong di keempat arah."""
    return [(X - th[0] * h, Y), (X + th[1] * h, Y),
            (X, Y - th[2] * h), (X, Y + th[3] * h)]

def lap_potong(u, m, th, gb, h):
    """Laplacian 5 titik; tetangga pasif diganti u + (g - u)/theta."""
    d = 0.0
    for ut, mt, t, g in zip(tetangga(u), tetangga(m), th, gb):
        d = d + np.where(mt, ut - u, (g - u) / t)
    return np.where(m, d / h**2, 0.0)

def lap2(u, h):
    """Laplacian 5 titik periodik."""
    return (sum(tetangga(u)) - 4 * u) / h**2

N = 32
h = 2 * np.pi / N
w = np.random.default_rng(1).standard_normal((N, N))
w -= w.mean()
p = psi_fft(w, simbol5(N, N, h))
print(f"-lap2(psi) - w: {np.abs(lap2(p, h) + w).max():.0e}")
v = arakawa(p, w, h)
for nama, bobot in (("1", 1 + 0 * w), ("psi", p), ("w", w)):
    s = np.sum(bobot * v) / np.sum(np.abs(bobot * v))
    print(f"jumlah {nama:3s} J (relatif): {abs(s):.0e}")

# lap_potong eksak untuk polinom derajat dua pada batas miring
N = 24
h = 2.5 / N
x = -1.25 + (np.arange(N) + 0.3) * h
X, Y = np.meshgrid(x, x, indexing="ij")
g = lambda X, Y: 1 + X - 2 * Y + 3 * X * Y
jarak = 0.6 * X + 0.8 * Y - 0.5                  # setengah bidang
m = jarak < -1e-10
m[0, :] = m[:, 0] = m[-1, :] = m[:, -1] = False
jarak = np.where(m | (jarak >= 0), jarak, 0.0)
th = potong(jarak, m)
gb = [g(*c) for c in titik_potong(X, Y, th, h)]
d = lap_potong(np.where(m, g(X, Y), 0.0), m, th, gb, h)
print(f"lap_potong pada polinom harmonik: {np.abs(d).max():.0e}")
