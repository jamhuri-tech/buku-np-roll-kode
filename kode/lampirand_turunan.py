import numpy as np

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

def ux_upwind2(u, dx, c):
    """u_x upwind orde 2 (satu sisi) untuk suku c u_x, periodik."""
    kiri = (3 * u - 4 * np.roll(u, 1) + np.roll(u, 2)) / (2 * dx)
    kanan = (-3 * u + 4 * np.roll(u, -1) - np.roll(u, -2)) / (2 * dx)
    return np.where(c > 0, kiri, kanan)

def ux_upwind3(u, dx, c):
    """u_x upwind orde 3 (condong ke hulu) untuk suku c u_x."""
    kiri = (2 * np.roll(u, -1) + 3 * u - 6 * np.roll(u, 1)
            + np.roll(u, 2)) / (6 * dx)
    kanan = (-np.roll(u, -2) + 6 * np.roll(u, -1) - 3 * u
             - 2 * np.roll(u, 1)) / (6 * dx)
    return np.where(c > 0, kiri, kanan)

def tengah(a):
    """Nilai di titik tengah: hasil[j] = (a_j + a_{j+1}) / 2."""
    return 0.5 * (a + np.roll(a, -1))

def div_flux(q, dx):
    """Beda flux (q_{j+1/2} - q_{j-1/2}) / dx; q[j] adalah q_{j+1/2}."""
    return (q - np.roll(q, 1)) / dx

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

def lap2(u, dx, dy):
    """Laplacian 5 titik 2D periodik."""
    return ((np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0))
            / dx**2
            + (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1))
            / dy**2)

def uxy(u, dx, dy):
    """Turunan campuran u_xy central difference 2D periodik."""
    return (np.roll(u, (-1, -1), axis=(0, 1))
            - np.roll(u, (-1, 1), axis=(0, 1))
            - np.roll(u, (1, -1), axis=(0, 1))
            + np.roll(u, (1, 1), axis=(0, 1))) / (4 * dx * dy)

def div_flux2(qx, qy, dx, dy):
    """Beda flux 2D; qx[i,k] di (i+1/2, k), qy[i,k] di (i, k+1/2)."""
    return ((qx - np.roll(qx, 1, axis=0)) / dx
            + (qy - np.roll(qy, 1, axis=1)) / dy)

def lap3(u, dx, dy, dz):
    """Laplacian 7 titik 3D periodik."""
    hasil = np.zeros_like(u)
    for ax, h in enumerate((dx, dy, dz)):
        hasil += (np.roll(u, -1, axis=ax) - 2 * u
                  + np.roll(u, 1, axis=ax)) / h**2
    return hasil

def lap9(u, h):
    """Laplacian 9 titik kompak 2D periodik, dx = dy = h."""
    sisi = (np.roll(u, 1, axis=0) + np.roll(u, -1, axis=0)
            + np.roll(u, 1, axis=1) + np.roll(u, -1, axis=1))
    sudut = sum(np.roll(u, s, axis=(0, 1))
                for s in [(1, 1), (1, -1), (-1, 1), (-1, -1)])
    return (4 * sisi + sudut - 20 * u) / (6 * h**2)

def uji_1d(N):
    """Galat maksimum pada u = sin x, periodik di [0, 2 pi)."""
    h = 2 * np.pi / N
    x = np.arange(N) * h
    u, c = np.sin(x), np.cos(x)
    q = np.cos(x + h / 2)                        # flux di x_{j+1/2}
    hasil = {"ux": ux(u, h) - c, "uxx": uxx(u, h) + u,
             "uxxx": uxxx(u, h) + c, "uxxxx": uxxxx(u, h) - u,
             "ux4": ux4(u, h) - c, "uxx4": uxx4(u, h) + u,
             "ux_maju": ux_maju(u, h) - c,
             "ux_mundur": ux_mundur(u, h) - c,
             "ux_upwind": ux_upwind(u, h, c) - c,
             "ux_upwind2": ux_upwind2(u, h, c) - c,
             "ux_upwind3": ux_upwind3(u, h, c) - c,
             "tengah": tengah(u) - np.sin(x + h / 2),
             "div_flux": div_flux(q, h) + u}
    return {n: np.abs(e).max() for n, e in hasil.items()}

def uji_nd(N):
    """Galat maksimum pada u = sin x cos 2y (kali sin z di 3D)."""
    h = 2 * np.pi / N
    x = np.arange(N) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    u = np.sin(X) * np.cos(2 * Y)
    gx, gy = grad2(u, h, h)
    qx = np.cos(X + h / 2) * np.cos(2 * Y)       # u_x di (i+1/2, k)
    qy = -2 * np.sin(X) * np.sin(2 * Y + h)      # u_y di (i, k+1/2)
    w = u[:, :, None] * np.sin(x)
    hasil = {"grad2": np.hypot(gx - np.cos(X) * np.cos(2 * Y),
                               gy + 2 * np.sin(X) * np.sin(2 * Y)),
             "div2": div2(np.cos(X) * np.cos(2 * Y),
                          -2 * np.sin(X) * np.sin(2 * Y), h, h) + 5 * u,
             "lap2": lap2(u, h, h) + 5 * u,
             "uxy": uxy(u, h, h) + 2 * np.cos(X) * np.sin(2 * Y),
             "div_flux2": div_flux2(qx, qy, h, h) + 5 * u,
             "lap3": lap3(w, h, h, h) + 6 * w,
             "lap9": lap9(u, h) + 5 * u,
             "lap9 *": lap9(u, h) + 5 * u - h**2 / 12 * 25 * u}
    return {n: np.abs(e).max() for n, e in hasil.items()}

print("fungsi        galat N = 32   N = 64     orde")
for uji in (uji_1d, uji_nd):
    kasar, halus = uji(32), uji(64)
    for n in kasar:
        print(f"{n:11s}   {kasar[n]:.2e}       {halus[n]:.2e}"
              f"   {np.log2(kasar[n] / halus[n]):.2f}")
print("* sesudah koreksi sumber h^2/12 lap(lap u)")
