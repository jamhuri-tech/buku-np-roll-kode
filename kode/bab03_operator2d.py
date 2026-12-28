import numpy as np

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

# Uji 2D: u = sin x cos 2y di [0, 2pi) x [0, pi), dy = dx / 2
print("  N   lap2      uxy       div(grad)  div_flux2")
galat_lama = None
for N in [16, 32, 64, 128]:
    dx, dy = 2 * np.pi / N, np.pi / N
    x, y = np.arange(N) * dx, np.arange(N) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")
    u = np.sin(X) * np.cos(2 * Y)
    qx = -(np.roll(u, -1, axis=0) - u) / dx     # -u_x di (i+1/2, k)
    qy = -(np.roll(u, -1, axis=1) - u) / dy     # -u_y di (i, k+1/2)
    g = np.array([
        np.abs(lap2(u, dx, dy) + 5 * u).max(),
        np.abs(uxy(u, dx, dy) + 2 * np.cos(X) * np.sin(2 * Y)).max(),
        np.abs(div2(*grad2(u, dx, dy), dx, dy) + 5 * u).max(),
        np.abs(-div_flux2(qx, qy, dx, dy) + 5 * u).max()])
    print(f"{N:4d}  " + "  ".join(f"{v:.2e}" for v in g))
    if galat_lama is not None:
        print("      orde: " + "  ".join(
            f"{p:.2f}" for p in np.log2(galat_lama / g)))
    galat_lama = g

# Uji 3D: u = sin x cos 2y sin z, lap = -6u
for N in [16, 32, 64]:
    dx, dy, dz = 2 * np.pi / N, np.pi / N, 2 * np.pi / N
    X, Y, Z = np.meshgrid(np.arange(N) * dx, np.arange(N) * dy,
                          np.arange(N) * dz, indexing="ij")
    u = np.sin(X) * np.cos(2 * Y) * np.sin(Z)
    e = np.abs(lap3(u, dx, dy, dz) + 6 * u).max()
    print(f"lap3, N = {N:2d}: galat {e:.2e}")

# Papan catur: lap2 melihatnya, div2(grad2) tidak
N = 8
i, k = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
u = (-1.0)**(i + k)
print("papan catur, h = 1:")
print("  lap2         :", np.unique(lap2(u, 1.0, 1.0) * u))
print("  div2(grad2)  :", np.unique(div2(*grad2(u, 1, 1), 1, 1)))
