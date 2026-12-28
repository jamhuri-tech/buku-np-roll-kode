import numpy as np

def lap(u, h):
    """Laplacian 5 titik periodik: jumlah u_xx dan u_yy."""
    d2x = np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)
    d2y = np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)
    return (d2x + d2y) / h**2

# Grid periodik [0, 2*pi) x [0, 2*pi), indexing='ij'.
# Uji: u = sin x sin y memenuhi lap u = -2u.
galat_lama = None
for N in [16, 32, 64, 128]:
    h = 2 * np.pi / N
    x = np.arange(N) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    u = np.sin(X) * np.sin(Y)
    galat = np.max(np.abs(lap(u, h) + 2 * u))
    rasio = ""
    if galat_lama is not None:
        rasio = f"  rasio = {galat_lama / galat:.3f}"
    print(f"N = {N:4d}  h = {h:.4f}  galat = {galat:.3e}{rasio}")
    galat_lama = galat
