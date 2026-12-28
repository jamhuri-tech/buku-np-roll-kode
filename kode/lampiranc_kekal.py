import numpy as np

R = np.roll
N, L = 64, 10.0
dx = L / N
rng = np.random.default_rng(3)
u, v = rng.standard_normal((2, N))
w = u + 1j * v

def uxx(u):
    return (R(u, -1) - 2 * u + R(u, 1)) / dx**2

def ux(u):
    return (R(u, -1) - R(u, 1)) / (2 * dx)

def uxxx(u):
    return (R(u, -2) - 2 * R(u, -1) + 2 * R(u, 1)
            - R(u, 2)) / (2 * dx**3)

def maju(u):
    return (R(u, -1) - u) / dx

def periksa(nama, suku, harapan=0.0):
    """dq/dt = jumlah suku; bandingkan dengan harapan (relatif)."""
    skala = np.abs(suku).sum()
    print(f"{nama:28s} {abs(suku.sum() - harapan) / skala:.0e}")

print("besaran                      |dq/dt - harapan| / skala")
periksa("panas: jumlah u", dx * uxx(u))
periksa("panas: jumlah u^2 / 2", dx * u * uxx(u),
        -dx * np.sum(maju(u)**2))
periksa("transport sentral: u^2", dx * 2 * u * -ux(u))
c, g = 1.3, 0.4
fv = c**2 * uxx(u) - 2 * g * v
periksa("telegraf: e", dx * (v * fv + c**2 * maju(u) * maju(v)),
        -2 * g * dx * np.sum(v**2))
fv = uxx(u) - np.sin(u)
periksa("sine-Gordon: e",
        dx * (v * fv + maju(u) * maju(v) + np.sin(u) * v))
fu = -2 * ux(u**2) - 2 * u * ux(u) - uxxx(u)
periksa("KdV: jumlah u", dx * fu)
periksa("KdV: jumlah u^2", dx * 2 * u * fu)
fw = 1j * (uxx(w) / 2 + np.abs(w)**2 * w)
periksa("NLS: jumlah |u|^2", dx * 2 * (w.conj() * fw).real)
periksa("NLS: h", dx * ((maju(w).conj() * maju(fw)).real
                        - 2 * np.abs(w)**2 * (w.conj() * fw).real))
mu = u**3 - u - 0.1 * uxx(u)
periksa("Cahn-Hilliard: jumlah u", dx * uxx(mu))
periksa("Cahn-Hilliard: e", dx * mu * uxx(mu),
        -dx * np.sum(maju(mu)**2))

# Mode Fourier diskret: faktor pengganti ik, -k^2, -ik^3
k = 2 * np.pi * 5 / L
s = np.exp(1j * k * np.arange(N) * dx)
b = k * dx
for nama, op, lam in (
        ("ux", ux, 1j * np.sin(b) / dx),
        ("uxx", uxx, -4 / dx**2 * np.sin(b / 2)**2),
        ("uxxx", uxxx, -4j / dx**3 * np.sin(b) * np.sin(b / 2)**2),
        ("uxxxx", lambda u: uxx(uxx(u)),
         16 / dx**4 * np.sin(b / 2)**4)):
    print(f"nilai eigen {nama:5s}: galat relatif "
          f"{np.abs(op(s) - lam * s).max() / abs(lam):.0e}")
