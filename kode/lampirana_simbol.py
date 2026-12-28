import numpy as np

def simbol(koef, a):
    """Nilai eigen kali h^m: jumlah c_s exp(-i s a), s = geseran."""
    return sum(c * np.exp(-1j * s * a) for s, c in koef.items())

# koefisien c_s untuk c_s * np.roll(u, s), tanpa pembagi h^m
skema = {
    "ux_upwind": {0: 1, 1: -1},
    "ux": {-1: 1 / 2, 1: -1 / 2},
    "ux_upwind2": {0: 3 / 2, 1: -2, 2: 1 / 2},
    "ux_upwind3": {-1: 1 / 3, 0: 1 / 2, 1: -1, 2: 1 / 6},
    "ux4": {-2: -1 / 12, -1: 2 / 3, 1: -2 / 3, 2: 1 / 12},
    "uxx": {-1: 1, 0: -2, 1: 1},
    "uxx4": {-2: -1 / 12, -1: 4 / 3, 0: -5 / 2, 1: 4 / 3, 2: -1 / 12},
    "uxxx": {-2: 1 / 2, -1: -1, 1: 1, 2: -1 / 2},
    "uxxxx": {-2: 1, -1: -4, 0: 6, 1: -4, 2: 1}}

a = np.linspace(0, np.pi, 100001)
print("operator     maks |real|   maks |imajiner|")
for nama, koef in skema.items():
    lam = simbol(koef, a)
    print(f"{nama:11s}  {np.abs(lam.real).max():8.3f}"
          f"      {np.abs(lam.imag).max():8.3f}")

p, q = np.meshgrid(a[::200], a[::200], indexing="ij")
c, d = np.cos(p), np.cos(q)
print(f"lap2         {np.abs(2 * c + 2 * d - 4).max():8.3f}")
print(f"lap9         "
      f"{np.abs((8 * (c + d) + 4 * c * d - 20) / 6).max():8.3f}")
