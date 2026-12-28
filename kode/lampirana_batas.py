import numpy as np

def tetangga(u, dx, grid, kiri, kanan):
    """um, up dengan koreksi baku; grid "titik" atau "sel".

    kiri, kanan: ("D", g), ("N", u_x), atau ("R", (beta, u_inf)).
    """
    um, up = np.roll(u, 1), np.roll(u, -1)
    # (array, tepi, titik cermin, tanda arah luar)
    for v, a, c, luar, (jenis, d) in ((um, 0, 1, -1, kiri),
                                      (up, -1, -2, 1, kanan)):
        if jenis == "D":
            v[a] = d if grid == "titik" else 2 * d - u[a]
        elif jenis == "N":
            v[a] = (u[c] + luar * 2 * dx * d if grid == "titik"
                    else u[a] + luar * dx * d)
        elif grid == "titik":
            v[a] = u[c] - 2 * dx * d[0] * (u[a] - d[1])
        else:
            r = d[0] * dx
            v[a] = ((2 - r) * u[a] + 2 * r * d[1]) / (2 + r)
    return um, up

def uxx_bc(u, dx, grid, kiri, kanan):
    """u_xx dengan koreksi batas."""
    um, up = tetangga(u, dx, grid, kiri, kanan)
    return (um - 2 * u + up) / dx**2

def uxxxx_bc(u, dx, kiri, kanan):
    """u_xxxx, grid titik; ujung "jepit", "sendi", atau "bebas"."""
    um, umm = np.roll(u, 1), np.roll(u, 2)
    up, upp = np.roll(u, -1), np.roll(u, -2)
    if kiri == "bebas":                          # x_0 disimpan
        um[0] = umm[1] = 2 * u[0] - u[1]
        umm[0] = u[2] - 4 * u[1] + 4 * u[0]
    else:                                        # u_0 = 0 tak disimpan
        um[0] = umm[1] = 0.0
        umm[0] = u[0] if kiri == "jepit" else -u[0]
    if kanan == "bebas":                         # x_N disimpan
        up[-1] = upp[-2] = 2 * u[-1] - u[-2]
        upp[-1] = u[-3] - 4 * u[-2] + 4 * u[-1]
    else:
        up[-1] = upp[-2] = 0.0
        upp[-1] = u[-1] if kanan == "jepit" else -u[-1]
    return (upp - 4 * up + 6 * u - 4 * um + umm) / dx**4

def selesaikan(op, s):
    """Selesaikan op(u) = s untuk op afin."""
    b = op(np.zeros_like(s))
    A = np.column_stack([op(e) - b for e in np.eye(s.size)])
    return np.linalg.solve(A, s - b)

def uji_uxx(N, grid, jenis):
    """u = exp(x) di (0, 1): tepi kiri Dirichlet, kanan jenis."""
    dx, e = 1 / N, np.e
    x = ((np.arange(N) + 0.5) * dx if grid == "sel"
         else np.arange(1, N if jenis == "D" else N + 1) * dx)
    kanan = {"D": e, "N": e, "R": (2.0, 1.5 * e)}[jenis]
    u = selesaikan(lambda u: uxx_bc(u, dx, grid, ("D", 1.0),
                                    (jenis, kanan)), np.exp(x))
    return np.abs(u - np.exp(x)).max()

balok = {("jepit", "bebas"): lambda x: x**2 * (6 - 4 * x + x**2) / 24,
         ("jepit", "jepit"): lambda x: x**2 * (1 - x)**2 / 24,
         ("sendi", "sendi"): lambda x: x * (1 - 2 * x**2 + x**3) / 24}

def uji_balok(N, ujung):
    """Lendutan balok dengan beban merata satu: u_xxxx = 1."""
    dx = 1 / N
    x = np.arange(1, N + (ujung[1] == "bebas")) * dx
    u = selesaikan(lambda u: uxxxx_bc(u, dx, *ujung), np.ones(x.size))
    return np.abs(u - balok[ujung](x)).max()

def baris(nama, e):
    print(f"{nama:18s} {e[0]:.2e}   {e[1]:.2e}"
          f"   {np.log2(e[0] / e[1]):.2f}")

print("operator, batas     N = 20     N = 40     orde")
for grid in ("titik", "sel"):
    for jenis in "DNR":
        baris(f"uxx {grid} {jenis}",
              [uji_uxx(N, grid, jenis) for N in (20, 40)])
for ujung in balok:
    baris("uxxxx " + "-".join(ujung),
          [uji_balok(N, ujung) for N in (20, 40)])
