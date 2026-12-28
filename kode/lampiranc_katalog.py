import sympy as sp

x, y, z, t = sp.symbols("x y z t", real=True)
r, th = sp.symbols("r theta", positive=True)
D, c, k, g, a, m, e = [sp.Rational(*p) for p in (
    (3, 10), (7, 10), (13, 10), (2, 5), (1, 4), (3, 5), (1, 5))]
sech = lambda s: 1 / sp.cosh(s)

def lap(u):
    """Laplacian Kartesius, 1D sampai 3D."""
    return sum(sp.diff(u, s, 2) for s in (x, y, z))

def lap_polar(u):
    return sp.diff(r * sp.diff(u, r), r) / r + sp.diff(u, th, 2) / r**2

def panas(u):
    return sp.diff(u, t) - D * lap(u)

s = 1 + 4 * D * t                                # panas Gauss
rr = x**2 + y**2 + z**2
parabolik = {
    "transport": (sp.exp(-(x - c * t)**2),
                  lambda u: sp.diff(u, t) + c * sp.diff(u, x)),
    "mode + adveksi": (
        sp.exp(-(D * k**2 + g) * t) * sp.sin(k * (x - c * t)),
        lambda u: panas(u) + c * sp.diff(u, x) + g * u),
    "Gauss 1D": (s**(-sp.S.Half) * sp.exp(-x**2 / s), panas),
    "Gauss 2D": (sp.exp(-(x**2 + y**2) / s) / s, panas),
    "Gauss 3D": (s**(-sp.Rational(3, 2)) * sp.exp(-rr / s), panas),
    "erfc": (sp.erfc(x / sp.sqrt(4 * D * t)), panas),
    "lapisan": ((sp.exp(c * x / D) - 1) / (sp.exp(c / D) - 1),
                lambda u: c * sp.diff(u, x) - D * lap(u)),
    "mode piringan": (
        sp.besselj(1, k * r) * sp.cos(th) * sp.exp(-D * k**2 * t),
        lambda u: sp.diff(u, t) - D * lap_polar(u)),
    "mode bola": (sp.sin(k * r) / r * sp.exp(-D * k**2 * t),
                  lambda u: sp.diff(u, t)
                  - D * sp.diff(r**2 * sp.diff(u, r), r) / r**2)}

q6 = sp.sqrt(6)
reaksi = {
    "Fisher-KPP": ((1 + sp.exp((x - 5 * t / q6) / q6))**-2,
                   lambda u: sp.diff(u, t) - lap(u) - u * (1 - u)),
    "Nagumo": (1 / (1 + sp.exp((x - sp.sqrt(D / 2) * (1 - 2 * a) * t)
                               / sp.sqrt(2 * D))),
               lambda u: panas(u) - u * (1 - u) * (u - a)),
    "Allen-Cahn": (sp.tanh(x / (sp.sqrt(2) * e)),
                   lambda u: e**2 * lap(u) + u - u**3),
    "Bratu": (-2 * sp.log(sp.cosh((x - sp.S.Half) * k / 2)
                          / sp.cosh(k / 4)),
              lambda u: lap(u) + k**2 / 2 / sp.cosh(k / 4)**2
              * sp.exp(u)),
    "Burgers": (c - a * sp.tanh(a * (x - c * t) / (2 * D)),
                lambda u: panas(u) + u * sp.diff(u, x))}

w1, p = sp.sqrt(c**2 * k**2 - g**2), sp.sqrt(1 - m**2)
gelombang = {
    "berdiri": (sp.sin(k * x) * sp.cos(c * k * t),
                lambda u: sp.diff(u, t, 2) - c**2 * lap(u)),
    "telegraf": (sp.exp(-g * t) * sp.sin(k * x)
                 * (sp.cos(w1 * t) + g / w1 * sp.sin(w1 * t)),
                 lambda u: sp.diff(u, t, 2) + 2 * g * sp.diff(u, t)
                 - c**2 * lap(u)),
    "balok": (sp.sin(k * x) * sp.cos(sp.sqrt(D) * k**2 * t),
              lambda u: sp.diff(u, t, 2) + D * sp.diff(u, x, 4)),
    "KdV": (c / 2 * sech(sp.sqrt(c) / 2 * (x - c * t))**2,
            lambda u: sp.diff(u, t) + 6 * u * sp.diff(u, x)
            + sp.diff(u, x, 3)),
    "sine-Gordon kink": (
        4 * sp.atan(sp.exp((x - m * t) / sp.sqrt(1 - m**2))),
        lambda u: sp.diff(u, t, 2) - lap(u) + sp.sin(u)),
    "breather": (4 * sp.atan(p * sp.sin(m * t) / m * sech(p * x)),
                 lambda u: sp.diff(u, t, 2) - lap(u) + sp.sin(u)),
    "bola": (sp.exp(-(r - c * t)**2) / r,
             lambda u: sp.diff(u, t, 2)
             - c**2 * sp.diff(r**2 * sp.diff(u, r), r) / r**2)}

def bebas(u, v=0):
    """Residu i u_t = -u_xx / 2 + v u."""
    return sp.I * sp.diff(u, t) + lap(u) / 2 - v * u

fasa = -k * x * sp.sin(t) + k**2 / 4 * sp.sin(2 * t) - t / 2
schrodinger = {
    "paket Gauss": (
        sp.exp(sp.I * (k * x - k**2 * t / 2))
        * sp.exp(-(x - k * t)**2 / (2 * (1 + sp.I * t)))
        / sp.sqrt(1 + sp.I * t), bebas),
    "koheren": (sp.exp(-(x - k * sp.cos(t))**2 / 2 + sp.I * fasa),
                lambda u: bebas(u, x**2 / 2)),
    "soliton NLS": (
        k * sech(k * (x - c * t))
        * sp.exp(sp.I * (c * x + (k**2 - c**2) * t / 2)),
        lambda u: bebas(u, -u * sp.conjugate(u)))}

def navier_stokes(psi):
    """Residu omega_t + u . grad omega - D lap omega."""
    w = -lap(psi)
    return (panas(w) + sp.diff(psi, y) * sp.diff(w, x)
            - sp.diff(psi, x) * sp.diff(w, y))

persegi = sp.sin(2 * sp.pi * x) * sp.sin(3 * sp.pi * y)
fluida = {
    "panas persegi": (persegi * sp.exp(-13 * D * sp.pi**2 * t), panas),
    "membran persegi": (
        persegi * sp.cos(c * sp.pi * sp.sqrt(13) * t),
        lambda u: sp.diff(u, t, 2) - c**2 * lap(u)),
    "panas silinder": (
        sp.besselj(0, k * r) * sp.sin(a * z)
        * sp.exp(-D * (k**2 + a**2) * t),
        lambda u: sp.diff(u, t) - D * (lap_polar(u) + sp.diff(u, z, 2))),
    "Laplace kotak": (sp.sin(k * x) * sp.sinh(k * y), lap),
    "potensial silinder": ((r - 1 / r) * sp.sin(th)
                           + sp.log(r) / 3, lap_polar),
    "Poiseuille": ((1 - r**2) / 4, lambda u: lap_polar(u) + 1),
    "Taylor-Green": (sp.sin(x) * sp.sin(y) * sp.exp(-2 * D * t),
                     navier_stokes)}

titik = [{x: sp.Rational(3, 10) + j * sp.Rational(1, 7),
          y: sp.Rational(1, 5) + j * sp.Rational(1, 9),
          z: sp.Rational(2, 5) - j * sp.Rational(1, 8),
          t: sp.Rational(1, 2) + j * sp.Rational(1, 3),
          r: sp.Rational(3, 5) + j * sp.Rational(1, 6),
          th: sp.Rational(1, 3) + j} for j in range(3)]
for judul, daftar in (("parabolik", parabolik), ("reaksi", reaksi),
                      ("gelombang", gelombang),
                      ("Schrodinger", schrodinger),
                      ("2D dan 3D", fluida)):
    print(judul)
    for nama, (u, residu) in daftar.items():
        ekspresi = residu(u)
        besar = max(abs(sp.N(ekspresi.subs(q), 30)) for q in titik)
        print(f"  {nama:19s} "
              + ("cocok" if besar < 1e-25 else f"SALAH: {besar}"))
