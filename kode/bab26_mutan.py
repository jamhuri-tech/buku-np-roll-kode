import inspect
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

def hantu(u, sisi, h):
    """Ghost point grid sel: ("D", g), ("N", p), ("R", (b, u_inf))."""
    jenis, data = sisi
    if jenis == "D":
        return 2 * data - u
    if jenis == "N":
        return u + h * data
    b, u_inf = data[0] * h, data[1]
    return ((2 - b) * u + 2 * b * u_inf) / (2 + b)

def f(t, y, shape, h, v, r, koef, batas, s):
    """u_t = div(k grad u) - v . grad u + r u (1 - u) + s di balok."""
    u, bc = y.reshape(shape), batas(t)
    d = r * u * (1 - u) + s(t)
    for a in range(3):
        um, up = np.roll(u, 1, axis=a), np.roll(u, -1, axis=a)
        w = np.moveaxis(u, a, 0)
        np.moveaxis(um, a, 0)[0] = hantu(w[0], bc[2 * a], h[a])
        np.moveaxis(up, a, 0)[-1] = hantu(w[-1], bc[2 * a + 1], h[a])
        km = (koef(um) + koef(u)) / 2
        kp = (koef(up) + koef(u)) / 2
        d += (kp * (up - u) - km * (u - um)) / h[a]**2
        d -= v[a] * (up - um) / (2 * h[a])
    return d.ravel()

# Mutan: (nama, potongan asli, potongan pengganti)
mutan = [
    ("program asli", "", ""),
    ("tanda adveksi", "d -= v[a]", "d += v[a]"),
    ("adveksi beda maju", "(up - um) / (2 * h[a])", "(up - u) / h[a]"),
    ("langkah sumbu x saja", "/ h[a]**2", "/ h[0]**2"),
    ("k di titik, bukan sisi", "kp = (koef(up) + koef(u)) / 2",
     "kp = koef(u)"),
    ("Dirichlet ala titik", "2 * data - u", "data"),
    ("tanda data Neumann", "u + h * data", "u - h * data"),
    ("Robin: faktor 2 hilang", "2 * b * u_inf", "b * u_inf"),
    ("sisi plus = sisi minus", "bc[2 * a + 1]", "bc[2 * a]"),
    ("data batas beku", "batas(t)", "batas(0)"),
    ("rata-rata geometrik k", "(koef(up) + koef(u)) / 2",
     "np.sqrt(koef(up) * koef(u))"),
]

def rakit(asli, ganti):
    """Bangun f dari teks sumbernya setelah satu penggantian."""
    teks = inspect.getsource(hantu) + "\n" + inspect.getsource(f)
    if asli:
        assert teks.count(asli) == 1, asli
        teks = teks.replace(asli, ganti)
    ruang = {"np": np}
    exec(teks, ruang)
    return ruang["f"]

def manufaktur(rumus, koef, v, r):
    """u, tiga turunan pertama, dan sumber s sebagai fungsi NumPy."""
    X, t = sp.symbols("x y z"), sp.symbols("t")
    u = rumus(*X, t)
    s = sp.diff(u, t) - r * u * (1 - u) + sum(
        c * sp.diff(u, x) - sp.diff(koef(u) * sp.diff(u, x), x)
        for x, c in zip(X, v))
    return [sp.lambdify((*X, t), e, "numpy", cse=True)
            for e in (u, *[sp.diff(u, x) for x in X], s)]

def galat_akhir(fm, kasus, N, t_akhir):
    """Galat maksimum pada t_akhir di grid N^3 sel."""
    L, jenis, v, r, koef, (um, *du, sm) = kasus
    h = tuple(p / N for p in L)
    x = [(np.arange(N) + 0.5) * p for p in h]
    X = np.meshgrid(*x, indexing="ij", sparse=True)
    def batas(t):
        bc = []
        for m, tipe in enumerate(jenis):
            a, plus = divmod(m, 2)
            P = np.meshgrid(*[np.array([L[a] * plus]) if b == a
                              else x[b] for b in range(3)],
                            indexing="ij", sparse=True)
            g = np.broadcast_to(um(*P, t), [1 if b == a else N for b
                                            in range(3)]).squeeze(a)
            p = np.squeeze(du[a](*P, t) * (1 if plus else -1)
                           + 0 * um(*P, t), a)             # turunan luar
            bc.append(("D", g) if tipe == "D" else ("N", p)
                      if tipe == "N" else ("R", (2.0, g + p / 2.0)))
        return bc
    u0 = um(*X, 0.0) * np.ones((N, N, N))
    args = ((N, N, N), h, v, r, koef, batas, lambda t: sm(*X, t))
    sol = solve_ivp(fm, (0, t_akhir), u0.ravel(), t_eval=[t_akhir],
                    rtol=1e-7, atol=1e-9, args=args)
    return np.abs(sol.y[:, -1].reshape(u0.shape)
                  - um(*X, t_akhir)).max()

# Kasus lemah: kubus, u = e^{-3 pi^2 t} sin sin sin, tanpa v, r, k(u)
def rumus_lemah(x, y, z, t):
    p = sp.pi
    return (sp.exp(-3 * p**2 * t) * sp.sin(p * x) * sp.sin(p * y)
            * sp.sin(p * z))
satu = lambda u: 1 + 0 * u
lemah = ((1.0, 1.0, 1.0), "DDDDDD", (0, 0, 0), 0, satu,
         manufaktur(rumus_lemah, satu, (0, 0, 0), 0))

# Kasus kuat: balok, semua suku aktif, tiga jenis kondisi batas
def rumus_kuat(x, y, z, t):
    return (1 + sp.sin(2 * x + 3 * y + 1 + 4 * t) / 2
            + sp.cos(2 * z - x + 3 * t) / 2)
koef = lambda u: 1 + 0.3 * u**2
v, r = (4.0, -3.0, 2.0), 3.0
kuat = ((1.0, 0.8, 0.6), "DNRDNR", v, r, koef,
        manufaktur(rumus_kuat, koef, v, r))

def seragam(fm):
    """Uji satu evaluasi: u = 1 harus tetap diam."""
    n, h = (4, 5, 6), (0.25, 0.16, 0.1)
    bc = (("D", 1.0), ("N", 0.0), ("R", (2.0, 1.0)), ("D", 1.0),
          ("N", 0.0), ("R", (2.0, 1.0)))
    return np.abs(fm(0, np.ones(120), n, h, v, r, koef, lambda t: bc,
                     lambda t: 0.0)).max()

print("mutan                    seragam   sinus: galat  orde"
      "   kuat: galat  orde")
for nama, asli, ganti in mutan:
    fm = rakit(asli, ganti)
    teks = f"{nama:24s} {seragam(fm):7.1e}"
    for kasus, t_akhir in ((lemah, 0.02), (kuat, 0.04)):
        a, b = [galat_akhir(fm, kasus, N, t_akhir) for N in (8, 16)]
        teks += f"     {b:.1e}  {np.log2(a / b) + 0.0:5.2f}"
    print(teks)
