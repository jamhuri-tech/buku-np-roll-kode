import numpy as np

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

def nolkan(bc):
    """bc yang sama dengan semua data batas nol."""
    return tuple(None if s is None else
                 (s[0], (s[1][0], 0.0) if s[0] == "R" else 0.0)
                 for s in bc)

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def matriks_1d(N, h, kiri, kanan):
    """Matriks turunan kedua satu sumbu, data batas nol (N >= 3)."""
    I = np.eye(N)
    T = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    for tepi, lawan, sisi in ((0, -1, kiri), (-1, 0, kanan)):
        if sisi is not None:
            T[tepi, lawan] = 0.0
            T[tepi, tepi] += hantu(1.0, sisi, h)
    return T / h**2

def geser_2d(u, s, axis, sisi, xs, ys, h):
    """np.roll(u, s, axis), lalu koreksi tepi yang datang dari batas.

    sisi: ("P", None) periodik; ("D", g) nilai u; ("N", p) turunan
    arah +x atau +y; ("R", (beta, u_inf)) dengan -u_n = beta (u -
    u_inf). g dan p: bilangan atau fungsi g(x, y). xs, ys: koordinat
    entri u. s = 1 tetangga minus (kiri, bawah), s = -1 tetangga plus.
    """
    v = np.roll(u, s, axis=axis)
    jenis, data = sisi
    if jenis == "P":
        return v
    tepi, cermin = (0, 1) if s == 1 else (-1, -2)
    w, u0 = np.moveaxis(v, axis, 0), np.moveaxis(u, axis, 0)
    c = (xs, ys)[axis]
    letak = c[tepi] - s * h if jenis == "D" else c[tepi]
    xb, yb = (letak, ys) if axis == 0 else (xs, letak)
    nilai = data(xb, yb) if callable(data) else data
    if jenis == "D":
        w[tepi] = nilai
    elif jenis == "N":
        w[tepi] = u0[cermin] - s * 2 * h * nilai
    else:
        beta, u_inf = data
        w[tepi] = u0[cermin] - 2 * h * beta * (u0[tepi] - u_inf)
    return v

def koreksi_batas_2d(u, x, y, bc):
    """Tetangga xm, xp, ym, yp dengan koreksi keempat sisi.

    bc = (kiri, kanan, bawah, atas); x, y: koordinat titik disimpan.
    """
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (geser_2d(u, 1, 0, bc[0], x, y, dx),
            geser_2d(u, -1, 0, bc[1], x, y, dx),
            geser_2d(u, 1, 1, bc[2], x, y, dy),
            geser_2d(u, -1, 1, bc[3], x, y, dy))

def diagonal_2d(u, x, y, bc):
    """Tetangga diagonal [xm ym, xm yp, xp ym, xp yp]: x dulu, lalu y."""
    dx, dy = x[1] - x[0], y[1] - y[0]
    hasil = []
    for s, sisi in ((1, bc[0]), (-1, bc[1])):
        v = geser_2d(u, s, 0, sisi, x, y, dx)
        xs = x - s * dx                      # letak entri v pada x
        hasil += [geser_2d(v, 1, 1, bc[2], xs, y, dy),
                  geser_2d(v, -1, 1, bc[3], xs, y, dy)]
    return hasil

def lap5_bc(u, x, y, bc):
    """Laplacian 5 titik dengan kondisi batas bc."""
    xm, xp, ym, yp = koreksi_batas_2d(u, x, y, bc)
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (xm - 2 * u + xp) / dx**2 + (ym - 2 * u + yp) / dy**2

def lap9_bc(u, x, y, bc):
    """Laplacian 9 titik kompak dengan kondisi batas bc, dx = dy."""
    h = x[1] - x[0]
    sisi = sum(koreksi_batas_2d(u, x, y, bc))
    sudut = sum(diagonal_2d(u, x, y, bc))
    return (4 * sisi + sudut - 20 * u) / (6 * h**2)

def uxx_sel(u, h, kiri, kanan):
    """u_xx pada grid sel dengan syarat (jenis, data) di kedua tepi."""
    um, up = np.roll(u, 1), np.roll(u, -1)
    um[0], up[-1] = hantu(u[0], kiri, h), hantu(u[-1], kanan, h)
    return (um - 2 * u + up) / h**2

def selesaikan(op, bentuk, s):
    """Selesaikan op(u) = s untuk op afin, lewat matriks padat."""
    n = np.prod(bentuk)
    b = op(np.zeros(bentuk)).ravel()
    A = np.column_stack([op(e.reshape(bentuk)).ravel() - b
                         for e in np.eye(n)])
    return np.linalg.solve(A, s.ravel() - b).reshape(bentuk)

def uji_sel(N, jenis):
    """u = exp(x) di (0, 1): tepi kiri Dirichlet, kanan menurut jenis."""
    x, h = grid_sel(N, 0.0, 1.0)
    e = np.e                      # u(1) = u_x(1) = e
    kanan = {"D": ("D", e), "N": ("N", e), "R": ("R", (2.0, 1.5 * e))}
    u = selesaikan(lambda u: uxx_sel(u, h, ("D", 1.0), kanan[jenis]),
                   (N,), np.exp(x))
    return np.abs(u - np.exp(x)).max()

def uji_titik(N, lap):
    """u = exp(x) sin y di persegi satuan; keempat sisi berbeda jenis."""
    h = 1 / N
    x, y = np.arange(1, N + 1) * h, np.arange(N) * h
    X, Y = np.meshgrid(x, y, indexing="ij")
    g = lambda x, y: np.exp(x) * np.sin(y)
    bc = (("D", g), ("N", g),
          ("N", lambda x, y: np.exp(x)), ("D", g))
    u = selesaikan(lambda u: lap(u, x, y, bc), X.shape, 0 * X)
    return np.abs(u - g(X, Y)).max()

for jenis in "DNR":
    e = [uji_sel(N, jenis) for N in (20, 40)]
    print(f"hantu, tepi {jenis}: {e[0]:.2e} {e[1]:.2e}"
          f"  orde {np.log2(e[0] / e[1]):.2f}")
for lap in (lap5_bc, lap9_bc):
    e = [uji_titik(N, lap) for N in (10, 20)]
    print(f"{lap.__name__}: {e[0]:.2e} {e[1]:.2e}"
          f"  orde {np.log2(e[0] / e[1]):.2f}")
N, h = 6, 0.1
sisi = ("R", (2.0, 5.0)), ("N", 3.0)
T = matriks_1d(N, h, *nolkan(sisi))
A = np.column_stack([uxx_sel(v, h, *nolkan(sisi)) for v in np.eye(N)])
print("matriks_1d sama dengan operatornya:", np.allclose(A, T))
