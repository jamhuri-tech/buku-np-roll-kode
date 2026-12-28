import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg
import matplotlib.pyplot as plt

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

def lap3(u, h, bc):
    """Laplacian 7 titik; bc = (x-, x+, y-, y+, z-, z+).

    None: entri np.roll dibiarkan (periodik). Data batas: bilangan
    atau array 2D seukuran sisinya.
    """
    d = np.zeros_like(u)
    for axis in range(3):
        um, up = np.roll(u, 1, axis=axis), np.roll(u, -1, axis=axis)
        w = np.moveaxis(u, axis, 0)
        if bc[2 * axis] is not None:
            np.moveaxis(um, axis, 0)[0] = hantu(
                w[0], bc[2 * axis], h[axis])
        if bc[2 * axis + 1] is not None:
            np.moveaxis(up, axis, 0)[-1] = hantu(
                w[-1], bc[2 * axis + 1], h[axis])
        d += (um - 2 * u + up) / h[axis]**2
    return d

def nolkan(bc):
    """bc yang sama dengan semua data batas nol."""
    return tuple(None if s is None else
                 (s[0], (s[1][0], 0.0) if s[0] == "R" else 0.0)
                 for s in bc)

def matriks_1d(N, h, kiri, kanan):
    """Matriks turunan kedua satu sumbu, data batas nol (N >= 3)."""
    I = np.eye(N)
    T = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    for tepi, lawan, sisi in ((0, -1, kiri), (-1, 0, kanan)):
        if sisi is not None:
            T[tepi, lawan] = 0.0
            T[tepi, tepi] += hantu(1.0, sisi, h)
    return T / h**2

def matriks_3d(shape, h, bc):
    """Matriks sparse lap3: jumlah tiga perkalian Kronecker."""
    bc = nolkan(bc)
    I = [sparse.eye(n) for n in shape]
    T = [sparse.csr_matrix(matriks_1d(shape[a], h[a], *bc[2*a:2*a+2]))
         for a in range(3)]
    return (sparse.kron(sparse.kron(T[0], I[1]), I[2])
            + sparse.kron(sparse.kron(I[0], T[1]), I[2])
            + sparse.kron(sparse.kron(I[0], I[1]), T[2])).tocsc()

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def poisson_cg(s, h, bc):
    """Selesaikan -lap3(u) = s dengan cg tanpa matriks."""
    n, bc0 = s.size, nolkan(bc)
    A = LinearOperator((n, n), dtype=float, matvec=lambda v:
                       -lap3(v.reshape(s.shape), h, bc0).ravel())
    b = s + lap3(np.zeros_like(s), h, bc)            # pindahkan data
    langkah = []
    v, info = cg(A, b.ravel(), rtol=1e-11, maxiter=5000,
                 callback=lambda w: langkah.append(1))
    assert info == 0
    return v.reshape(s.shape), len(langkah)

# 1) Matriks sama dengan np.roll untuk campuran jenis batas
rng = np.random.default_rng(1)
shape, h = (5, 6, 7), (0.2, 0.3, 0.1)
kasus = {"DDDDDD": (("D", 0.0),) * 6,
         "NNNNNN": (("N", 0.0),) * 6,
         "PPDNRD": (None, None, ("D", 0.0), ("N", 0.0),
                    ("R", (2.0, 0.0)), ("D", 0.0)),
         "periodik": (None,) * 6}
u = rng.standard_normal(shape)
print("batas      matriks vs lap3   simetri")
for nama, bc in kasus.items():
    A = matriks_3d(shape, h, bc)
    beda = np.abs(A @ u.ravel() - lap3(u, h, bc).ravel()).max()
    print(f"{nama:9s}  {beda * 0.01:.0e}            "
          f"{abs(A - A.T).max():.0e}")

# 2) Neraca: jumlah lap3 = flux yang masuk lewat keenam sisi
p = [rng.standard_normal(np.delete(shape, a // 2)) for a in range(6)]
bc = tuple(("N", q) for q in p)
isi = lap3(u, h, bc).sum() * np.prod(h)
luas = [np.prod(np.delete(h, a // 2)) for a in range(6)]
masuk = sum(q.sum() * w for q, w in zip(p, luas))
print(f"jumlah lap3 = {isi:.12f}, flux masuk = {masuk:.12f}")

# 3) Tiga jenis batas dengan data yang berubah di setiap sisi
sol = lambda x, y, z: np.exp(x + y / 2) * np.sin(z + x * y)

def turunan(x, y, z):
    """Gradien sol."""
    e, a = np.exp(x + y / 2), z + x * y
    return (e * (np.sin(a) + y * np.cos(a)),
            e * (np.sin(a) / 2 + x * np.cos(a)), e * np.cos(a))

def lap_sol(x, y, z):
    """Laplacian sol."""
    e, a = np.exp(x + y / 2), z + x * y
    return e * ((1.25 - x**2 - y**2 - 1) * np.sin(a)
                + (2 * y + x) * np.cos(a))

def data_batas(jenis, x, y, z, L):
    """Enam entri bc dari sol; jenis: string enam huruf D, N, R."""
    bc = []
    for a in range(6):
        axis, luar = a // 2, a % 2
        t = [q for q in np.meshgrid(x, y, z, indexing="ij")]
        t = [np.moveaxis(q, axis, 0)[0].copy() for q in t]
        t[axis][:] = L[axis] * luar
        un = (2 * luar - 1) * turunan(*t)[axis]
        if jenis[a] == "D":
            bc.append(("D", sol(*t)))
        elif jenis[a] == "N":
            bc.append(("N", un))
        else:                                 # u_inf = u + u_n / beta
            bc.append(("R", (2.0, sol(*t) + un / 2.0)))
    return tuple(bc)

L = (1.0, 1.5, 0.5)
print("Poisson di kotak 1 x 1.5 x 0.5, galat maks (iterasi cg)")
print("  N    titik   DDDDDD           DNDNDN           DNRDNR"
      "           sisi z- salah")
semua, rms = [], []
for N in (8, 16, 32, 64):
    n = (N, 3 * N // 2, N // 2)
    (x, hx), (y, hy), (z, hz) = [grid_sel(n[a], 0, L[a])
                                 for a in range(3)]
    h = (hx, hy, hz)
    X = np.meshgrid(x, y, z, indexing="ij")
    teks, baris, akar = f"{N:4d} {np.prod(n):8d}  ", [], []
    for jenis in ("DDDDDD", "DNDNDN", "DNRDNR", "salah"):
        bc = data_batas(jenis.replace("salah", "DDDDDD"), x, y, z, L)
        if jenis == "salah":                  # satu nilai untuk sisi z-
            bc = bc[:4] + (("D", bc[4][1].mean()),) + bc[5:]
        v, it = poisson_cg(-lap_sol(*X), h, bc)
        baris.append(np.abs(v - sol(*X)).max())
        akar.append(np.sqrt(np.mean((v - sol(*X))**2)))
        teks += f" {baris[-1]:.2e} ({it:3d}) "
    print(teks)
    semua.append(baris)
    rms.append(akar)
for nama, g in (("maks", np.array(semua)), ("rms ", np.array(rms))):
    print(f"orde {nama} (32 ke 64):", np.round(np.log2(g[-2] / g[-1]), 2))

# 4) Letak galat: irisan z = h/2, batas DDDDDD, N = 32
n = (32, 48, 16)
(x, hx), (y, hy), (z, hz) = [grid_sel(n[a], 0, L[a]) for a in range(3)]
X = np.meshgrid(x, y, z, indexing="ij")
bc = data_batas("DDDDDD", x, y, z, L)
v, it = poisson_cg(-lap_sol(*X), (hx, hy, hz), bc)
fig, ax = plt.subplots(1, 2, figsize=(4.843, 2.6))
for a, w, judul in ((ax[0], v[:, :, 0], "$u$"),
                    (ax[1], np.abs(v - sol(*X))[:, :, 0] / hx**2,
                     r"$|\mathrm{galat}|/h^2$")):
    c = a.pcolormesh(x, y, w.T, shading="nearest", rasterized=True)
    a.set(xlabel="$x$", ylabel="$y$", title=judul, aspect="equal")
    fig.colorbar(c, ax=a)
fig.savefig("../gambar/bab24_batas.pdf")
