import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import spsolve
from scipy.special import j0, j1, jn_zeros, jv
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

def lap_silinder(u, r, dr, dz, bc):
    """Laplacian silinder; u berukuran (N, Nz) atau (N, Nt, Nz).

    bc = (dalam, luar, bawah, atas). None: entri np.roll dibiarkan,
    yaitu sumbu untuk dalam dan periodik untuk bawah dan atas.
    """
    um, up = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    zm, zp = np.roll(u, 1, axis=-1), np.roll(u, -1, axis=-1)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    if bc[2] is not None:
        zm[..., 0] = hantu(u[..., 0], bc[2], dz)
    if bc[3] is not None:
        zp[..., -1] = hantu(u[..., -1], bc[3], dz)
    r = r.reshape(-1, *[1] * (u.ndim - 1))
    d = ((r + dr / 2) * (up - u) - (r - dr / 2) * (u - um)) / r / dr**2
    d = d + (zm - 2 * u + zp) / dz**2
    if u.ndim == 3:
        dt = 2 * np.pi / u.shape[1]
        d = d + (np.roll(u, 1, axis=1) - 2 * u
                 + np.roll(u, -1, axis=1)) / (r * dt)**2
    return d

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def matriks_polar(r, dr, Nt, bc):
    """Matriks sparse lap_polar dengan data batas nol."""
    nol = [None if s is None else
           (s[0], (s[1][0], 0.0) if s[0] == "R" else 0.0) for s in bc]
    kiri, kanan = (r - dr / 2) / r, (r + dr / 2) / r
    d = np.outer(-kiri - kanan, np.ones(Nt))
    d[-1] += kanan[-1] * hantu(1.0, nol[1], dr)
    if nol[0] is not None:
        d[0] += kiri[0] * hantu(1.0, nol[0], dr)
    R = sparse.diags([kiri[1:], kanan[:-1]], [-1, 1]) / dr**2
    I = np.eye(Nt)
    T = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    T = sparse.csr_matrix(T) / (2 * np.pi / Nt)**2
    return (sparse.kron(R, sparse.eye(Nt))
            + sparse.diags(d.ravel() / dr**2)
            + sparse.kron(sparse.diags(1 / r**2), T)).tocsc()

def matriks_silinder(r, dr, Nt, Nz, dz, bc):
    """Matriks sparse lap_silinder, data batas nol; Nt = 1: (r, z)."""
    I = np.eye(Nz)
    Z = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    for tepi, lawan, sisi in ((0, -1, bc[2]), (-1, 0, bc[3])):
        if sisi is not None:
            nol = (sisi[1][0], 0.0) if sisi[0] == "R" else 0.0
            Z[tepi, lawan] = 0.0
            Z[tepi, tepi] += hantu(1.0, (sisi[0], nol), dz)
    P = matriks_polar(r, dr, Nt, bc[:2])
    return (sparse.kron(P, sparse.eye(Nz)) + sparse.kron(
        sparse.eye(r.size * Nt), sparse.csr_matrix(Z / dz**2))).tocsc()

def dorong(t, wo):
    """Gradien tekanan: tetap (wo = 0) atau berdenyut."""
    return 4.0 * np.cos(wo**2 * t)

def f(t, w, r, dr, dz, bc, wo):
    """w_t = g(t) + lap w untuk kecepatan aksial w(r, t)."""
    lap = lap_silinder(w[:, None], r, dr, dz, bc)[:, 0]
    return dorong(t, wo) + lap

def mulai(r, t):
    """Aliran dari keadaan diam dengan gradien tekanan tetap."""
    a = jn_zeros(0, 80)
    c = 8 / (a**3 * j1(a))
    return 1 - r**2 - (j0(np.outer(r, a)) * c) @ np.exp(-a**2 * t)

def denyut(r, wo):
    """Amplitudo kompleks aliran berdenyut (Womersley)."""
    s = np.exp(0.75j * np.pi) * wo
    return 4 / (1j * wo**2) * (1 - jv(0, s * r) / jv(0, s))

def debit(w, r, dr):
    """Volume per satuan waktu lewat penampang; w (..., N)."""
    return 2 * np.pi * dr * np.sum(w * r, axis=-1)

# 1) Dari diam sampai Hagen-Poiseuille
dz, bc = 1.0, (None, ("D", 0.0), None, None)     # Nz = 1: periodik
t = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 4.0])
print("aliran dari keadaan diam: galat maksimum w dan debit akhir")
print("   N    t = 0.05   t = 0.2    t = 4      debit      "
      "galat debit  orde")
lama = None
for N in (10, 20, 40, 80):
    r, dr = grid_sel(N, 0, 1)
    A = matriks_silinder(r, dr, 1, 1, dz, bc)
    sol = solve_ivp(f, (0, t[-1]), np.zeros(N), method="BDF", t_eval=t,
                    jac=A, rtol=1e-9, atol=1e-11,
                    args=(r, dr, dz, bc, 0.0))
    w = sol.y.T
    e = [np.abs(w[i] - mulai(r, t[i])).max() for i in (1, 3, 5)]
    q = debit(w[-1], r, dr)
    eq = abs(q / (np.pi / 2) - 1)
    o = "  - " if lama is None else f"{np.log2(lama / eq):.2f}"
    lama = eq
    print(f"  {N:3d}   {e[0]:.2e}   {e[1]:.2e}   {e[2]:.2e}   {q:.6f}   "
          f"{eq:.2e}     {o}")
tegangan = (w[-1][-1] - hantu(w[-1][-1], bc[1], dr)) / dr
print(f"tegangan geser di dinding: {tegangan:.6f} (eksak 2)")
w_mulai, r_mulai = w, r

# 2) Aliran berdenyut: solusi periodik langsung dan lewat solve_ivp
print("aliran berdenyut: galat relatif amplitudo kompleks (orde)")
print("   Wo    N = 20      N = 40             N = 80")
for wo in (1.0, 4.0, 13.0):
    e = []
    for N in (20, 40, 80):
        r, dr = grid_sel(N, 0, 1)
        A = matriks_silinder(r, dr, 1, 1, dz, bc)
        wk = spsolve(1j * wo**2 * sparse.eye(N, format="csc") - A,
                     4.0 * np.ones(N, dtype=complex))
        ref = denyut(r, wo)
        e.append(np.abs(wk - ref).max() / np.abs(ref).max())
    print(f"  {wo:4.1f}   {e[0]:.2e}    {e[1]:.2e} "
          f"({np.log2(e[0] / e[1]):.2f})    {e[2]:.2e} "
          f"({np.log2(e[1] / e[2]):.2f})")
hasil = {}
print("lewat solve_ivp dari keadaan diam, N = 80")
print("   Wo   periode   galat relatif   debit / tunak   terlambat")
for wo in (4.0, 13.0):
    periode = 2 * np.pi / wo**2
    fase = np.arange(0, 1, 0.125)
    n_p = int(np.ceil(2.0 / periode))
    sol = solve_ivp(f, (0, (n_p + 1) * periode), np.zeros(N),
                    method="BDF", t_eval=(n_p + fase) * periode, jac=A,
                    rtol=1e-8, atol=1e-11, max_step=periode / 20,
                    args=(r, dr, dz, bc, wo))
    ref = np.real(np.outer(np.exp(2j * np.pi * fase), denyut(r, wo)))
    hasil[wo] = sol.y.T
    qk = debit(denyut(r, wo), r, dr)
    e = np.abs(sol.y.T - ref).max() / np.abs(ref).max()
    print(f"  {wo:4.1f}     {n_p:3d}       {e:.1e}         "
          f"{abs(qk) / (np.pi / 2):.3f}          "
          f"{-np.degrees(np.angle(qk)):.0f} derajat")

fig, axs = plt.subplots(1, 3, figsize=(4.843, 2.4), sharey=True)
warna = plt.cm.viridis(np.linspace(0, 0.85, len(t)))
rr = np.r_[-r_mulai[::-1], r_mulai]
for v, w1 in zip(w_mulai, warna):
    axs[0].plot(np.r_[v[::-1], v], rr, color=w1)
axs[0].plot(1 - rr[::8]**2, rr[::8], "k.", ms=2.5)
axs[0].set(xlabel="$w$", ylabel="$r$", title="dari diam",
           xlim=(0, 1.05), ylim=(-1, 1),
           yticks=[-1, -0.5, 0, 0.5, 1], xticks=[0.25, 0.5, 0.75, 1])
for ax, wo in zip(axs[1:], (4.0, 13.0)):
    for k, v in enumerate(hasil[wo]):
        ax.plot(np.r_[v[::-1], v], rr, color=f"C{k}", lw=0.9)
    ax.axvline(0, color="0.6", lw=0.4)
    ax.set(xlabel="$w$", title=rf"$\mathrm{{Wo}}={wo:.0f}$")
fig.savefig("../gambar/bab22_pipa.pdf")
