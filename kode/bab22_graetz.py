import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.linalg import eig, eigh
from scipy.sparse.linalg import spsolve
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

def f(z, u, r, dr, bc):
    """(1 - r^2) u_z = u_rr + u_r / r; z berperan sebagai waktu."""
    lap = lap_silinder(u[:, None], r, dr, 1.0, bc)[:, 0]
    return lap / (1 - r**2)

def nusselt(u, r, dr, sisi):
    """Bilangan Nusselt dari array u (N, ...) dan data tepi luar."""
    luar = hantu(u[-1], sisi, dr)
    bobot = ((1 - r**2) * r).reshape(-1, *[1] * (u.ndim - 1))
    campur = np.sum(bobot * u, axis=0) / bobot.sum()
    dinding = (u[-1] + luar) / 2
    return 2 * (luar - u[-1]) / dr / (dinding - campur)

def nu_tunak(N, pe):
    """Nu jauh di hilir dari masalah nilai eigen; pe = inf: Graetz."""
    r, dr = grid_sel(N, 0, 1)
    A = matriks_polar(r, dr, 1, (None, ("D", 0.0))).toarray()
    w = np.diag(1 - r**2)
    if np.isinf(pe):
        akar = np.sqrt(r)
        S = -akar[:, None] * A / akar
        lam, V = eigh((S + S.T) / 2, w)
        return lam[0], nusselt(V[:, 0] / akar, r, dr, ("D", 0.0))
    I, O = np.eye(N), np.zeros((N, N))              # kuadratik di lam
    lam, V = eig(np.block([[O, I], [-A, -w]]),
                 np.block([[I, O], [O, I / pe**2]]))
    ok = (np.abs(lam.imag) < 1e-8) & (lam.real > 0)
    j = np.flatnonzero(ok)[np.argmin(lam.real[ok])]
    return lam[j].real, nusselt(V[:N, j].real, r, dr, ("D", 0.0))

# 1) Nu jauh di hilir
print("suhu dinding tetap, Pe besar")
print("   N    lambda_1    Nu          galat Nu   orde")
lam0, lama = 7.313586914, None
for N in (10, 20, 40, 80):
    lam, nu = nu_tunak(N, np.inf)
    e = abs(nu - lam0 / 2)
    o = "  - " if lama is None else f"{np.log2(lama / e):.2f}"
    lama = e
    print(f"  {N:3d}   {lam:.6f}    {nu:.6f}    {e:.2e}   {o}")

# 2) Melangkah ke arah z dengan solve_ivp
N = 80
r, dr = grid_sel(N, 0, 1)
z_ukur = np.geomspace(1e-3, 1.0, 40)
kurva = {}
for nama, sisi in (("suhu", ("D", 0.0)), ("flux", ("N", 1.0))):
    bc = (None, sisi, None, None)
    A = matriks_polar(r, dr, 1, bc[:2])
    u0 = np.ones(N) if nama == "suhu" else np.zeros(N)
    sol = solve_ivp(f, (0, 1), u0, method="BDF", t_eval=z_ukur,
                    jac=(sparse.diags(1 / (1 - r**2)) @ A).tocsc(),
                    rtol=1e-8, atol=1e-12, args=(r, dr, bc))
    kurva[nama] = nusselt(sol.y, r, dr, sisi)
    if nama == "flux":
        naik = np.sum((1 - r**2) * r * sol.y[:, -1]) * dr
leveque = 1.0767 * (z_ukur / 2)**(-1 / 3)
print("melangkah ke arah z, N = 80")
print("    z       Nu (suhu tetap)   Leveque   Nu (flux tetap)")
for i in (0, 8, 16, 24, 32, 39):
    print(f"  {z_ukur[i]:.4f}   {kurva['suhu'][i]:9.4f}       "
          f"{leveque[i]:8.4f}   {kurva['flux'][i]:9.4f}")
print(f"  acuan          {lam0 / 2:.4f}                    "
      f"{48 / 11:.4f}")
print(f"  flux tetap: kalor terbawa di z = 1 {naik:.6f} (eksak 1)")

# 3) Difusi aksial ikut dihitung: masalah (r, z) utuh
def dua_d(N, Nz, z0, z1, pe):
    """Keadaan tunak; dinding bersuhu 1 di z < 0 dan 0 di z > 0."""
    r, dr = grid_sel(N, 0, 1)
    z, dz = grid_sel(Nz, z0, z1)
    s = dz * pe                       # koordinat z dalam jari-jari
    bc = (None, ("D", 1.0 * (z < 0)), ("D", 1.0), ("N", 0.0))
    A = matriks_silinder(r, dr, 1, Nz, s, bc)
    b = lap_silinder(np.zeros((N, Nz)), r, dr, s, bc)
    I = np.eye(Nz)                    # u_z dengan beda sentral
    K = np.roll(I, -1, axis=0) - np.roll(I, 1, axis=0)
    K[0, -1], K[-1, 0] = 0.0, 0.0
    K[0, 0], K[-1, -1] = 1.0, 1.0    # ghost: 2 - u di kiri, u di kanan
    K = sparse.csr_matrix(K / (2 * dz))
    b[:, 0] += (1 - r**2) * 2.0 / (2 * dz)
    K = sparse.kron(sparse.diags(1 - r**2), K)
    return r, dr, z, spsolve((K - A).tocsc(), b.ravel()).reshape(N, Nz)

print("difusi aksial ikut dihitung, 5 jari-jari di hilir loncatan")
print("   Pe    Nu (r, z)   Nu (nilai eigen)   suhu campur di z = 0")
medan = {}
for pe in (1.0, 5.0, 20.0):
    r, dr, z, u = dua_d(32, 640, -5 / pe, 15 / pe, pe)
    medan[pe] = (r, z * pe, u)
    j = np.argmin(np.abs(z * pe - 5.0))
    bobot = (1 - r**2) * r
    campur = bobot @ u / bobot.sum()
    print(f"  {pe:4.0f}   {nusselt(u[:, j], r, dr, ('D', 0.0)):.5f}     "
          f"{nu_tunak(32, pe)[1]:.5f}            "
          f"{(campur[159] + campur[160]) / 2:.3f}")
print(f"  Pe = 0.01, nilai eigen: Nu = {nu_tunak(80, 0.01)[1]:.4f}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.4),
                        width_ratios=[1, 1.25])
axs[0].loglog(z_ukur, kurva["suhu"], "k-", label="suhu tetap")
axs[0].loglog(z_ukur, kurva["flux"], "C3-", label=r"\textit{flux} tetap")
axs[0].loglog(z_ukur, leveque, "C0--", label=r"L\'ev\^eque")
axs[0].set(xlabel=r"$z/\mathrm{Pe}$", ylabel=r"$\mathrm{Nu}$",
           ylim=(2, 20), yticks=[2, 5, 10, 20],
           yticklabels=["2", "5", "10", "20"])
axs[0].minorticks_off()
axs[0].legend(loc="upper right")
axs[1].axis("off")
for k, pe in enumerate((1.0, 5.0, 20.0)):
    ax = axs[1].inset_axes([0, 0.7 - 0.35 * k, 1, 0.26])
    r, z, u = medan[pe]
    pc = ax.pcolormesh(z, np.r_[-r[::-1], r], np.r_[u[::-1], u],
                       cmap="magma", vmin=0, vmax=1, shading="gouraud",
                       rasterized=True)
    ax.axvline(0, color="w", lw=0.6, ls="--")
    ax.set(xlim=(-3, 9), yticks=[-1, 0, 1], ylabel="$r$")
    ax.text(8.7, 0.35, rf"$\mathrm{{Pe}}={pe:.0f}$", color="w",
            ha="right")
    if k < 2:
        ax.set_xticklabels([])
ax.set_xlabel("$z$ (jari-jari)")
fig.colorbar(pc, ax=axs[1], label="$u$", shrink=0.9)
fig.savefig("../gambar/bab22_graetz.pdf")
