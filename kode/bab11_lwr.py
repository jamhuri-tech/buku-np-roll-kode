import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def q(rho):
    """Flux lalu lintas q = rho (1 - rho), v_maks = rho_maks = 1."""
    return rho * (1 - rho)

def godunov(rl, rr):
    """Flux Godunov LWR: min(permintaan kiri, pasokan kanan)."""
    permintaan = q(np.minimum(rl, 0.5))
    pasokan = q(np.maximum(rr, 0.5))
    return np.minimum(permintaan, pasokan)

def f(t, rho, dx, rho_masuk, k_lampu, merah):
    """LWR konservatif; masuk Dirichlet, keluar transmissive."""
    rp = np.roll(rho, -1)
    rp[-1] = rho[-1]                  # sel bayangan kanan: rho_N
    qh = godunov(rho, rp)             # qh[j] = q_{j+1/2}
    if merah:
        qh[k_lampu] = 0.0             # lampu merah: tidak ada flux
    qm = np.roll(qh, 1)
    qm[0] = godunov(rho_masuk, rho[0])    # q_{-1/2} dari data masuk
    return -(qh - qm) / dx

def ujung_antrean(x, rho, aras=0.7):
    """Sel pertama dari kiri dengan rho >= aras (interpolasi linier)."""
    j = np.nonzero(rho >= aras)[0][0]
    return x[j - 1] + (aras - rho[j - 1]) / (rho[j] - rho[j - 1]) * (
        x[j] - x[j - 1])

def antrean_teori(t, t_hijau=3.0, s=-0.4):
    """Posisi ujung belakang antrean (kejut) dari Rankine-Hugoniot."""
    if t <= t_hijau / 0.6:
        return 5.0 + s * t
    tau = t - t_hijau
    return 5.0 + 0.2 * tau - 2.4 * np.sqrt(tau / 2)

def fan(x, t, t_hijau=3.0):
    """Rarefaction di lampu sesudah hijau: rho = (1 - (x-5)/tau) / 2."""
    return np.clip(0.5 * (1 - (x - 5.0) / (t - t_hijau)), 0, 1)

L, rho_masuk, t_hijau, t_akhir = 10.0, 0.4, 3.0, 8.0
opsi = dict(method="RK45", rtol=1e-7, atol=1e-10)

def jalankan(N, t_eval1=None, t_eval2=None):
    """Fase merah 0 <= t <= t_hijau, lalu fase hijau sampai t_akhir."""
    dx = L / N
    x = (np.arange(N) + 0.5) * dx          # pusat sel
    k = N // 2 - 1                         # sisi sel x_{k+1/2} = 5
    rho0 = np.where(x < 5, rho_masuk, 0.0)
    s1 = solve_ivp(f, (0, t_hijau), rho0, t_eval=t_eval1,
                   args=(dx, rho_masuk, k, True), **opsi)
    s2 = solve_ivp(f, (t_hijau, t_akhir), s1.y[:, -1], t_eval=t_eval2,
                   args=(dx, rho_masuk, k, False), **opsi)
    return x, dx, s1, s2

print("    N   antrean t=3   t=5      t=8     fan L1(t=4.5)  neraca")
for N in (200, 400, 800):
    x, dx, s1, s2 = jalankan(N, t_eval2=[4.5, 5.0, t_akhir])
    xb = [ujung_antrean(x, s1.y[:, -1])] + [
        ujung_antrean(x, s2.y[:, k]) for k in (1, 2)]
    dalam = np.abs(x - 5) < 1.5
    e_fan = dx * np.abs(s2.y[dalam, 0] - fan(x[dalam], 4.5)).sum()
    neraca = dx * (s1.y[:, -1].sum() - s1.y[:, 0].sum()) - q(0.4) * 3
    print(f"  {N:3d}   {xb[0]:.4f}   {xb[1]:.4f}   {xb[2]:.4f}   "
          f"{e_fan:.2e}       {neraca:8.1e}")
print("  teori ", "   ".join(f"{antrean_teori(t):.4f}"
                            for t in (3.0, 5.0, 8.0)))

t1 = np.linspace(0, t_hijau, 61)
t2 = np.linspace(t_hijau, t_akhir, 101)
x, dx, s1, s2 = jalankan(400, t1, t2)
tt = np.concatenate([t1, t2[1:]])
rr = np.hstack([s1.y, s2.y[:, 1:]])
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.3))
pc = axs[0].pcolormesh(x, tt, rr.T, shading="auto", cmap="Reds",
                       vmin=0, vmax=1, rasterized=True)
axs[0].plot([antrean_teori(t) for t in tt], tt, "k--", lw=0.7)
axs[0].axhline(t_hijau, color="0.4", lw=0.5)
axs[0].set(xlabel="$x$", ylabel="$t$")
fig.colorbar(pc, ax=axs[0], label="$\\rho$", pad=0.02)
for k, (t, y) in enumerate(((3.0, s1.y[:, -1]), (4.5, s2.y[:, 30]),
                            (8.0, s2.y[:, -1]))):
    axs[1].plot(x, y, lw=0.8, color=f"C{k}", label=f"$t={t:g}$")
    if t > t_hijau:
        xa = np.linspace(5 - (t - t_hijau), 5 + (t - t_hijau), 50)
        xa = xa[xa > antrean_teori(t)]
        axs[1].plot(xa, fan(xa, t), "k--", lw=0.5)
axs[1].set(xlabel="$x$", ylabel="$\\rho$", xlim=(0, L), ylim=(-0.03, 1.2))
axs[1].legend(loc="upper right", handlelength=1.0)
fig.savefig("../gambar/bab11_lwr.pdf")
