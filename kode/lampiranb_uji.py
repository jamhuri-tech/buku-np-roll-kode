import warnings
import numpy as np
from scipy.integrate import solve_ivp

def coba(judul, f, *posisi, **opsi):
    """Jalankan solve_ivp; cetak peringatan, galat, atau statusnya."""
    with warnings.catch_warnings(record=True) as daftar:
        warnings.simplefilter("always")
        try:
            sol = solve_ivp(f, *posisi, **opsi)
            hasil = (f"status {sol.status}, t = {sol.t[-1]:.4g}, "
                     f"y = {np.round(sol.y[:, -1], 4)}")
        except Exception as e:
            hasil = f"{type(e).__name__}: {e}"
    print(f"[{judul}]")
    for w in daftar[:1]:
        print(f"  {w.category.__name__}: {str(w.message)[:60]}")
    for i in range(0, min(len(hasil), 134), 67):
        print("  " + hasil[i:i + 67].strip())

def luruh(t, y, c=1.0):
    return -c * y

def putar(t, y):
    return 1j * y

def ledak(t, y):
    return y**2

y0 = np.array([1.0])
coba("args bukan tuple", luruh, (0, 1), y0, args=(2.0))
coba("t_eval di luar selang", luruh, (0, 1), y0, t_eval=[0.5, 1.1])
coba("y0 dua dimensi", luruh, (0, 1), np.ones((2, 2)))
coba("y0 real, f kompleks", putar, (0, np.pi), y0)
coba("y0 kompleks", putar, (0, np.pi), y0 + 0j)
coba("LSODA, y0 kompleks", putar, (0, 1), y0 + 0j, method="LSODA")
coba("argumen tidak dikenal", luruh, (0, 1), y0, toleransi=1e-6)
coba("rtol terlalu kecil", luruh, (0, 1), y0, rtol=1e-16)
coba("solusi meledak di t = 1", ledak, (0, 2), y0)

def pulsa(t, y):
    """Sumber singkat di sekitar t = 50, lebar 0.05."""
    return np.array([np.exp(-((t - 50) / 0.05)**2)])

eksak = 0.05 * np.sqrt(np.pi)
print(f"\nsumber singkat: y(100) eksak {eksak:.6f}")
for opsi in ({}, {"max_step": 0.05}):
    sol = solve_ivp(pulsa, (0, 100), [0.0], rtol=1e-8, atol=1e-10,
                    **opsi)
    print(f"  {str(opsi):20s} y = {sol.y[0, -1]:.6f}, nfev {sol.nfev}")
