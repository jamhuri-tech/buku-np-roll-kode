# Kode buku *Solusi Numerik Persamaan Diferensial Parsial dengan Metode Garis*

Repositori ini memuat semua program yang tercetak di buku **Solusi Numerik
Persamaan Diferensial Parsial dengan Metode Garis: Komputasi dengan Python dan
SciPy** karya Mohammad Jamhuri (edisi pertama, Desember 2026). Turunan ruang
dihitung dengan `np.roll`, dan waktu diintegrasikan dengan `solve_ivp`.

Setiap program berdiri sendiri: satu file memuat semua `import` dan fungsi yang
diperlukannya.

## Mengunduh

Pilih **Code → Download ZIP** di halaman ini, atau:

```bash
git clone https://github.com/jamhuri-tech/buku-np-roll-kode.git
cd buku-np-roll-kode
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Menjalankan

Jalankan program dari dalam folder `kode/`, supaya pengaturan gambarnya terbaca:

```bash
cd kode
python bab01_panas_periodik.py
```

Gambar tersimpan sebagai PDF di folder `gambar/`, dan animasi di `animasi/`.

**Tanpa LaTeX.** Tulisan di gambar buku dibuat dengan LaTeX. Jika LaTeX tidak
terpasang, pakai pengaturan penggantinya sekali saja:

```bash
cp matplotlibrc-tanpa-latex matplotlibrc
```

Beberapa label lalu menampilkan perintah LaTeX apa adanya, misalnya `\texttt{...}`.
Isi gambarnya tidak berubah.

## Isi folder

- `kode/babNN_nama.py`: program untuk Bab NN; `kode/lampiranx_nama.py` untuk lampiran.
- `kode/keluaran/`: keluaran teks setiap program seperti yang tercetak di buku.

Angka di komputer lain dapat sedikit berbeda, terutama waktu hitung, digit akhir
galat, dan `nfev`. Program di buku dijalankan dengan SciPy 1.13 dan 1.15.

**Versi pustaka.** Pakai Python 3.10 atau lebih baru dengan NumPy 2.0 dan SciPy
1.15 atau lebih baru. Sebagian besar program juga berjalan di versi yang lebih
lama, tetapi beberapa memakai fasilitas NumPy 2.0 (misalnya `np.trapezoid`) atau
SciPy 1.15 (misalnya `sph_harm_y` di Bab 23).

## Daftar program

| Bab | Judul | Program |
|---|---|---|
| 1 | Method of Lines dan Gagasan `np.roll` | [`dirichlet`](kode/bab01_dirichlet.py), [`laplace2d`](kode/bab01_laplace2d.py), [`matriks_geser`](kode/bab01_matriks_geser.py), [`panas_periodik`](kode/bab01_panas_periodik.py) |
| 2 | Python Secukupnya | [`animasi`](kode/bab02_animasi.py), [`ivp_dasar`](kode/bab02_ivp_dasar.py), [`ivp_events`](kode/bab02_ivp_events.py), [`ivp_kompleks`](kode/bab02_ivp_kompleks.py), [`numpy_dasar`](kode/bab02_numpy_dasar.py), [`reshape2d`](kode/bab02_reshape2d.py), [`roll_rinci`](kode/bab02_roll_rinci.py), [`ruangwaktu`](kode/bab02_ruangwaktu.py) |
| 3 | Kamus Finite Difference dengan `np.roll` | [`kamus1d`](kode/bab03_kamus1d.py), [`manufaktur`](kode/bab03_manufaktur.py), [`operator2d`](kode/bab03_operator2d.py), [`transport_orde`](kode/bab03_transport_orde.py) |
| 4 | Kondisi Batas: Putar lalu Koreksi | [`campuran2d`](kode/bab04_campuran2d.py), [`dirichlet_waktu`](kode/bab04_dirichlet_waktu.py), [`orde`](kode/bab04_orde.py), [`robin`](kode/bab04_robin.py), [`terisolasi`](kode/bab04_terisolasi.py) |
| 5 | Stiffness, Jacobian, dan Pemilihan Metode | [`eigen`](kode/bab05_eigen.py), [`metode`](kode/bab05_metode.py), [`padat`](kode/bab05_padat.py), [`pola`](kode/bab05_pola.py), [`turing`](kode/bab05_turing.py) |
| 6 | Persamaan Transport | [`kecepatan`](kode/bab06_kecepatan.py), [`konstan`](kode/bab06_konstan.py), [`masuk_keluar`](kode/bab06_masuk_keluar.py), [`skema`](kode/bab06_skema.py) |
| 7 | Persamaan Panas dan Difusi | [`dt`](kode/bab07_dt.py), [`dx`](kode/bab07_dx.py), [`fourier`](kode/bab07_fourier.py), [`komposit`](kode/bab07_komposit.py), [`massa`](kode/bab07_massa.py), [`sumber`](kode/bab07_sumber.py), [`tangga`](kode/bab07_tangga.py) |
| 8 | Adveksi–Difusi dan Reaksi–Difusi | [`allen_cahn`](kode/bab08_allen_cahn.py), [`brusselator`](kode/bab08_brusselator.py), [`fhn`](kode/bab08_fhn.py), [`fisher`](kode/bab08_fisher.py), [`nagumo`](kode/bab08_nagumo.py), [`peclet`](kode/bab08_peclet.py), [`predator`](kode/bab08_predator.py), [`vektor`](kode/bab08_vektor.py) |
| 9 | Persamaan Gelombang | [`breather`](kode/bab09_breather.py), [`dalembert`](kode/bab09_dalembert.py), [`klein_gordon`](kode/bab09_klein_gordon.py), [`metode`](kode/bab09_metode.py), [`mode`](kode/bab09_mode.py), [`pantul`](kode/bab09_pantul.py), [`serap`](kode/bab09_serap.py), [`sine_gordon`](kode/bab09_sine_gordon.py), [`telegraf`](kode/bab09_telegraf.py) |
| 10 | Persamaan Orde Tinggi | [`balok`](kode/bab10_balok.py), [`cahn_hilliard`](kode/bab10_cahn_hilliard.py), [`ch2d`](kode/bab10_ch2d.py), [`kdv`](kode/bab10_kdv.py), [`kdv_dua`](kode/bab10_kdv_dua.py), [`ks`](kode/bab10_ks.py) |
| 11 | Hukum Kekekalan Tak Linier dan Gelombang Kejut | [`airdangkal`](kode/bab11_airdangkal.py), [`flux`](kode/bab11_flux.py), [`inviscid`](kode/bab11_inviscid.py), [`lwr`](kode/bab11_lwr.py), [`muscl`](kode/bab11_muscl.py), [`viskos`](kode/bab11_viskos.py) |
| 12 | Persamaan Schrödinger | [`bebas`](kode/bab12_bebas.py), [`metode`](kode/bab12_metode.py), [`nls`](kode/bab12_nls.py), [`nls_dua`](kode/bab12_nls_dua.py), [`osilator`](kode/bab12_osilator.py), [`terobosan`](kode/bab12_terobosan.py) |
| 13 | Masalah Nilai Batas Satu Dimensi | [`bratu`](kode/bab13_bratu.py), [`iterasi`](kode/bab13_iterasi.py), [`konveksi`](kode/bab13_konveksi.py), [`krylov`](kode/bab13_krylov.py), [`transien`](kode/bab13_transien.py) |
| 14 | Masalah Nilai Eigen | [`balok`](kode/bab14_balok.py), [`laplace2d`](kode/bab14_laplace2d.py), [`sturm`](kode/bab14_sturm.py), [`sumur`](kode/bab14_sumur.py), [`tali`](kode/bab14_tali.py) |
| 15 | Operator 2D dengan `np.roll` | [`batas`](kode/bab15_batas.py), [`lap9`](kode/bab15_lap9.py), [`panas`](kode/bab15_panas.py), [`pola`](kode/bab15_pola.py), [`sumbu`](kode/bab15_sumbu.py), [`visual`](kode/bab15_visual.py) |
| 16 | Panas dan Reaksi–Difusi 2D | [`allen_cahn`](kode/bab16_allen_cahn.py), [`dirichlet`](kode/bab16_dirichlet.py), [`fluks`](kode/bab16_fluks.py), [`gray_scott`](kode/bab16_gray_scott.py), [`sirip`](kode/bab16_sirip.py), [`turing`](kode/bab16_turing.py) |
| 17 | Adveksi dan Gelombang 2D | [`airdangkal`](kode/bab17_airdangkal.py), [`membran`](kode/bab17_membran.py), [`miring`](kode/bab17_miring.py), [`pulsa`](kode/bab17_pulsa.py), [`rotasi`](kode/bab17_rotasi.py), [`tsunami`](kode/bab17_tsunami.py) |
| 18 | Aliran Fluida 2D Periodik | [`arakawa`](kode/bab18_arakawa.py), [`geser`](kode/bab18_geser.py), [`jalan`](kode/bab18_jalan.py), [`poisson`](kode/bab18_poisson.py), [`taylor_green`](kode/bab18_taylor_green.py), [`turbulensi`](kode/bab18_turbulensi.py) |
| 19 | Poisson, Laplace, dan Helmholtz 2D | [`aliran`](kode/bab19_aliran.py), [`gelombang`](kode/bab19_gelombang.py), [`kotak`](kode/bab19_kotak.py), [`muatan`](kode/bab19_muatan.py), [`multigrid`](kode/bab19_multigrid.py), [`penyelesai`](kode/bab19_penyelesai.py), [`rongga`](kode/bab19_rongga.py) |
| 20 | Domain Tidak Persegi dengan Masker | [`domain_l`](kode/bab20_domain_l.py), [`hamburan`](kode/bab20_hamburan.py), [`kental`](kode/bab20_kental.py), [`lingkaran`](kode/bab20_lingkaran.py), [`pelat`](kode/bab20_pelat.py), [`potensial`](kode/bab20_potensial.py), [`silinder`](kode/bab20_silinder.py) |
| 21 | Koordinat Polar | [`aliran`](kode/bab21_aliran.py), [`cincin`](kode/bab21_cincin.py), [`kaku`](kode/bab21_kaku.py), [`laplace`](kode/bab21_laplace.py), [`membran`](kode/bab21_membran.py), [`panas`](kode/bab21_panas.py), [`pusat`](kode/bab21_pusat.py) |
| 22 | Koordinat Silinder | [`dinding`](kode/bab22_dinding.py), [`dispersi`](kode/bab22_dispersi.py), [`graetz`](kode/bab22_graetz.py), [`obor`](kode/bab22_obor.py), [`pejal`](kode/bab22_pejal.py), [`pipa`](kode/bab22_pipa.py), [`tiga_d`](kode/bab22_tiga_d.py), [`vorteks`](kode/bab22_vorteks.py) |
| 23 | Koordinat Bola | [`difusi`](kode/bab23_difusi.py), [`dingin`](kode/bab23_dingin.py), [`gelombang`](kode/bab23_gelombang.py), [`iklim`](kode/bab23_iklim.py), [`kutub`](kode/bab23_kutub.py), [`pejal`](kode/bab23_pejal.py), [`permukaan`](kode/bab23_permukaan.py), [`putar`](kode/bab23_putar.py), [`sinar`](kode/bab23_sinar.py) |
| 24 | Operator 3D dan Kinerja | [`batas`](kode/bab24_batas.py), [`implisit`](kode/bab24_implisit.py), [`krylov`](kode/bab24_krylov.py), [`lap7`](kode/bab24_lap7.py), [`mode`](kode/bab24_mode.py), [`panas`](kode/bab24_panas.py), [`ukuran`](kode/bab24_ukuran.py), [`visual`](kode/bab24_visual.py) |
| 25 | Contoh 3D | [`balok`](kode/bab25_balok.py), [`bebas`](kode/bab25_bebas.py), [`dengung`](kode/bab25_dengung.py), [`keping`](kode/bab25_keping.py), [`muatan`](kode/bab25_muatan.py), [`ruang`](kode/bab25_ruang.py), [`turing`](kode/bab25_turing.py) |
| 26 | Verifikasi dan Kinerja | [`layak`](kode/bab26_layak.py), [`merosot`](kode/bab26_merosot.py), [`mutan`](kode/bab26_mutan.py), [`profil`](kode/bab26_profil.py), [`richardson`](kode/bab26_richardson.py), [`ruangwaktu`](kode/bab26_ruangwaktu.py), [`salinan`](kode/bab26_salinan.py), [`sympy2d`](kode/bab26_sympy2d.py) |
| 27 | Batas Metode dan Langkah Selanjutnya | [`chebyshev`](kode/bab27_chebyshev.py), [`euler`](kode/bab27_euler.py), [`fem`](kode/bab27_fem.py), [`mulus`](kode/bab27_mulus.py), [`petakan`](kode/bab27_petakan.py), [`rongga`](kode/bab27_rongga.py), [`spektral`](kode/bab27_spektral.py) |
| Lampiran A | Kamus `np.roll` | [`batas`](kode/lampirana_batas.py), [`simbol`](kode/lampirana_simbol.py) |
| Lampiran B | Ringkasan `solve_ivp` | [`templat`](kode/lampiranb_templat.py), [`uji`](kode/lampiranb_uji.py) |
| Lampiran C | Solusi Eksak dan Besaran Kekal | [`katalog`](kode/lampiranc_katalog.py), [`kekal`](kode/lampiranc_kekal.py) |
| Lampiran D | Kumpulan Fungsi Siap Salin | [`aliran`](kode/lampirand_aliran.py), [`batas`](kode/lampirand_batas.py), [`kekal`](kode/lampirand_kekal.py), [`koordinat`](kode/lampirand_koordinat.py), [`solver`](kode/lampirand_solver.py), [`turunan`](kode/lampirand_turunan.py) |

## Lisensi

Program di repositori ini berlisensi [MIT](LICENSE): boleh dipakai, diubah, dan
disebarkan asalkan pemberitahuan hak ciptanya tetap disertakan. Lisensi ini tidak
mencakup teks dan gambar di bukunya.
