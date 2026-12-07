# Validasi Proxy Polarisasi vs Mitsuba 3 (Tahap T5)

- Varian Mitsuba: `cuda_ad_spectral_polarized` (`spp=128`)
- Mesh uji: `2-bottle3, 38-glass5`
- HDRI: `assets/hdri/studio_small_09_1k.exr`
- Jumlah frame: **24**
- Konvensi frame Stokes: Stokes Mitsuba (+Y ke atas) dikonversi ke frame citra `pol_proxy.py` (+v ke bawah) dengan `S2 -> -S2`.

## Asumsi & Keterbatasan Proxy (`pol_proxy.py`)
- Cahaya datang dianggap tak terpolarisasi (tidak memodelkan peta lingkungan terpolarisasi).
- Tidak memodelkan inter-refleksi antar-permukaan maupun refraksi multi-pantul di dalam kaca.
- Transmisi latar melalui kaca diperlakukan sebagai komponen tak terpolarisasi dengan bobot tetap `w_spec` di `config/materials.yaml`, sedangkan pada Mitsuba BSDF `dielectric` menghitung refraksi ganda + refleksi internal total (TIR) secara penuh.
- BSDF `diffuse` murni di Mitsuba 3 tidak memodelkan polarisasi difus (DoLP Mitsuba = 0 untuk `diffuse`), sementara `pol_proxy.py` menambahkan komponen polarisasi difus Fresnel (`diffuse_rho`) untuk permukaan dielektrik matte.

## Hasil Perbandingan pada Mask Objek

| Material | Frame | Mean DoLP (Proxy) | Mean DoLP (Mitsuba) | MAE DoLP (target < 0.05 matte/logam) | Galat AoLP (DoLP > 0.05) |
| --- | --- | --- | --- | --- | --- |
| `matte` | 7 | `0.0745` | `0.0000` | `0.0745` | N/A (DoLP Mitsuba <= 0.05) |
| `metal` | 8 | `0.0362` | `0.0389` | `0.0204` | `17.63°` |
| `glass` | 8 | `0.2925` | `0.1641` | `0.2266` | `34.84°` |
