# Uji Kompresi Video Polarisasi (Tahap T8)

- Jumlah frame diuji: **20** (240×320)
- Lantai kuantisasi 8-bit (tanpa kompresi video): DoLP MAE = `0.00097`, AoLP MAE (DoLP>0.05) = `0.055°`
- Ambang derau sensor DoFP: DoLP MAE < `0.06587`, AoLP MAE < `19.083°`
- **Pengaturan terpilih**: `libx264_yuv444p_crf18` (90.28 KB/frame)

| Profil | Codec | pix_fmt | KB/frame | MAE DoLP | Galat AoLP (DoLP>0.05) | Lolos (< derau DoFP) |
| --- | --- | --- | --- | --- | --- | --- |
| `libsvtav1_yuv420p_crf30_default` | `libsvtav1` | `yuv420p` | 42.20 | 0.10161 | 14.312° | Tidak |
| `libsvtav1_yuv420p_crf15` | `libsvtav1` | `yuv420p` | 59.33 | 0.10040 | 14.052° | Tidak |
| `libx264_yuv444p_crf18` | `libx264` | `yuv444p` | 90.28 | 0.03311 | 1.976° | **YA** |
| `libx264_yuv444p_crf12` | `libx264` | `yuv444p` | 116.98 | 0.01962 | 1.090° | **YA** |
| `libx264_yuv444p_crf6` | `libx264` | `yuv444p` | 148.01 | 0.01038 | 0.562° | **YA** |
| `libx264_yuv444p_lossless` | `libx264` | `yuv444p` | 225.61 | 0.00219 | 0.123° | **YA** |
| `libx264rgb_lossless` | `libx264rgb` | `rgb24` | 225.67 | 0.00097 | 0.055° | **YA** |
| `libx265_yuv444p_crf10` | `libx265` | `yuv444p` | 124.57 | 0.01975 | 1.221° | **YA** |
