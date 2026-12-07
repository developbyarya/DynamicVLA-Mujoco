# Uji Kompresi Video Polarisasi (Tahap T8)

- Jumlah frame diuji: **50** (240×320)
- Lantai kuantisasi 8-bit (tanpa kompresi video): DoLP MAE = `0.00097`, AoLP MAE (DoLP>0.05) = `0.055°`
- Ambang derau sensor DoFP: DoLP MAE < `0.01500`, AoLP MAE < `2.000°`
- **Pengaturan terpilih**: `libx264_yuv444p_crf6` (147.70 KB/frame)

| Profil | Codec | pix_fmt | KB/frame | MAE DoLP | Galat AoLP (DoLP>0.05) | Lolos (< derau DoFP) |
| --- | --- | --- | --- | --- | --- | --- |
| `libsvtav1_yuv420p_crf30_default` | `libsvtav1` | `yuv420p` | 42.41 | 0.10162 | 14.140° | Tidak |
| `libsvtav1_yuv420p_crf15` | `libsvtav1` | `yuv420p` | 59.32 | 0.10033 | 13.871° | Tidak |
| `libx264_yuv444p_crf18` | `libx264` | `yuv444p` | 90.13 | 0.03314 | 1.975° | Tidak |
| `libx264_yuv444p_crf12` | `libx264` | `yuv444p` | 116.74 | 0.01963 | 1.089° | Tidak |
| `libx264_yuv444p_crf6` | `libx264` | `yuv444p` | 147.70 | 0.01038 | 0.561° | **YA** |
| `libx264_yuv444p_lossless` | `libx264` | `yuv444p` | 225.55 | 0.00219 | 0.123° | **YA** |
| `libx264rgb_lossless` | `libx264rgb` | `rgb24` | 225.62 | 0.00097 | 0.055° | **YA** |
| `libx265_yuv444p_crf10` | `libx265` | `yuv444p` | 123.63 | 0.02017 | 1.250° | Tidak |
