
## Diagnostic Artifacts (auto-generated)

- `artifacts/01_mimo_channel_and_svd.png` — 4x4 channel + SVD eigenmodes
- `artifacts/02_ls_vs_mmse_nmse.png` — LS vs MMSE NMSE (MMSE gain = +6.79 dB)
- `artifacts/03_16qam_constellation_svd_mmse.png` — 16-QAM constellations
- `artifacts/04_zf_vs_mmse_svd_ser_waterfall.png` — SER waterfall
- `artifacts/mimo_4x4_ofdm_rx_snr22db.cf32` — cf32 IQ capture (SHA-256: `fcf68be...`)
- `artifacts/diagnostics_summary.json` — full metrics + SHA-256 provenance

## Measured Results (SNR = 22 dB, Rank-3 SVD)

| Receiver | SER | EVM (%) |
|---|---|---|
| Uncompensated | 0.9368 | 209.59 |
| Zero-Forcing | 0.1104 | 26.76 |
| MMSE | 0.0939 | 22.14 |
| **Rank-3 SVD Precoded** | **0.000065** | **6.72** |
