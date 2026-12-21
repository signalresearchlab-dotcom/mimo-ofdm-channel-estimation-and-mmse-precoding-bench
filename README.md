# 4x4 MIMO-OFDM Channel Estimation & MMSE Precoding Benchmark

Reference-grade benchmark for MIMO-OFDM physical layer validation:
**Correlated 4x4 Rayleigh channel · LS vs Bayesian MMSE channel estimation · ZF vs MMSE spatial equalization · Closed-Loop Rank-3 SVD precoding**.

## Key Results (SNR = 22 dB, 16-QAM, Rank-3 SVD)

| Metric | Uncompensated | ZF | MMSE | Rank-3 SVD |
|---|---|---|---|---|
| SER | 0.9368 | 0.1104 | 0.0939 | **0.000065** |
| EVM (%) | 209.59 | 26.76 | 22.14 | **6.72** |

## Diagnostic Plots

### 1. 4x4 MIMO Channel & SVD Eigenmodes

![Channel and SVD](artifacts/01_mimo_channel_and_svd.png)

### 2. LS vs MMSE Channel Estimation NMSE

![LS vs MMSE](artifacts/02_ls_vs_mmse_nmse.png)

### 3. 16-QAM Constellation — Raw vs SVD+MMSE

![Constellation](artifacts/03_16qam_constellation_svd_mmse.png)

### 4. SER Waterfall — ZF vs MMSE vs SVD

![SER Waterfall](artifacts/04_zf_vs_mmse_svd_ser_waterfall.png)

## IQ Capture

`artifacts/mimo_4x4_ofdm_rx_snr22db.cf32` — interleaved float32 I/Q, ready for HITL/SDR replay.

- **SHA-256:** `fcf68be46a63d50c4d8def29707d50362709197dcd139e1cbef3c7b8b754247a`
- **Samples:** 15360

## Reproduce

```bash
pip install numpy matplotlib pytest
PYTHONPATH=. pytest -v          # 5 passed
PYTHONPATH=. python3 scripts/generate_diagnostics.py
```

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/mimo-ofdm-channel-estimation-and-mmse-precoding-bench/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
