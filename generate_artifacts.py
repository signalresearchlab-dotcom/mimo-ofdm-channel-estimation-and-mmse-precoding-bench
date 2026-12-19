import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mimo_bench.engine import (
    estimate_mimo_channel_ls_mmse,
    generate_correlated_mimo_channel,
    sha256_file,
    simulate_4x4_16qam_spatial_multiplexing,
)

def main():
    H = generate_correlated_mimo_channel(n_tx=4, n_rx=4, n_fft=128, rho=0.35, seed=2026)
    _, H_mmse, est_22 = estimate_mimo_channel_ls_mmse(H, snr_db=22.0)
    sim_22 = simulate_4x4_16qam_spatial_multiplexing(H, H_mmse, snr_db=22.0)

    iq_path = Path("data/mimo_4x4_16qam_rx_baseband.cf32")
    sim_22["rx_raw"].astype(np.complex64).tofile(iq_path)

    # Plot 1: 4x4 MIMO Channel Frequency Response & SVD Eigenmodes
    svals = np.array([np.linalg.svd(H[k], compute_uv=False) for k in range(128)])
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.2), dpi=140)
    for idx in range(4):
        ax[0].plot(20.0 * np.log10(np.abs(H[:, idx, idx]) + 1e-6), lw=1.2, label=f"H[{idx},{idx}] Direct Link")
    ax[0].set_title("4x4 Frequency-Selective MIMO Sub-Channel Gain"); ax[0].set_xlabel("Sub-Carrier"); ax[0].set_ylabel("Gain (dB)"); ax[0].legend(); ax[0].grid(True, alpha=0.3)
    for m in range(4):
        ax[1].plot(20.0 * np.log10(svals[:, m] + 1e-6), lw=1.4, label=f"Eigenmode sigma_{m+1}")
    ax[1].set_title("MIMO Singular Value Decomposition (SVD) Modes"); ax[1].set_xlabel("Sub-Carrier"); ax[1].set_ylabel("Singular Value (dB)"); ax[1].legend(); ax[1].grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("plots/01_mimo_channel_frequency_response_and_svd.png"); plt.close()

    # Plot 2: LS vs Bayesian MMSE Channel Estimation NMSE Across SNR
    snrs = [8.0, 12.0, 16.0, 20.0, 24.0]
    nmse_ls, nmse_mmse = [], []
    ser_zf, ser_mmse, ser_svd = [], [], []
    for s_db in snrs:
        _, H_m, e_m = estimate_mimo_channel_ls_mmse(H, snr_db=s_db)
        nmse_ls.append(e_m["nmse_ls_db"])
        nmse_mmse.append(e_m["nmse_mmse_db"])
        sm = simulate_4x4_16qam_spatial_multiplexing(H, H_m, snr_db=s_db)
        ser_zf.append(max(sm["ser_zero_forcing"], 1e-5))
        ser_mmse.append(max(sm["ser_mmse"], 1e-5))
        ser_svd.append(max(sm["ser_svd_precoded"], 1e-5))

    plt.figure(figsize=(8.2, 4.2), dpi=140)
    plt.plot(snrs, nmse_ls, "o--", color="#d62728", label="Comb-Pilot Least-Squares (LS) Interpolation")
    plt.plot(snrs, nmse_mmse, "s-", lw=2.0, color="#1f77b4", label="Bayesian Wiener/MMSE Channel Estimator")
    plt.grid(True, alpha=0.35); plt.xlabel("Pilot SNR (dB)"); plt.ylabel("Channel Estimation NMSE (dB)")
    plt.title(f"4x4 MIMO-OFDM Channel Estimation Accuracy (+{est_22['mmse_gain_db']:.2f} dB MMSE Gain)")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/02_ls_vs_mmse_channel_estimation_nmse.png"); plt.close()

    # Plot 3: 4x4 16-QAM Constellation (Uncompensated Spatial Interference vs Closed-Loop SVD+MMSE)
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.4), dpi=140)
    raw_flat = sim_22["rx_raw"][:, :, 0].reshape(-1)[:2000]
    svd_flat = sim_22["rx_svd_precoded"].reshape(-1)[:2500]
    ax[0].scatter(raw_flat.real, raw_flat.imag, s=6, alpha=0.45, color="#d62728")
    ax[0].set_title(f"Uncompensated 4x4 Spatial Interference (EVM={sim_22['evm_uncompensated_pct']:.1f}%)")
    ax[1].scatter(svd_flat.real, svd_flat.imag, s=6, alpha=0.55, color="#1f77b4")
    ax[1].set_title(f"Closed-Loop SVD + MMSE 4-Stream 16-QAM (EVM={sim_22['evm_svd_precoded_pct']:.2f}%)")
    for a in ax:
        a.axhline(0, color="gray", lw=0.7); a.axvline(0, color="gray", lw=0.7)
        a.set_xlim(-1.6, 1.6); a.set_ylim(-1.6, 1.6); a.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("plots/03_4x4_16qam_spatial_streams_constellation.png"); plt.close()

    # Plot 4: 4x4 MIMO-OFDM SER Waterfall (Zero-Forcing vs MMSE vs Closed-Loop SVD)
    plt.figure(figsize=(8.2, 4.3), dpi=140)
    plt.semilogy(snrs, ser_zf, "o--", color="#d62728", label="Zero-Forcing (ZF) Spatial Receiver")

plt.semilogy(snrs, ser_mmse, "^-", color="#ff7f0e", label="MMSE Spatial Equalizer")
plt.semilogy(snrs, ser_svd, "s-", lw=2.1, color="#2ca02c", label="Closed-Loop SVD Precoding + MMSE")
plt.grid(True, which="both", alpha=0.35); plt.xlabel("SNR (dB)"); plt.ylabel("16-QAM Symbol Error Rate (SER)")
plt.title("4x4 MIMO-OFDM Spatial Multiplexing Receiver Performance")
plt.legend(); plt.tight_layout(); plt.savefig("plots/04_zf_vs_mmse_mimo_ber_waterfall.png"); plt.close()
rep = {
"capture_file": str(iq_path),
"capture_sha256": sha256_file(iq_path),
"mimo_config": "4x4 Spatial Multiplexing (128-FFT OFDM, 16-QAM)",
"reference_22db": {
"channel_estimation": est_22,
"ser_zero_forcing": sim_22["ser_zero_forcing"],
"ser_mmse": sim_22["ser_mmse"],
"ser_svd_precoded": sim_22["ser_svd_precoded"],
"evm_svd_precoded_pct": sim_22["evm_svd_precoded_pct"],
},
"hardware_status": "NOT_EXECUTED (synthetic 4x4 correlated Rayleigh MIMO-OFDM benchmark)",
}
Path("reports/mimo_ofdm_benchmark_report.json").write_text(json.dumps(rep, indent=2))
print(json.dumps(rep, indent=2))
if name == "main":
main()
