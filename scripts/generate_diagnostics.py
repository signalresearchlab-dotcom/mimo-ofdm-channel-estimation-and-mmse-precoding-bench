"""Generate 4 MIMO-OFDM diagnostic plots + .cf32 IQ + SHA-256 report."""
from __future__ import annotations
import json
from datetime import datetime, timezone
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

OUT = Path("artifacts")
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    H = generate_correlated_mimo_channel(n_tx=4, n_rx=4, n_fft=128, rho=0.35, seed=2026)
    _, H_mmse, est_info = estimate_mimo_channel_ls_mmse(H, snr_db=22.0, seed=77)
    sim = simulate_4x4_16qam_spatial_multiplexing(H, H_mmse, snr_db=22.0, seed=2026)

    # .cf32 IQ capture
    cf32_path = OUT / "mimo_4x4_ofdm_rx_snr22db.cf32"
    rx_cf32 = sim["rx_raw"].astype(np.complex64).reshape(-1)
    rx_cf32.tofile(cf32_path)

    # Plot 1: channel + SVD
    svals = np.array([np.linalg.svd(H[k], compute_uv=False) for k in range(128)])
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.2), dpi=140)
    for i in range(4):
        ax[0].plot(20 * np.log10(np.abs(H[:, i, i]) + 1e-6), lw=1.2, label=f"H[{i},{i}]")
    ax[0].set_title("4x4 Frequency-Selective Sub-Channel Gain")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)
    for m in range(4):
        ax[1].plot(20 * np.log10(svals[:, m] + 1e-6), lw=1.4, label=f"sigma_{m+1}")
    ax[1].set_title("MIMO SVD Eigenmodes")
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "01_mimo_channel_and_svd.png")
    plt.close()

    # Sweep
    snrs = [8.0, 12.0, 16.0, 20.0, 24.0]
    nmse_ls, nmse_mmse, ser_zf, ser_mmse, ser_svd = [], [], [], [], []
    for s_db in snrs:
        _, H_m, e_m = estimate_mimo_channel_ls_mmse(H, snr_db=s_db, seed=77)
        nmse_ls.append(e_m["nmse_ls_db"])
        nmse_mmse.append(e_m["nmse_mmse_db"])
        sm = simulate_4x4_16qam_spatial_multiplexing(H, H_m, snr_db=s_db, seed=2026)
        ser_zf.append(max(sm["ser_zero_forcing"], 1e-5))
        ser_mmse.append(max(sm["ser_mmse"], 1e-5))
        ser_svd.append(max(sm["ser_svd_precoded"], 1e-5))

    # Plot 2: LS vs MMSE NMSE
    plt.figure(figsize=(8.2, 4.2), dpi=140)
    plt.plot(snrs, nmse_ls, "o--", color="#d62728", label="LS")
    plt.plot(snrs, nmse_mmse, "s-", lw=2.0, color="#1f77b4", label="MMSE")
    plt.grid(True, alpha=0.35)
    plt.xlabel("SNR (dB)")
    plt.ylabel("NMSE (dB)")
    plt.title(f"4x4 MIMO Channel Estimation (+{est_info['mmse_gain_db']:.2f} dB MMSE gain)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "02_ls_vs_mmse_nmse.png")
    plt.close()

    # Plot 3: constellations
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.4), dpi=140)
    raw_pt = sim["rx_raw"][:, :, 0].reshape(-1)[:2000]
    svd_pt = sim["rx_svd_precoded"].reshape(-1)[:2500]
    ax[0].scatter(raw_pt.real, raw_pt.imag, s=6, alpha=0.45, color="#d62728")
    ax[0].set_title(f"Raw (EVM={sim['evm_uncompensated_pct']:.1f}%)")
    ax[1].scatter(svd_pt.real, svd_pt.imag, s=6, alpha=0.55, color="#1f77b4")
    ax[1].set_title(f"SVD+MMSE (EVM={sim['evm_svd_precoded_pct']:.2f}%)")
    for a in ax:
        a.axhline(0, color="gray", lw=0.7)
        a.axvline(0, color="gray", lw=0.7)
        a.set_xlim(-1.6, 1.6)
        a.set_ylim(-1.6, 1.6)
        a.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "03_16qam_constellation_svd_mmse.png")
    plt.close()

    # Plot 4: SER waterfall
    plt.figure(figsize=(8.2, 4.3), dpi=140)
    plt.semilogy(snrs, ser_zf, "o--", color="#d62728", label="ZF")
    plt.semilogy(snrs, ser_mmse, "^-", color="#ff7f0e", label="MMSE")
    plt.semilogy(snrs, ser_svd, "s-", lw=2.1, color="#2ca02c", label="SVD+MMSE")
    plt.grid(True, which="both", alpha=0.35)
    plt.xlabel("SNR (dB)")
    plt.ylabel("16-QAM SER")
    plt.title("4x4 MIMO-OFDM SER Waterfall")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "04_zf_vs_mmse_svd_ser_waterfall.png")
    plt.close()

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "channel": {"n_tx": 4, "n_rx": 4, "n_fft": 128, "rho": 0.35, "seed": 2026},
        "channel_estimation_snr22db": est_info,
        "spatial_mux_snr22db": {k: v for k, v in sim.items() if not hasattr(v, "shape")},
        "iq_capture": {
            "file": str(cf32_path),
            "samples": int(len(rx_cf32)),
            "dtype": "cf32 (interleaved float32 I/Q)",
            "sha256": sha256_file(cf32_path),
        },
        "artifacts": sorted(str(p) for p in OUT.glob("*")),
    }
    (OUT / "diagnostics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
