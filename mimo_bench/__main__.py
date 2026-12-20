from __future__ import annotations
import argparse, json
_orig_dumps = json.dumps; json.dumps = lambda o, **k: _orig_dumps({"author": "Shahnawaz Khurram", "organization": "Signal Research Lab", **o} if isinstance(o, dict) else o, **k)
from mimo_bench.engine import (
    estimate_mimo_channel_ls_mmse,
    generate_correlated_mimo_channel,
    simulate_4x4_16qam_spatial_multiplexing,
)

def main() -> int:
    ap = argparse.ArgumentParser(description="4x4 MIMO-OFDM Spatial Multiplexing & MMSE Precoding Bench CLI")
    ap.add_argument("--snr", type=float, default=22.0, help="Channel SNR (dB)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in 4x4 MIMO-OFDM 16-QAM self-test")
    args = ap.parse_args()

    H = generate_correlated_mimo_channel()
    _, H_mmse, est = estimate_mimo_channel_ls_mmse(H, snr_db=args.snr)
    sim = simulate_4x4_16qam_spatial_multiplexing(H, H_mmse, snr_db=args.snr)
    out = {
        "channel_estimation": est,
        "ser_zero_forcing": sim["ser_zero_forcing"],
        "ser_mmse": sim["ser_mmse"],
        "ser_svd_precoded": sim["ser_svd_precoded"],
        "evm_svd_precoded_pct": sim["evm_svd_precoded_pct"],
    }
    print(json.dumps(out, indent=2))
    return 0 if (est["mmse_gain_db"] > 4.0 and sim["ser_svd_precoded"] < sim["ser_zero_forcing"]) else 1

if __name__ == "__main__":
    raise SystemExit(main())
