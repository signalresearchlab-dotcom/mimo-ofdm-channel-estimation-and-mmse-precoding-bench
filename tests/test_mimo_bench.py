import json, subprocess, sys
import numpy as np
from mimo_bench.engine import (
    estimate_mimo_channel_ls_mmse,
    generate_correlated_mimo_channel,
    simulate_4x4_16qam_spatial_multiplexing,
)

def test_correlated_mimo_channel_shape():
    H = generate_correlated_mimo_channel(n_tx=4, n_rx=4, n_fft=128)
    assert H.shape == (128, 4, 4) and np.iscomplexobj(H)

def test_mmse_channel_estimator_beats_ls():
    H = generate_correlated_mimo_channel()
    _, _, est = estimate_mimo_channel_ls_mmse(H, snr_db=16.0)
    assert est["mmse_gain_db"] > 4.5

def test_mmse_equalizer_beats_zero_forcing():
    H = generate_correlated_mimo_channel(rho=0.55)
    _, H_mmse, _ = estimate_mimo_channel_ls_mmse(H, snr_db=18.0)
    sim = simulate_4x4_16qam_spatial_multiplexing(H, H_mmse, snr_db=18.0)
    assert sim["ser_mmse"] < sim["ser_zero_forcing"]

def test_svd_precoding_achieves_low_evm_and_ser():
    H = generate_correlated_mimo_channel()
    _, H_mmse, _ = estimate_mimo_channel_ls_mmse(H, snr_db=22.0)
    sim = simulate_4x4_16qam_spatial_multiplexing(H, H_mmse, snr_db=22.0)
    assert sim["evm_svd_precoded_pct"] < 12.0
    assert sim["ser_svd_precoded"] < 0.01

def test_cli_self_test():
    r = subprocess.run([sys.executable, "-m", "mimo_bench", "--self-test"], capture_output=True, text=True, check=True)
    data = json.loads(r.stdout)
    assert data["channel_estimation"]["mmse_gain_db"] > 4.0
