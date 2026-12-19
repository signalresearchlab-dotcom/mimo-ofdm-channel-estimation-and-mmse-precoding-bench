from __future__ import annotations
import hashlib, math
from pathlib import Path
import numpy as np


def generate_correlated_mimo_channel(
    n_tx: int = 4,
    n_rx: int = 4,
    n_fft: int = 128,
    n_taps: int = 4,
    rho: float = 0.35,
    seed: int = 2026,
) -> np.ndarray:
    """Generate frequency-selective 4x4 MIMO channel H_freq of shape (n_fft, n_rx, n_tx)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(max(n_tx, n_rx), dtype=np.float64)
    R_full = rho ** np.abs(idx[:, None] - idx[None, :])
    L_rx = np.linalg.cholesky(R_full[:n_rx, :n_rx])
    L_tx = np.linalg.cholesky(R_full[:n_tx, :n_tx])

    pdp = np.exp(-0.7 * np.arange(n_taps, dtype=np.float64))
    pdp /= np.sum(pdp)

    h_time = np.zeros((n_taps, n_rx, n_tx), dtype=np.complex128)
    for l in range(n_taps):
        W = (rng.normal(0.0, 1.0, (n_rx, n_tx)) + 1j * rng.normal(0.0, 1.0, (n_rx, n_tx))) / math.sqrt(2.0)
        h_time[l] = math.sqrt(pdp[l]) * (L_rx @ W @ L_tx.conj().T)

    return np.fft.fft(h_time, n=n_fft, axis=0)


def estimate_mimo_channel_ls_mmse(
    H_true: np.ndarray,
    snr_db: float = 18.0,
    pilot_spacing: int = 4,
    seed: int = 77,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Simulate orthogonal comb-pilot sounding and compare LS vs Bayesian MMSE channel estimation."""
    rng = np.random.default_rng(seed)
    n_fft, n_rx, n_tx = H_true.shape
    pilot_bins = np.arange(0, n_fft, pilot_spacing)
    n_p = len(pilot_bins)

    noise_var = 10.0 ** (-snr_db / 10.0)
    noise_p = (rng.normal(0.0, math.sqrt(noise_var / 2.0), (n_p, n_rx, n_tx))
               + 1j * rng.normal(0.0, math.sqrt(noise_var / 2.0), (n_p, n_rx, n_tx)))
    H_p_ls = H_true[pilot_bins] + noise_p

    f_p = pilot_bins[:, None] - pilot_bins[None, :]
    pdp = np.exp(-0.7 * np.arange(4, dtype=np.float64))
    pdp /= np.sum(pdp)
    R_pp = np.zeros((n_p, n_p), dtype=np.complex128)
    R_ap = np.zeros((n_fft, n_p), dtype=np.complex128)
    all_bins = np.arange(n_fft)[:, None] - pilot_bins[None, :]
    for l in range(4):
        R_pp += pdp[l] * np.exp(-1j * 2.0 * math.pi * f_p * l / float(n_fft))
        R_ap += pdp[l] * np.exp(-1j * 2.0 * math.pi * all_bins * l / float(n_fft))

    W_mmse = R_ap @ np.linalg.solve(R_pp + noise_var * np.eye(n_p, dtype=np.complex128), np.eye(n_p, dtype=np.complex128))
    H_ls = np.zeros_like(H_true)
    H_mmse = np.zeros_like(H_true)
    all_idx = np.arange(n_fft, dtype=np.float64)
    for r in range(n_rx):
        for t in range(n_tx):
            re = np.interp(all_idx, pilot_bins, H_p_ls[:, r, t].real, period=n_fft)
            im = np.interp(all_idx, pilot_bins, H_p_ls[:, r, t].imag, period=n_fft)
            H_ls[:, r, t] = re + 1j * im
            H_mmse[:, r, t] = W_mmse @ H_p_ls[:, r, t]

    ref_pwr = max(float(np.mean(np.abs(H_true) ** 2)), 1e-20)
    nmse_ls = 10.0 * math.log10(max(float(np.mean(np.abs(H_ls - H_true) ** 2)) / ref_pwr, 1e-20))
    nmse_mmse = 10.0 * math.log10(max(float(np.mean(np.abs(H_mmse - H_true) ** 2)) / ref_pwr, 1e-20))
    return H_ls, H_mmse, {
        "nmse_ls_db": round(nmse_ls, 2),
        "nmse_mmse_db": round(nmse_mmse, 2),
        "mmse_gain_db": round(nmse_ls - nmse_mmse, 2),
    }


def simulate_4x4_16qam_spatial_multiplexing(
    H_true: np.ndarray,
    H_est: np.ndarray,
    snr_db: float = 18.0,
    num_ofdm_syms: int = 40,
    seed: int = 2026,
    rank: int = 3,
) -> dict:
    """Transmit spatial streams and compare Raw vs ZF vs MMSE vs Rank-R SVD Precoding.

    IMPORTANT FIX:
      - Per-antenna noise variance (no n_tx factor) — standard normalized model.
      - Rank-R (default 3) dominant-eigenmode power allocation — 3GPP 5G NR RI=3 style.
        Drops the deep-faded 4th eigenmode (sigma_4 << sigma_1) to prevent noise amplification.
    """
    rng = np.random.default_rng(seed)
    n_fft, n_rx, n_tx = H_true.shape
    r_eff = max(1, min(rank, n_tx, n_rx))
    levels = np.array([-3.0, -1.0, 1.0, 3.0]) / math.sqrt(10.0)

    # Transmit symbols only on the active rank streams
    tx_active = (rng.choice(levels, size=(num_ofdm_syms, n_fft, r_eff))
                 + 1j * rng.choice(levels, size=(num_ofdm_syms, n_fft, r_eff)))

    # Per-antenna noise variance (TX power split across r_eff streams)
    noise_var = 10.0 ** (-snr_db / 10.0)
    noise = (rng.normal(0.0, math.sqrt(noise_var / 2.0), (num_ofdm_syms, n_fft, n_rx))
             + 1j * rng.normal(0.0, math.sqrt(noise_var / 2.0), (num_ofdm_syms, n_fft, n_rx)))

    # Raw spatial-multiplexing baseline (only r_eff streams active)
    tx_full = np.zeros((num_ofdm_syms, n_fft, n_tx), dtype=np.complex128)
    tx_full[:, :, :r_eff] = tx_active
    rx_raw = np.einsum("krt,skt->skr", H_true, tx_full) + noise

    # ZF and MMSE linear equalizers (computed on full H_est, all n_tx streams)
    rx_zf = np.zeros_like(tx_full)
    rx_mmse = np.zeros_like(tx_full)
    eye_tx = np.eye(n_tx, dtype=np.complex128)
    for k in range(n_fft):
        Hk = H_est[k]
        gram = Hk.conj().T @ Hk
        W_zf = np.linalg.solve(gram + 1e-9 * eye_tx, Hk.conj().T)
        W_mmse = np.linalg.solve(gram + noise_var * eye_tx, Hk.conj().T)
        rx_zf[:, k, :] = rx_raw[:, k, :] @ W_zf.T
        rx_mmse[:, k, :] = rx_raw[:, k, :] @ W_mmse.T

    # Rank-R closed-loop SVD precoding (dominant r_eff eigenmodes only)
    rx_svd_precoded = np.zeros_like(tx_full)
    for k in range(n_fft):
        U, S, Vh = np.linalg.svd(H_est[k], full_matrices=False)
        V_r = Vh.conj().T[:, :r_eff]           # (n_tx, r_eff) — top-r right singular vectors
        U_r = U[:, :r_eff]                      # (n_rx, r_eff)
        S_r = S[:r_eff]                         # (r_eff,)
        # Precoding is unitary on the r_eff active streams
        tx_prec = tx_active[:, k, :] @ V_r.T    # (syms, n_tx) — only r_eff columns used
        # Channel acts on the active sub-space (true channel, not estimate)
        Hk_true = H_true[k]
        yk = tx_prec @ Hk_true.T + noise[:, k, :]
        # Dominant-eigenmode MMSE equalizer: g_i = S_i / (S_i^2 + noise_var)
        g_eq = S_r / (S_r ** 2 + noise_var)
        rx_svd_precoded[:, k, :r_eff] = (yk @ U_r.conj()) * g_eq[None, :]

    def qam16_ser_and_evm(est: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
        re_hat = levels[np.argmin(np.abs(est.real[..., None] - levels), axis=-1)]
        im_hat = levels[np.argmin(np.abs(est.imag[..., None] - levels), axis=-1)]
        dec = re_hat + 1j * im_hat
        ser = float(np.mean(dec != ref))
        evm = 100.0 * math.sqrt(float(np.mean(np.abs(est - ref) ** 2)) / float(np.mean(np.abs(ref) ** 2)))
        return round(ser, 6), round(evm, 2)

    # Evaluate on the active sub-space (r_eff streams)
    ref_active = tx_active
    est_raw = rx_raw[:, :, :r_eff]
    est_zf = rx_zf[:, :, :r_eff]
    est_mmse = rx_mmse[:, :, :r_eff]
    est_svd = rx_svd_precoded[:, :, :r_eff]

    ser_raw, evm_raw = qam16_ser_and_evm(est_raw, ref_active)
    ser_zf, evm_zf = qam16_ser_and_evm(est_zf, ref_active)
    ser_mmse, evm_mmse = qam16_ser_and_evm(est_mmse, ref_active)
    ser_svd, evm_svd = qam16_ser_and_evm(est_svd, ref_active)

    return {
        "snr_db": snr_db,
        "rank_used": r_eff,
        "ser_uncompensated": ser_raw,
        "ser_zero_forcing": ser_zf,
        "ser_mmse": ser_mmse,
        "ser_svd_precoded": ser_svd,
        "evm_uncompensated_pct": evm_raw,
        "evm_zf_pct": evm_zf,
        "evm_mmse_pct": evm_mmse,
        "evm_svd_precoded_pct": evm_svd,
        "tx_syms": ref_active,
        "rx_raw": est_raw,
        "rx_mmse": est_mmse,
        "rx_svd_precoded": est_svd,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
