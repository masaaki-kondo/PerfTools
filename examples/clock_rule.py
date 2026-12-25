"""Clock-shift memory rule, used by examples/predict_app.py (2026-12-25, on by default; --no-clock-mem-rule turns it off).

The models learned each trained GPU at one SM clock: the clock of its training data (e.g. GB200 at 1.09 GHz under ncu).
Run at another clock, the --target-clock path scales the compute peaks and the latency floor, but not the DRAM bandwidth
that the SMs can draw. That bandwidth follows a law fitted across the training GPUs:

    A(f) = (BW^-p + (kappa * SMs * f)^-p)^(-1/p)     kappa = 30 bytes per SM-cycle, p = 4

Kernels that run at >= 80% of their source GPU's achievable bandwidth (the domain the law was fitted on) follow the law;
all other kernels keep the model's prediction at the run clock:

    memory-bound:  T = s * T_L,  s = A(f_L) / A(f_R),  T >= bytes / BW   (never faster than the datasheet bandwidth)
    otherwise:     T = T_R

T_L and T_R are the model's times at the training clock f_L and at the run clock f_R.
Example: GB200 from 1.09 to 2.062 GHz gives s = 0.667.
"""
import numpy as np

KAPPA, P = 30.0, 4.0          # fitted on the DRAM-bound kernels of the training GPUs (datasheet bandwidths)


def achievable_bw(bw, sms, f_ghz, kappa=KAPPA, p=P):
    """Achievable DRAM bandwidth [byte/s] of a GPU with datasheet bandwidth bw [byte/s] and sms SMs at f_ghz."""
    return (bw ** -p + (kappa * sms * f_ghz * 1e9) ** -p) ** (-1.0 / p)


def apply_rule(bytes_, u_src, t_l, t_r, bw, sms, f_l, f_r, thr=0.8, kappa=KAPPA, p=P):
    """Kernel times [ns] at the run clock f_r.

    bytes_  DRAM bytes per kernel (source profile)
    u_src   source Memory Throughput / A_src(f_src): the share of the bandwidth the source GPU can reach
    t_l     the model's times at the training clock f_l;  t_r: at the run clock f_r
    bw, sms the target GPU's datasheet bandwidth [byte/s] and SM count
    Kernels with u_src >= thr get T = s * t_l, never below bytes / bw; all others keep t_r.
    Returns (times, memory-bound mask, s)."""
    bytes_, u_src, t_l, t_r = (np.asarray(x, float) for x in (bytes_, u_src, t_l, t_r))
    s = achievable_bw(bw, sms, f_l, kappa, p) / achievable_bw(bw, sms, f_r, kappa, p)
    mem = np.isfinite(u_src) & (u_src >= thr) & np.isfinite(t_l) & (t_l > 0)
    floor = np.where(np.isfinite(bytes_) & (bytes_ > 0), bytes_ / bw * 1e9, 0.0)
    t = np.where(mem, np.maximum(s * t_l, floor), t_r)
    return t, mem, s
