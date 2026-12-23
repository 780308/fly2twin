"""Read wheel rotation from the 120 Hz PhysX telemetry, separately from chassis distance."""
import numpy as np


def shaft_motion(positions, velocities, times):
    p, w, t = (np.asarray(a, dtype=float) for a in (positions, velocities, times))
    if p.ndim != 1 or len(p) < 2 or p.shape != t.shape or w.shape != p.shape:
        raise ValueError("Expected equally sampled shaft readings")
    if not np.isfinite([p, w, t]).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Non-finite or time-reversed shaft readings")
    dt = np.diff(t)
    # In these logs a positive rolling wheel wraps from +2π to -2π.
    # Cross-check the unwrap against the measured speed *after* every integration step.
    period = 4*np.pi
    speed_step = w[1:]*dt
    if np.any(np.maximum(abs(w[1:]), abs(w[:-1]))*dt >= period/2):
        raise ValueError("Ambiguous wheel wrap at this sample rate")
    difference = np.diff(p)
    jumps = np.rint(difference / period)
    delta = difference - jumps*period
    residual = abs(delta-speed_step)
    if np.any(abs(delta) >= period/2) or np.any(residual >= period/4):
        raise ValueError("Shaft steps are inconsistent with measured speed")
    return dict(raw_readout_span_rad=float(np.ptp(p)), wrap_period_rad=float(period),
                wraps=int(np.abs(jumps).sum()), signed_change_rad=float(delta.sum()),
                accumulated_abs_rad=float(abs(delta).sum()),
                integrated_speed_signed_rad=float(speed_step.sum()),
                integrated_speed_abs_rad=float(abs(speed_step).sum()),
                max_abs_step_minus_speed_dt_rad=float(residual.max()))


def both(field):
    return {side: shaft_motion(field(side+"_wheel_position_rad"), field(side+"_wheel_rad_s"), field("t_s"))
            for side in ("left", "right")}
