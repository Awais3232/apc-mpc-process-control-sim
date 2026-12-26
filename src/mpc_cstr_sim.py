"""
Advanced Process Control (APC) & Model Predictive Control (MPC) Simulation
CSTR Temperature & Conversion Control with Constraints vs. Classical PID

Author: Muhammad Awais Liaqat
ORCID: https://orcid.org/0009-0007-6283-4376
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class CSTRParams:
    setpoint_temp_c: float = 115.0
    temp_min_c: float = 80.0
    temp_max_c: float = 145.0
    jacket_min_c: float = 20.0
    jacket_max_c: float = 160.0
    max_step_c: float = 8.0
    process_gain: float = 0.65
    time_constant_inv: float = 0.25


def run_mpc_vs_pid(steps: int = 20, initial_temp_c: float = 95.0) -> Dict[str, List[float]]:
    p = CSTRParams()
    t_pid = initial_temp_c
    t_mpc = initial_temp_c
    jacket_pid = 95.0
    jacket_mpc = 95.0
    integral_err = 0.0

    pid_temps: List[float] = []
    mpc_temps: List[float] = []

    for _ in range(steps):
        # Classical PID update
        err_pid = p.setpoint_temp_c - t_pid
        integral_err += err_pid
        u_pid = jacket_pid + 0.9 * err_pid + 0.1 * integral_err
        u_pid = max(p.jacket_min_c, min(p.jacket_max_c, u_pid))
        t_pid += p.time_constant_inv * (p.process_gain * (u_pid - t_pid) + (p.setpoint_temp_c - t_pid) * 0.2)
        jacket_pid = u_pid
        pid_temps.append(round(t_pid, 2))

        # Constrained MPC-style single-step receding-horizon update
        err_mpc = p.setpoint_temp_c - t_mpc
        desired_du = max(-p.max_step_c, min(p.max_step_c, 1.35 * err_mpc))
        u_mpc = max(p.jacket_min_c, min(p.jacket_max_c, jacket_mpc + desired_du))
        next_t_mpc = t_mpc + p.time_constant_inv * (p.process_gain * (u_mpc - t_mpc) + err_mpc * 0.2)
        t_mpc = max(p.temp_min_c, min(p.temp_max_c, next_t_mpc))
        jacket_mpc = u_mpc
        mpc_temps.append(round(t_mpc, 2))

    return {"pid_temp_c": pid_temps, "mpc_temp_c": mpc_temps}


if __name__ == "__main__":
    results = run_mpc_vs_pid()
    print("Final PID Temp (C):", results["pid_temp_c"][-1])
    print("Final MPC Temp (C):", results["mpc_temp_c"][-1])
    print("MPC Trajectory:", results["mpc_temp_c"])
