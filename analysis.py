"""Metrics, rate-loop phase margin, hover endurance and plots."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim import *

def step_metrics(log, t0=2.5, target=25.0):
    t1 = t0 + 3
    m = (log["t"] >= t0) & (log["t"] < t1)
    t, y = log["t"][m] - t0, log["roll"][m]
    outside = np.nonzero(np.abs(y - target) > 0.05 * abs(target))[0]
    settle = None if len(outside) and outside[-1] == len(t)-1 else float(t[outside[-1]+1])
    after = log["t"] >= t0
    return dict(overshoot_pct=float(max(0, (y.max()-target)/target*100)),
                settle_5pct_s=settle,
                roll_rms_err_deg=float(np.sqrt(np.mean((log["roll"]-log["rollref"])[after]**2))),
                min_bus_V=float(log["vbus"].min()),
                peak_sag_V=float(log["vbus"][0]-log["vbus"].min()),
                peak_bus_A=float(log["ibus"].max()),
                time_at_full_duty_s=float(np.sum(log["duty"].max(axis=1) >= 0.999)*DT),
                altitude_at_end_m=float(log["z"][-1]))

def phase_margin(vbus, thrust_per_motor, comp):
    """Linearised roll-rate loop: PI * voltage gain * motor lag * delay / (J s)."""
    w0 = np.sqrt(thrust_per_motor / KT)
    b = 0.02                                             # speed-loop gain, V s/rad
    tau = JR / (KE*(KE+b)/RM + 2*KQ*w0)
    dv_dw = KE + 2*RM*KQ*w0/KE                           # feedforward slope
    plant_dc = KE/RM / (KE**2/RM + 2*KQ*w0)              # dw/dV
    g = 1.0 if comp else vbus / V_NOM
    k = g*(dv_dw + b)*plant_dc / (1 + g*b*plant_dc)      # dw/dw_des
    tau = tau*(KE*(KE+b)/RM + 2*KQ*w0) / (KE*(KE+g*b)/RM + 2*KQ*w0)
    wf = np.logspace(0, 3, 20000); s = 1j*wf
    L = (22 + 40/s) * k/(tau*s+1) * np.exp(-s*(DELAY+CTRL_EVERY/2)*DT) / s
    i = np.argmin(np.abs(np.abs(L)-1))
    return dict(loop_gain=float(k), crossover_rad_s=float(wf[i]),
                phase_margin_deg=float(180+np.degrees(np.angle(L[i]))))

def endurance(mult, v_cut_cell=3.3, dt=1.0):
    """Quasi-static hover from full charge until any loaded cell hits cutoff."""
    w = np.sqrt(MASS*G/4/KT); im = KQ*w**2/KE
    p = 4*(KE*w + RM*im)*im
    soc, v1, v2, t = 1.0, 0.0, 0.0, 0.0
    r0 = np.array([R0, R0, R0*mult, R0])
    while soc > 0:
        e = 4*(ocv(soc)-v1-v2); r = r0.sum()+R_WIRE
        ib = (e - np.sqrt(e*e - 4*r*(p + I_AVIONICS*e)))/(2*r)
        if np.min(ocv(soc) - v1 - v2 - ib*r0) <= v_cut_cell:
            break
        v1 += dt*(ib/C1 - v1/(R1*C1)); v2 += dt*(ib/C2 - v2/(R2*C2))
        soc -= dt*ib/CAP; t += dt
    return dict(minutes=t/60, soc_left=float(soc))

def main():
    results, logs = {}, {}
    for name, mult in (("healthy", 1), ("fault", 10)):
        for mode in MODES:
            log = simulate(mode, Scenario(fault_mult=mult))
            results[f"{name}/{mode}"] = step_metrics(log)
    stress = Scenario(soc0=0.2, fault_t=0.5, roll_t=1.2)   # roll during saturated climb
    for mode in MODES:
        logs[mode] = simulate(mode, stress)
        results[f"stress/{mode}"] = step_metrics(logs[mode], t0=1.2)
    for v in (16.8, 14.8, 13.0, 11.5):
        for comp in (False, True):
            results[f"pm/{v}V/{'comp' if comp else 'nocomp'}"] = phase_margin(v, MASS*G/4, comp)
    results["endurance/healthy"] = endurance(1)
    results["endurance/fault"] = endurance(10)
    fig, ax = plt.subplots(4, 1, figsize=(9, 11), sharex=True)
    for mode, l in logs.items():
        for a, y in zip(ax, (l["roll"], l["z"], l["vbus"], l["rpm"].max(axis=1))):
            a.plot(l["t"], y, label=mode)
    ax[0].plot(l["t"], l["rollref"], "k--", label="command")
    for a, lab in zip(ax, ("roll [deg]", "altitude [m]", "bus voltage [V]", "max motor RPM")):
        a.set_ylabel(lab); a.grid(True); a.axvline(stress.fault_t, color="r", lw=.8, ls=":")
    ax[0].legend(); ax[-1].set_xlabel("time [s]  (red: cell-resistance fault)")
    fig.tight_layout(); fig.savefig("stress_response.png", dpi=130)
    json.dump(results, open("results.json", "w"), indent=2)
    for k, v in results.items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})

if __name__ == "__main__":
    main()
