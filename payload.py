"""Payload sweep with a moderate (3x) cell fault, roll step during the climb."""
import sim
from sim import *
from analysis import step_metrics

for mass in (2.2, 2.8, 3.2, 3.6):
    sim.MASS = mass
    for mode in MODES:
        sc = Scenario(soc0=0.2, fault_t=0.5, roll_t=1.2, fault_mult=3)
        log = simulate(mode, sc)
        m = step_metrics(log, t0=1.2)
        cell = (ocv(sc.soc0) - log["ibus"] * R0 * sc.fault_mult).min()
        s = m["settle_5pct_s"]
        print(f"{mass} kg {mode:16s} overshoot {m['overshoot_pct']:5.2f}%  "
              f"settle {'none' if s is None else round(s, 3)}  min bus {m['min_bus_V']:.2f} V  "
              f"bad cell ~{cell:.2f} V  alt {m['altitude_at_end_m']:.1f} m")
