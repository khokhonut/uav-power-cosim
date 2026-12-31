# Coupled UAV flight-control / power-bus co-simulation

6-DOF quadrotor + averaged BLDC/ESC + 4S LiPo (2-RC Thevenin per cell), with a
cascaded altitude/attitude controller and a single-cell resistance fault.

    pip install numpy scipy matplotlib pytest
    python analysis.py        # results.json, stress_response.png
    python payload.py         # moderate-fault payload sweep
    pytest -q

Controllers
- `baseline`: duty computed assuming a fixed 14.8 V bus
- `v_comp`: duty scaled by the measured (filtered) bus voltage
- `v_comp+priority`: also lowers collective thrust to preserve roll/pitch/yaw torque

Cases
- `healthy`, `fault`: climb at 1 s, roll step at 2.5 s (SOC 35 %; fault = 10x R0 on one cell at 2 s)
- `stress`: SOC 20 %, fault at 0.5 s, roll step at 1.2 s during the saturated climb

Limitations
- Parameters are representative, not measured; nothing is validated against hardware.
- ESC is cycle-averaged; no winding inductance, switching ripple or thermal model.
- Ideal state feedback (no IMU noise or estimator). Simple drag, no inflow effects.
- Phase margin is for a linearised roll-rate loop at hover.
- Endurance is quasi-static hover, full charge to 3.3 V on the worst cell, no ESC losses.
- The fault is assumed to be a step change in one cell's series resistance.
- The 10x `stress` case drives the faulted cell near 0 V: treat it as a numerical limit test, not a flight prediction.
