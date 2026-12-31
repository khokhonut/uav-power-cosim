# Power-Aware UAV Flight-Control Co-Simulation

A 6-DOF quadrotor simulation where the flight controller and battery
affect each other: motor current causes voltage sag, which limits
motor speed and therefore control.

Includes BLDC motors, averaged ESCs, a 4S LiPo (2-RC model per cell),
cascaded altitude/attitude control and a single-cell resistance fault.

## Run it
```
pip install -r requirements.txt
python analysis.py
python payload.py
python -m pytest -q
```

## Key result (simulated)
3.6 kg, 20% charge, one cell at 3x resistance, 25° roll during a climb.

| Controller | Roll overshoot | Settling (5%) |
|---|---|---|
| Fixed-voltage baseline | 36% | 1.21 s |
| Voltage compensation | 20% | 1.14 s |
| Compensation + torque priority | 4% | 0.18 s |

The weak cell reaches about 2.7 V, below a typical 3.0 V cutoff.

## Stress test
![Stress test](stress_response.png)

A 10x fault at 2.2 kg. This is a numerical limit test, not a flight
prediction, and not the case in the table above.

## Limitations
- Parameters are representative and not validated against hardware.
- No switching ripple, winding inductance or thermal model.
- Ideal state feedback with no sensor noise.
- The payload sweep changes mass but not inertia.
