"""Coupled 6-DOF quadrotor / BLDC-ESC / 4S LiPo (2-RC per cell) co-simulation.
World frame z-up, body x-forward y-left z-up, quaternion [w,x,y,z] body->world."""
from dataclasses import dataclass
import numpy as np

# ---------- parameters (representative values, NOT identified from hardware) ----------
G = 9.81
MASS = 2.2                                   # kg
J = np.array([0.025, 0.025, 0.045])          # kg m^2
ARM = 0.225                                  # m
KT, KQ = 1.2e-5, 1.6e-7                      # thrust N/(rad/s)^2, torque Nm/(rad/s)^2
KE = 60 / (2 * np.pi * 920)                  # V s/rad (= Nm/A) for 920 KV
RM, JR = 0.12, 6e-5                          # winding ohm, rotor+prop kg m^2
I_MAX, I_AVIONICS = 30.0, 1.0                # A
D = ARM / np.sqrt(2)
POS = np.array([[D, -D], [D, D], [-D, D], [-D, -D]])  # FR, FL, BL, BR
SPIN = np.array([1, -1, 1, -1])
# [collective, tx, ty, tz] = A @ motor_thrusts
A = np.vstack([np.ones(4), POS[:, 1], -POS[:, 0], SPIN * KQ / KT])
AINV = np.linalg.inv(A)

CAP = 5.0 * 3600                             # A s
R0, R1, C1, R2, C2 = 0.004, 0.003, 1000.0, 0.004, 8000.0  # per cell
R_WIRE = 0.004
SOC_PTS = [0, .05, .1, .2, .3, .5, .7, .9, 1]
OCV_PTS = [3.30, 3.55, 3.68, 3.74, 3.78, 3.84, 3.95, 4.08, 4.20]
V_NOM = 14.8

DT, CTRL_EVERY, DELAY = 0.001, 2, 4          # plant 1 kHz, control 500 Hz, 4 ms delay

def ocv(soc):
    return np.interp(soc, SOC_PTS, OCV_PTS)

@dataclass
class Scenario:
    soc0: float = 0.35
    t_end: float = 9.0
    climb: float = 25.0                      # m altitude step at t=1 s
    roll_deg: float = 25.0                   # roll step, held 3 s
    roll_t: float = 2.5                      # s
    fault_t: float = 2.0                     # s
    fault_mult: float = 10.0                 # R0 multiplier on one cell (1 = healthy)

def qmul(a, b):
    w, x, y, z = a
    return np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]]) @ b

def rot(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def bus(duty, w, soc, v1, v2, r0):
    """Solve bus voltage and motor currents together (averaged ESC, no algebraic loop)."""
    e = 4 * ocv(soc) - v1.sum() - v2.sum()
    r = r0.sum() + R_WIRE
    v = (e - r * (I_AVIONICS - np.sum(duty * KE * w) / RM)) / (1 + r * np.sum(duty**2) / RM)
    im = np.clip((duty * v - KE * w) / RM, -I_MAX, I_MAX)
    ib = I_AVIONICS + np.sum(duty * im)
    return e - r * ib, im, ib

def deriv(x, duty, r0):
    v, vel, q, om = x[0:3], x[3:6], x[6:10], x[10:13]
    w, v1, v2, soc = x[13:17], x[17:21], x[21:25], x[25]
    vbus, im, ib = bus(duty, w, soc, v1, v2, r0)
    thrust = KT * w**2
    wrench = A @ thrust                      # tz here is rotor drag torque
    acc = rot(q / np.linalg.norm(q)) @ [0, 0, wrench[0]] / MASS - [0, 0, G] - 0.25 * vel / MASS
    wdot = (KE * im - KQ * w**2) / JR
    tau = wrench[1:4].copy()
    tau[2] += JR * np.sum(SPIN * wdot)       # rotor spin-up reaction
    h = J * om + np.array([0, 0, -JR * np.sum(SPIN * w)])
    omdot = (tau - np.cross(om, h)) / J
    qdot = 0.5 * qmul(q, np.r_[0, om])
    return np.r_[vel, acc, qdot, omdot, wdot,
                 ib / C1 - v1 / (R1 * C1), ib / C2 - v2 / (R2 * C2), -ib / CAP]

class Controller:
    """Cascaded altitude + attitude (angle P -> rate PI) with selectable power-awareness."""
    def __init__(self, comp, priority):
        self.comp, self.priority = comp, priority
        self.integ = np.zeros(3)
        self.zint = 0.0

    def __call__(self, x, vbus, zref, rollref, dt):
        z, vz, q, om, w = x[2], x[5], x[6:10], x[10:13], x[13:17]
        qref = np.array([np.cos(rollref/2), np.sin(rollref/2), 0, 0])
        qe = qmul(q * [1, -1, -1, -1], qref)
        rate_ref = np.clip(2 * np.sign(qe[0]) * qe[1:] * [9, 9, 3], -6, 6)
        err = rate_ref - om
        ez = zref - z
        if abs(ez) < 2:
            self.zint = np.clip(self.zint + ez * dt, -3, 3)
        az = np.clip(3.0 * np.clip(ez, -4, 4) - 3.2 * vz + 0.8 * self.zint, -5, 14)
        coll = MASS * (G + az) / max(rot(q)[2, 2], 0.5)
        tau = J * (22 * err + 40 * self.integ)
        diff = AINV @ np.r_[0, tau]
        base = coll / 4
        sat = False
        if self.priority:
            # highest thrust each motor can reach at the present bus voltage
            k = RM * KQ / KE
            wmax = (-KE + np.sqrt(KE**2 + 4 * k * 0.98 * vbus)) / (2 * k)
            tmax = min(KT * wmax**2, KT * (KE * I_MAX / KQ))
            span = np.ptp(diff)
            if span > tmax:
                diff *= tmax / span
                sat = True
            hi, lo = tmax - diff.max(), -diff.min()
            sat |= not (lo <= base <= hi)
            base = np.clip(base, lo, hi)     # give up collective to keep torque
        f = np.maximum(base + diff, 0.05)
        wd = np.sqrt(f / KT)
        vneed = KE * wd + RM * KQ * wd**2 / KE + 0.02 * (wd - w)  # feedforward + speed loop
        duty = np.clip(vneed / (vbus if self.comp else V_NOM), 0, 1)
        if not sat and np.all(duty < 1):     # anti-windup
            self.integ = np.clip(self.integ + err * dt, -1, 1)
        return duty

MODES = {"baseline": (False, False), "v_comp": (True, False), "v_comp+priority": (True, True)}

def simulate(mode, sc=Scenario()):
    ctl = Controller(*MODES[mode])
    n = int(round(sc.t_end / DT))
    whover = np.sqrt(MASS * G / 4 / KT)
    ihover = KQ * whover**2 / KE
    dhover = (KE * whover + RM * ihover) / V_NOM
    ib0 = 4 * dhover * ihover + I_AVIONICS
    x = np.r_[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, [whover]*4,
              [ib0*R1]*4, [ib0*R2]*4, sc.soc0]
    duty = np.full(4, dhover)
    queue = [duty] * (DELAY // CTRL_EVERY)
    r0 = np.full(4, R0)
    vmeas = bus(duty, x[13:17], x[25], x[17:21], x[21:25], r0)[0]
    log = {k: [] for k in ("t", "z", "roll", "rollref", "vbus", "ibus", "rpm", "duty")}
    for i in range(n):
        t = i * DT
        if t >= sc.fault_t:
            r0[2] = R0 * sc.fault_mult
        zref = sc.climb if t >= 1 else 0.0
        rollref = np.radians(sc.roll_deg) if sc.roll_t <= t < sc.roll_t + 3 else 0.0
        vbus, _, ib = bus(duty, x[13:17], x[25], x[17:21], x[21:25], r0)
        vmeas += (vbus - vmeas) * DT / 0.005  # 5 ms voltage-sense filter
        if i % CTRL_EVERY == 0:
            queue.append(ctl(x, vmeas, zref, rollref, DT * CTRL_EVERY))
            duty = queue.pop(0)
        q = x[6:10]
        roll = np.arctan2(2*(q[0]*q[1]+q[2]*q[3]), 1-2*(q[1]**2+q[2]**2))
        for k, val in zip(log, (t, x[2], np.degrees(roll), np.degrees(rollref), vbus, ib,
                                x[13:17] * 30/np.pi, duty.copy())):
            log[k].append(val)
        k1 = deriv(x, duty, r0)
        k2 = deriv(x + DT/2*k1, duty, r0)
        k3 = deriv(x + DT/2*k2, duty, r0)
        k4 = deriv(x + DT*k3, duty, r0)
        x = x + DT/6*(k1 + 2*k2 + 2*k3 + k4)
        x[6:10] /= np.linalg.norm(x[6:10])
    return {k: np.array(v) for k, v in log.items()}
