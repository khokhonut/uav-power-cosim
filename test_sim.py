import numpy as np
import sim
from sim import *

def test_mixer_invertible():
    np.testing.assert_allclose(A @ AINV, np.eye(4), atol=1e-12)

def test_bus_is_self_consistent():
    d, w, r0 = np.full(4, .5), np.full(4, 600.), np.full(4, R0)
    v, im, ib = bus(d, w, .5, np.zeros(4), np.zeros(4), r0)
    assert np.isclose(v, 4*ocv(.5) - ib*(r0.sum()+R_WIRE))
    assert np.isclose(ib, I_AVIONICS + np.sum(d*im))

def test_hover_holds():
    log = simulate("v_comp", Scenario(climb=0, roll_deg=0, fault_mult=1, t_end=2))
    assert np.abs(log["z"]).max() < 0.1 and np.abs(log["roll"]).max() < 0.1

def test_fault_increases_sag():
    a = simulate("v_comp", Scenario(fault_mult=1, t_end=3))
    b = simulate("v_comp", Scenario(fault_mult=10, t_end=3))
    assert b["vbus"].min() < a["vbus"].min() - 0.3

def test_timestep_converged(monkeypatch):
    sc = Scenario(t_end=3.5)
    a = simulate("v_comp", sc)
    # halve the plant step, keeping control rate and delay in seconds unchanged
    monkeypatch.setattr(sim, "DT", DT/2)
    monkeypatch.setattr(sim, "CTRL_EVERY", CTRL_EVERY*2)
    monkeypatch.setattr(sim, "DELAY", DELAY*2)
    b = simulate("v_comp", sc)
    assert abs(a["z"][-1] - b["z"][-1]) < 0.1
    assert abs(a["vbus"].min() - b["vbus"].min()) < 0.15
