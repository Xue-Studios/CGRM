"""Parity tests for complex/phasor algebra, linear systems, and RF/EM/mechatronics/quantum SI units."""
from __future__ import annotations

import math

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel


def _engine() -> CGRMEngine:
    return CGRMEngine(CGRMCompleteModel(dim=16))


def test_rf_reflection_vswr_and_skin_depth_with_siemens() -> None:
    eng = _engine()
    for cmd in (
        {"op": "assert", "s": "Z_L", "r": "impedance", "o": [75.0, 25.0], "unit": "ohm"},
        {"op": "assert", "s": "Z_0", "r": "impedance", "o": [50.0, 0.0], "unit": "ohm"},
        {"op": "assert", "s": "sigma", "r": "conductivity", "o": 5.96e7, "unit": "S/m"},
        {"op": "assert", "s": "f", "r": "freq", "o": 2.4, "unit": "GHz"},
    ):
        assert eng.execute(cmd)["ok"] is True

    gamma = eng.execute({"op": "eval", "code": "Gamma = c_div(Z_L - Z_0, Z_L + Z_0); mag = c_mag(Gamma); (1 + mag) / (1 - mag)"})
    assert gamma["ok"] is True
    exp_mag = math.sqrt(1.0 / 13.0)
    exp_vswr = (1.0 + exp_mag) / (1.0 - exp_mag)
    assert abs(gamma["value"] - exp_vswr) < 1e-9
    assert gamma.get("unit") is None

    delta = eng.execute({"op": "eval", "code": "sqrt(2 / (2 * pi * f * mu_0 * sigma))"})
    assert delta["ok"] is True and delta["unit"] == "m"
    exp_delta = math.sqrt(2.0 / (2.0 * math.pi * 2.4e9 * 1.25663706127e-6 * 5.96e7))
    assert abs(delta["value"] - exp_delta) < 1e-10


def test_ac_rlc_phasor_and_kirchhoff_solve_linear_with_uncertainty() -> None:
    eng = _engine()
    for cmd in (
        {"op": "assert", "s": "R1", "r": "res", "o": 100.0, "err": 1.0, "unit": "ohm"},
        {"op": "assert", "s": "R2", "r": "res", "o": 200.0, "err": 2.0, "unit": "ohm"},
        {"op": "assert", "s": "R3", "r": "res", "o": 50.0, "err": 0.5, "unit": "ohm"},
        {"op": "assert", "s": "V1", "r": "volt", "o": 12.0, "unit": "V"},
        {"op": "assert", "s": "V2", "r": "volt", "o": 5.0, "unit": "V"},
        {"op": "assert", "s": "w_motor", "r": "speed", "o": 3000.0, "unit": "rpm"},
        {"op": "assert", "s": "tau_m", "r": "torque", "o": 2.5, "unit": "N*m"},
        {"op": "assert", "s": "lam", "r": "wavelength", "o": 5000.0, "unit": "Å"},
        {"op": "assert", "s": "dt_laser", "r": "pulse", "o": 100.0, "unit": "fs"},
        {"op": "assert", "s": "C_gate", "r": "cap", "o": 10.0, "unit": "fF"},
    ):
        assert eng.execute(cmd)["ok"] is True

    res = eng.execute({"op": "eval", "code": "I = solve_linear([R1 + R3, -R3, -R3, R2 + R3], [V1, V2]); I1 = I[0]; I2 = I[1]"})
    assert res["ok"] is True
    i1 = res["bound_vars"]["I1"]
    i2 = res["bound_vars"]["I2"]
    assert i1["unit"] == "A" and i2["unit"] == "A"
    assert abs(i1["value"] - 13.0 / 140.0) < 1e-12
    assert abs(i2["value"] - 27.0 / 700.0) < 1e-12
    assert i1["err_rss"] > 0.0

    p_mech = eng.execute({"op": "eval", "code": "tau_m * w_motor"})
    assert p_mech["ok"] is True and p_mech["unit"] == "W"
    assert abs(p_mech["value"] - 2.5 * 3000.0 * 2.0 * math.pi / 60.0) < 1e-9

    assert abs(eng.execute({"op": "eval", "code": "lam"})["value"] - 5e-7) < 1e-18
    assert abs(eng.execute({"op": "eval", "code": "dt_laser"})["value"] - 1e-13) < 1e-24
    assert abs(eng.execute({"op": "eval", "code": "C_gate"})["value"] - 1e-14) < 1e-25

    bad = eng.execute({"op": "eval", "code": "solve_linear([1, 2, 2, 4], [3, 6])"})
    assert bad["ok"] is False and bad["code"] == "ERR_DOMAIN"
    bad_c = eng.execute({"op": "eval", "code": "c_div([1, 2], [0, 0])"})
    assert bad_c["ok"] is False and bad_c["code"] == "ERR_DOMAIN"
