//! Integration tests for complex/phasor algebra, linear system solver, and RF/EM/mechatronics/quantum SI units.

use cgrm::engine::CgrmEngine;
use cgrm::model::CgrmModel;
use serde_json::{json, Value};
use std::f64::consts::PI;

fn engine() -> CgrmEngine {
    CgrmEngine::new(CgrmModel::new(16))
}

fn run(eng: &mut CgrmEngine, cmd: &Value) -> Value {
    eng.execute_json(&cmd.to_string())
}

#[test]
fn rf_reflection_vswr_and_skin_depth_with_siemens() {
    let mut eng = engine();
    for cmd in [
        json!({"op": "assert", "s": "Z_L", "r": "impedance", "o": [75.0, 25.0], "unit": "ohm"}),
        json!({"op": "assert", "s": "Z_0", "r": "impedance", "o": [50.0, 0.0], "unit": "ohm"}),
        json!({"op": "assert", "s": "sigma", "r": "conductivity", "o": 5.96e7, "unit": "S/m"}),
        json!({"op": "assert", "s": "f", "r": "freq", "o": 2.4, "unit": "GHz"}),
    ] {
        assert_eq!(run(&mut eng, &cmd)["ok"], true, "{cmd}");
    }
    let gamma = run(&mut eng, &json!({"op": "eval", "code": "Gamma = c_div(Z_L - Z_0, Z_L + Z_0); mag = c_mag(Gamma); (1 + mag) / (1 - mag)"}));
    assert_eq!(gamma["ok"], true, "{gamma}");
    // Gamma = (25 + 25j) / (125 + 25j) -> |Gamma| = sqrt(1250 / 16250) = sqrt(1/13) = 0.277350098
    let exp_mag = (1.0_f64 / 13.0).sqrt();
    let exp_vswr = (1.0 + exp_mag) / (1.0 - exp_mag);
    assert!((gamma["value"].as_f64().unwrap() - exp_vswr).abs() < 1e-9, "{gamma}");
    assert!(gamma.get("unit").is_none(), "dimensionless VSWR omits unit: {gamma}");

    // Copper skin depth at 2.4 GHz: delta = sqrt(2 / (2*pi*f * mu_0 * sigma)) in m
    let delta = run(&mut eng, &json!({"op": "eval", "code": "sqrt(2 / (2 * pi * f * mu_0 * sigma))"}));
    assert_eq!(delta["ok"], true, "{delta}");
    assert_eq!(delta["unit"], "m");
    let exp_delta = (2.0 / (2.0 * PI * 2.4e9 * 1.25663706127e-6 * 5.96e7)).sqrt();
    assert!((delta["value"].as_f64().unwrap() - exp_delta).abs() < 1e-10, "{delta}");
}

#[test]
fn ac_rlc_phasor_current_power_and_uncertainty() {
    let mut eng = engine();
    for cmd in [
        json!({"op": "assert", "s": "R", "r": "res", "o": 100.0, "err": 1.0, "unit": "ohm"}),
        json!({"op": "assert", "s": "L", "r": "ind", "o": 10.0, "unit": "mH"}),
        json!({"op": "assert", "s": "C", "r": "cap", "o": 100.0, "unit": "nF"}),
        json!({"op": "assert", "s": "f", "r": "freq", "o": 1.0, "unit": "kHz"}),
        json!({"op": "assert", "s": "V", "r": "volt", "o": [12.0, 0.0], "unit": "V"}),
    ] {
        assert_eq!(run(&mut eng, &cmd)["ok"], true, "{cmd}");
    }
    let res = run(&mut eng, &json!({
        "op": "eval",
        "code": "w = 2 * pi * f; Z = [R, w * L - 1 / (w * C)]; I = c_div(V, Z); S = c_mul(V, c_conj(I)); P = S[0]; I_mag = c_mag(I); phi = c_phase(Z)"
    }));
    assert_eq!(res["ok"], true, "{res}");
    let w = 2.0 * PI * 1000.0;
    let x_net = w * 10e-3 - 1.0 / (w * 100e-9);
    let z_mag = (100.0_f64.powi(2) + x_net.powi(2)).sqrt();
    let exp_i = 12.0 / z_mag;
    let exp_p = exp_i * exp_i * 100.0;
    let exp_phi = x_net.atan2(100.0);

    let i_mag = &res["bound_vars"]["I_mag"];
    assert_eq!(i_mag["unit"], "A");
    assert!((i_mag["value"].as_f64().unwrap() - exp_i).abs() < 1e-10, "{i_mag}");
    assert!(i_mag["err_rss"].as_f64().unwrap() > 0.0, "uncertainty from R must propagate through c_div & c_mag");

    let p = &res["bound_vars"]["P"];
    assert_eq!(p["unit"], "W");
    assert!((p["value"].as_f64().unwrap() - exp_p).abs() < 1e-10, "{p}");

    let phi = &res["bound_vars"]["phi"];
    assert!((phi["value"].as_f64().unwrap() - exp_phi).abs() < 1e-10, "{phi}");
}

#[test]
fn kirchhoff_two_loop_solve_linear_with_si_units_and_rss_uncertainty() {
    let mut eng = engine();
    for cmd in [
        json!({"op": "assert", "s": "R1", "r": "res", "o": 100.0, "err": 1.0, "unit": "ohm"}),
        json!({"op": "assert", "s": "R2", "r": "res", "o": 200.0, "err": 2.0, "unit": "ohm"}),
        json!({"op": "assert", "s": "R3", "r": "res", "o": 50.0, "err": 0.5, "unit": "ohm"}),
        json!({"op": "assert", "s": "V1", "r": "volt", "o": 12.0, "unit": "V"}),
        json!({"op": "assert", "s": "V2", "r": "volt", "o": 5.0, "unit": "V"}),
    ] {
        assert_eq!(run(&mut eng, &cmd)["ok"], true, "{cmd}");
    }
    // 150*I1 - 50*I2 = 12; -50*I1 + 250*I2 = 5 -> det = 35000 -> I1 = 3250/35000 = 13/140 A, I2 = 1350/35000 = 27/700 A
    let res = run(&mut eng, &json!({
        "op": "eval",
        "code": "I = solve_linear([R1 + R3, -R3, -R3, R2 + R3], [V1, V2]); I1 = I[0]; I2 = I[1]"
    }));
    assert_eq!(res["ok"], true, "{res}");
    let i1 = &res["bound_vars"]["I1"];
    let i2 = &res["bound_vars"]["I2"];
    assert_eq!(i1["unit"], "A");
    assert_eq!(i2["unit"], "A");
    assert!((i1["value"].as_f64().unwrap() - 13.0 / 140.0).abs() < 1e-12, "{i1}");
    assert!((i2["value"].as_f64().unwrap() - 27.0 / 700.0).abs() < 1e-12, "{i2}");
    assert!(i1["err_rss"].as_f64().unwrap() > 0.0, "RSS error must propagate through Gaussian elimination");

    // Singular matrix must be cleanly refused
    let bad = run(&mut eng, &json!({"op": "eval", "code": "solve_linear([1, 2, 2, 4], [3, 6])"}));
    assert_eq!(bad["ok"], false, "{bad}");
    assert_eq!(bad["code"], "ERR_DOMAIN");

    // Division by complex zero must be refused
    let bad_c = run(&mut eng, &json!({"op": "eval", "code": "c_div([1, 2], [0, 0])"}));
    assert_eq!(bad_c["ok"], false, "{bad_c}");
    assert_eq!(bad_c["code"], "ERR_DOMAIN");
}

#[test]
fn mechatronics_quantum_and_microscopy_units() {
    let mut eng = engine();
    for cmd in [
        json!({"op": "assert", "s": "w_motor", "r": "speed", "o": 3000.0, "unit": "rpm"}),
        json!({"op": "assert", "s": "tau_m", "r": "torque", "o": 2.5, "unit": "N*m"}),
        json!({"op": "assert", "s": "lam", "r": "wavelength", "o": 5000.0, "unit": "Å"}),
        json!({"op": "assert", "s": "dt_laser", "r": "pulse", "o": 100.0, "unit": "fs"}),
        json!({"op": "assert", "s": "C_gate", "r": "cap", "o": 10.0, "unit": "fF"}),
    ] {
        assert_eq!(run(&mut eng, &cmd)["ok"], true, "{cmd}");
    }
    let p_mech = run(&mut eng, &json!({"op": "eval", "code": "tau_m * w_motor"}));
    assert_eq!(p_mech["ok"], true, "{p_mech}");
    assert_eq!(p_mech["unit"], "W");
    assert!((p_mech["value"].as_f64().unwrap() - 2.5 * 3000.0 * 2.0 * PI / 60.0).abs() < 1e-9);

    let l_nm = run(&mut eng, &json!({"op": "eval", "code": "lam"}));
    assert!((l_nm["value"].as_f64().unwrap() - 5e-7).abs() < 1e-18);

    let t_s = run(&mut eng, &json!({"op": "eval", "code": "dt_laser"}));
    assert!((t_s["value"].as_f64().unwrap() - 1e-13).abs() < 1e-24);

    let c_f = run(&mut eng, &json!({"op": "eval", "code": "C_gate"}));
    assert!((c_f["value"].as_f64().unwrap() - 1e-14).abs() < 1e-25);
}
