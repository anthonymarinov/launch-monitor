use crate::{analyze, capture::read_json, sim::Truth};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{collections::HashMap, path::Path};

#[derive(Serialize)]
pub struct Score {
    track_fraction: f64,
    position_rmse_mm: f64,
    launch_velocity_error_mps: f64,
    spin_rate_error_rpm: Option<f64>,
    spin_axis_error_deg: Option<f64>,
    pub passed: bool,
}

pub fn score(dir: &Path, report: &analyze::Report) -> Result<Score> {
    let truth: Truth = read_json(&dir.join("truth.json"))?;
    let positions: HashMap<_, _> = truth.positions.iter().copied().collect();
    ensure!(
        !positions.is_empty()
            && positions.len() == truth.positions.len()
            && positions.len() == report.exposures,
        "invalid ground-truth exposure count"
    );
    let mut squared_error = 0.;
    for p in &report.track {
        let target = positions
            .get(&p.time_us)
            .context("missing ground-truth position")?;
        squared_error += (p.center_m - target).norm_squared();
    }
    let track_fraction = report.track.len() as f64 / positions.len() as f64;
    let position_rmse_mm = 1000. * (squared_error / report.track.len() as f64).sqrt();
    let launch_velocity_error_mps = (report.velocity_mps - truth.velocity_mps).norm();
    let expected_rpm = truth.spin_rad_s.norm() * 60. / std::f64::consts::TAU;
    let spin_rate_error_rpm = report.spin_rpm.map(|rpm| (rpm - expected_rpm).abs());
    let expected_axis = truth.spin_rad_s.try_normalize(1e-6);
    let spin_axis_error_deg = report
        .spin_axis
        .zip(expected_axis)
        .map(|(a, b)| a.dot(&b).clamp(-1., 1.).acos().to_degrees());
    let spin_ok = if truth.marked {
        spin_rate_error_rpm.is_some_and(|err| err <= 150.)
            && (expected_axis.is_none() || spin_axis_error_deg.is_some_and(|err| err <= 5.))
    } else {
        report.spin_rad_s.is_none()
    };
    let passed = track_fraction >= 0.8
        && position_rmse_mm <= 2.
        && launch_velocity_error_mps <= 0.75
        && spin_ok;
    Ok(Score {
        track_fraction,
        position_rmse_mm,
        launch_velocity_error_mps,
        spin_rate_error_rpm,
        spin_axis_error_deg,
        passed,
    })
}
