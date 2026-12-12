use crate::{
    capture::{Capture, Vec3, read_json},
    detect::Detection,
    geometry::triangulate,
    spin::{dot_normals, interval_spin},
    tracker::BallTracker,
    units::{METERS_PER_FOOT, METERS_PER_YARD, MPS_PER_MPH},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{collections::BTreeMap, path::Path};

#[derive(Serialize)]
pub struct Point {
    pub time_us: u64,
    pub center_m: Vec3,
    pub downrange_yd: f64,
    pub left_offset_yd: f64,
    pub height_ft: f64,
    pub views_used: usize,
    pub observations: BTreeMap<String, Detection>,
    pub reprojection_rms_px: f64,
}
#[derive(Serialize)]
pub struct Report {
    pub exposures: usize,
    pub rejected_timing_views: usize,
    pub launch_time_us: u64,
    pub track: Vec<Point>,
    pub velocity_mps: Vec3,
    pub speed_mph: f64,
    pub speed_mps: f64,
    pub elevation_deg: f64,
    pub azimuth_deg: f64,
    pub spin_rad_s: Option<Vec3>,
    pub spin_rpm: Option<f64>,
    pub spin_axis: Option<Vec3>,
    pub spin_intervals: usize,
}

pub fn run(dir: &Path) -> Result<Report> {
    let capture = read_json(&dir.join("capture.json"))?;
    measure(dir, &capture)
}

pub fn measure(dir: &Path, capture: &Capture) -> Result<Report> {
    let cameras = capture.validate()?;
    let mut track = Vec::new();
    let mut rejected_timing_views = 0;
    let mut previous = None;
    let mut spin_samples = Vec::new();
    let mut trackers = BTreeMap::new();
    for camera in &capture.cameras {
        let mut frames = capture.exposures.iter().flat_map(|e| {
            e.views
                .iter()
                .filter(move |f| f.camera == camera.id && f.in_sync(e.time_us))
        });
        if let Some(first) = frames.next() {
            let last = frames.next_back().unwrap_or(first);
            if let Some(tracker) = BallTracker::new(
                camera.read_image(dir, first)?,
                &camera.read_image(dir, last)?,
            ) {
                trackers.insert(camera.id.as_str(), tracker);
            }
        }
    }
    for exposure in &capture.exposures {
        let mut views = Vec::new();
        for frame in &exposure.views {
            // All exposure midpoints share a clock. Ten microseconds represents
            // 0.7 mm of travel at 70 m/s relative to the reconstruction time.
            if !frame.in_sync(exposure.time_us) {
                rejected_timing_views += 1;
                continue;
            }
            let camera = cameras[frame.camera.as_str()];
            let image = camera.read_image(dir, frame)?;
            if let Some(tracker) = trackers.get_mut(frame.camera.as_str())
                && let Some(observation) = tracker.observe(&image, frame.captured_us)
            {
                views.push((camera, observation));
            }
        }
        let centers: Vec<_> = views
            .iter()
            .map(|(cam, ball)| (*cam, ball.center))
            .collect();
        let Some((center, rms)) = triangulate(&centers) else {
            previous = None;
            continue;
        };
        let normals = views
            .iter()
            .map(|(cam, det)| {
                (
                    cam.id.clone(),
                    dot_normals(cam, &det.dots, center, capture.ball_radius_m),
                )
            })
            .collect();
        if let Some((time, ref before)) = previous
            && let Some(spin) =
                interval_spin(before, &normals, (exposure.time_us - time) as f64 * 1e-6)
        {
            spin_samples.push((time, spin));
        }
        previous = Some((exposure.time_us, normals));
        track.push(Point {
            time_us: exposure.time_us,
            center_m: center,
            downrange_yd: center.x / METERS_PER_YARD,
            left_offset_yd: center.y / METERS_PER_YARD,
            height_ft: center.z / METERS_PER_FOOT,
            views_used: views.len(),
            reprojection_rms_px: rms,
            observations: views
                .into_iter()
                .map(|(cam, detection)| (cam.id.clone(), detection))
                .collect(),
        });
    }
    fit_shot(
        track,
        spin_samples,
        capture.exposures.len(),
        rejected_timing_views,
    )
}

fn fit_shot(
    track: Vec<Point>,
    mut spin_samples: Vec<(u64, Vec3)>,
    exposures: usize,
    rejected_timing_views: usize,
) -> Result<Report> {
    ensure!(
        track.len() >= 3,
        "insufficient 3D track ({} valid synchronized exposures, need 3)",
        track.len()
    );
    // Find two successive moving intervals to exclude pre-impact observations.
    let moving = |a: &Point, b: &Point| {
        (a.center_m - b.center_m).norm() / ((b.time_us - a.time_us) as f64 * 1e-6) > 3.
    };
    let start = track
        .windows(3)
        .position(|w| moving(&w[0], &w[1]) && moving(&w[1], &w[2]))
        .context("no sustained launch motion")?;
    let flight = &track[start..];
    let origin = flight[0].time_us;
    spin_samples.retain(|(time, _)| *time >= origin);
    let times: Vec<_> = flight
        .iter()
        .map(|p| (p.time_us - origin) as f64 * 1e-6)
        .collect();
    let mean_time = times.iter().sum::<f64>() / times.len() as f64;
    let mut sum = Vec3::zeros();
    let mut variance = 0.;
    for (p, &t) in flight.iter().zip(&times) {
        sum += (p.center_m + Vec3::z() * (4.905 * t * t)) * (t - mean_time);
        variance += (t - mean_time).powi(2);
    }
    let velocity = sum / variance;
    let spin = (spin_samples.len() >= 2)
        .then(|| spin_samples.iter().map(|(_, s)| s).sum::<Vec3>() / spin_samples.len() as f64);
    let speed_mps = velocity.norm();
    Ok(Report {
        exposures,
        rejected_timing_views,
        launch_time_us: origin,
        track,
        velocity_mps: velocity,
        speed_mph: speed_mps / MPS_PER_MPH,
        speed_mps,
        elevation_deg: velocity.z.atan2(velocity.x.hypot(velocity.y)).to_degrees(),
        azimuth_deg: velocity.y.atan2(velocity.x).to_degrees(),
        spin_rad_s: spin,
        spin_rpm: spin.map(|s| s.norm() * 60. / std::f64::consts::TAU),
        spin_axis: spin.and_then(|v| v.try_normalize(1e-6)),
        spin_intervals: spin_samples.len(),
    })
}
