use crate::capture::{Camera, Capture, Exposure, Frame, Pixel, Vec3, write_json};
use crate::units::MPS_PER_MPH;
use anyhow::{Context, Result, ensure};
use clap::Args;
use image::{GrayImage, Luma};
use nalgebra::{Unit, UnitQuaternion};
use serde::{Deserialize, Serialize};
use std::{fs, path::PathBuf};

#[derive(Args)]
pub struct Simulation {
    /// New output directory (created once per capture).
    pub dir: PathBuf,
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u8).range(2..=4))]
    pub cameras: u8,
    /// Launch ball speed in miles per hour.
    #[arg(long, conflicts_with = "speed_mps")]
    pub speed_mph: Option<f64>,
    /// Launch ball speed in meters per second.
    #[arg(long, default_value_t = 55.)]
    pub speed_mps: f64,
    #[arg(long, default_value_t = 14.)]
    pub elevation_deg: f64,
    /// Positive azimuth is left of the target line.
    #[arg(long, default_value_t = 4., allow_hyphen_values = true)]
    pub azimuth_deg: f64,
    #[arg(long, default_value_t = 3200.)]
    pub spin_rpm: f64,
    /// Tilt the backspin axis toward world up.
    #[arg(long, default_value_t = 18., allow_hyphen_values = true)]
    pub tilt_deg: f64,
    /// Time between triggers in microseconds.
    #[arg(long, default_value_t = 625, value_parser = clap::value_parser!(u32).range(100..=10000))]
    pub period_us: u32,
    /// Delay the second camera relative to the shared trigger, in microseconds.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=10000))]
    pub camera2_delay_us: u32,
    /// Render a plain white ball to test missing spin measurements.
    #[arg(long)]
    pub unmarked: bool,
    /// Add deterministic sensor noise, short exposure blur, and a missing view.
    #[arg(long)]
    pub degraded: bool,
}

#[derive(Serialize, Deserialize)]
pub struct Truth {
    pub marked: bool,
    pub velocity_mps: Vec3,
    pub spin_rad_s: Vec3,
    pub positions: Vec<(u64, Vec3)>,
}

const BALL_RADIUS_M: f64 = 0.02135;
const PRE_LAUNCH_FRAMES: u64 = 3;
const FLIGHT_FRAMES: u64 = 14;

fn rig(index: usize) -> Camera {
    let positions = [
        Vec3::new(-0.12, -0.76, 0.24),
        Vec3::new(0.67, -0.63, 0.43),
        Vec3::new(0.32, -0.14, 0.90),
        Vec3::new(0.39, 0.76, 0.37),
    ];
    let center = positions[index];
    let forward = (Vec3::new(0.23, 0., 0.07) - center).normalize();
    // Align the long image dimension with early flight, including the overhead view.
    let right = (Vec3::x() - forward * forward.x).normalize();
    Camera {
        id: format!("cam{}", index + 1),
        center_m: center,
        right,
        down: forward.cross(&right),
        forward,
        width: 768,
        height: 320,
        fx: 1070.,
        fy: 1070.,
        cx: 383.5,
        cy: 159.5,
    }
}

// Unevenly spaced ink dots fixed to the sphere. The detector has no copy of this pattern.
fn markings() -> Vec<Vec3> {
    (0..19)
        .map(|i| {
            let z = 1. - 2. * (i as f64 + 0.5) / 19.;
            let phi = i as f64 * 2.399963 + 0.08 * (i as f64).sin();
            Vec3::new(
                (1. - z * z).sqrt() * phi.cos(),
                (1. - z * z).sqrt() * phi.sin(),
                z,
            )
        })
        .collect()
}

struct Shot {
    velocity: Vec3,
    spin: Vec3,
    dots: Vec<Vec3>,
}

impl Shot {
    fn position(&self, t: f64) -> Vec3 {
        let t = t.max(0.);
        Vec3::new(0., 0., 0.035) + self.velocity * t - Vec3::z() * (4.905 * t * t)
    }

    fn render(&self, camera: &Camera, frame: u64, t: f64, degraded: bool) -> GrayImage {
        let times = if degraded {
            vec![t - 20e-6, t, t + 20e-6]
        } else {
            vec![t]
        };
        let samples: Vec<_> = times
            .into_iter()
            .map(|time| {
                let rotation = UnitQuaternion::from_scaled_axis(self.spin * time.max(0.));
                let dots: Vec<_> = self.dots.iter().map(|p| rotation * p).collect();
                (self.position(time) - camera.center_m, dots)
            })
            .collect();
        let mut image = GrayImage::from_fn(camera.width, camera.height, |x, y| {
            let noise = if degraded {
                let mut n = (x + y * camera.width).wrapping_add((frame as u32 + 1) * 9901);
                n = (n ^ (n >> 16)).wrapping_mul(0x45d9f3b);
                (n >> 28) as u8
            } else {
                0
            };
            Luma([32 + (y / 16) as u8 + noise])
        });
        let Some(center) = camera.project(self.position(t)) else {
            return image;
        };
        // Bound pixel work conservatively. Each included ray intersects a 3D sphere.
        let depth = (self.position(t) - camera.center_m).dot(&camera.forward);
        let margin = (camera.fx * BALL_RADIUS_M / depth * 1.5 + 5.).ceil();
        let bounds = |center: f64, size: u32| {
            (center - margin).floor().clamp(0., size as f64) as u32
                ..(center + margin + 1.).ceil().clamp(0., size as f64) as u32
        };
        for y in bounds(center.y, image.height()) {
            for x in bounds(center.x, image.width()) {
                let ray = camera.ray(Pixel::new(x as f64, y as f64));
                let bg = image.get_pixel(x, y)[0] as f64;
                let mut sum = 0.;
                for (offset, dots) in &samples {
                    let along = ray.dot(offset);
                    let discr =
                        BALL_RADIUS_M * BALL_RADIUS_M - (offset.norm_squared() - along * along);
                    if discr <= 0. {
                        sum += bg;
                        continue;
                    }
                    let normal = (ray * (along - discr.sqrt()) - offset) / BALL_RADIUS_M;
                    let shade = 204.
                        + 42.
                            * normal
                                .dot(&Unit::new_normalize(Vec3::new(-0.3, -0.6, 0.9)))
                                .max(0.);
                    sum += if dots.iter().any(|dot| normal.dot(dot) > 0.991) {
                        31.
                    } else {
                        shade
                    };
                }
                let intensity = sum / samples.len() as f64;
                image.put_pixel(x, y, Luma([intensity.round() as u8]));
            }
        }
        image
    }
}

pub fn generate(args: &Simulation) -> Result<()> {
    let speed_mps = args
        .speed_mph
        .map_or(args.speed_mps, |mph| mph * MPS_PER_MPH);
    ensure!(
        speed_mps > 0.
            && speed_mps.is_finite()
            && args.spin_rpm >= 0.
            && args.spin_rpm.is_finite()
            && [args.tilt_deg, args.elevation_deg, args.azimuth_deg]
                .iter()
                .all(|v| v.is_finite()),
        "invalid shot parameters"
    );
    let (el, az, tilt) = (
        args.elevation_deg.to_radians(),
        args.azimuth_deg.to_radians(),
        args.tilt_deg.to_radians(),
    );
    let downrange = Vec3::new(az.cos(), az.sin(), 0.);
    let backspin = downrange.cross(&Vec3::z());
    let shot = Shot {
        velocity: speed_mps * (el.cos() * downrange + el.sin() * Vec3::z()),
        spin: args.spin_rpm * std::f64::consts::TAU / 60.
            * (tilt.cos() * backspin + tilt.sin() * Vec3::z()),
        dots: if args.unmarked {
            Vec::new()
        } else {
            markings()
        },
    };
    if let Some(parent) = args.dir.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&args.dir)
        .with_context(|| format!("creating new capture {}", args.dir.display()))?;
    let cameras: Vec<_> = (0..args.cameras as usize).map(rig).collect();
    let mut exposures = Vec::new();
    let mut positions = Vec::new();
    for c in &cameras {
        fs::create_dir(args.dir.join(&c.id))?;
    }
    let launch_us = PRE_LAUNCH_FRAMES * u64::from(args.period_us);
    let since_launch = |us: u64| (us as f64 - launch_us as f64) * 1e-6;
    for i in 0..FLIGHT_FRAMES + PRE_LAUNCH_FRAMES {
        let time_us = i * u64::from(args.period_us);
        let mut views = Vec::new();
        for (idx, c) in cameras.iter().enumerate() {
            if args.degraded && i == PRE_LAUNCH_FRAMES + 5 && idx == 1 {
                continue;
            }
            let image = PathBuf::from(&c.id).join(format!("{i:04}.png"));
            let captured_us = time_us
                + if idx == 1 {
                    u64::from(args.camera2_delay_us)
                } else {
                    0
                };
            shot.render(c, i, since_launch(captured_us), args.degraded)
                .save(args.dir.join(&image))?;
            views.push(Frame {
                camera: c.id.clone(),
                captured_us,
                image,
            });
        }
        exposures.push(Exposure { time_us, views });
        positions.push((time_us, shot.position(since_launch(time_us))));
    }
    write_json(
        &args.dir.join("truth.json"),
        &Truth {
            marked: !args.unmarked,
            velocity_mps: shot.velocity,
            spin_rad_s: shot.spin,
            positions,
        },
    )?;
    write_json(
        &args.dir.join("capture.json"),
        &Capture {
            version: 1,
            ball_radius_m: BALL_RADIUS_M,
            cameras,
            exposures,
        },
    )
}
