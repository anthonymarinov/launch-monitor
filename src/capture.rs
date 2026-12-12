use anyhow::{Context, Result, ensure};
use nalgebra::{Matrix3, Vector2, Vector3};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

pub type Vec3 = Vector3<f64>;
pub type Pixel = Vector2<f64>;

pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_reader(BufReader::new(
        File::open(path).with_context(|| path.display().to_string())?,
    ))
    .with_context(|| format!("reading {}", path.display()))
}

pub fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    serde_json::to_writer_pretty(&mut writer, value)?;
    writer.flush()?;
    Ok(())
}

/// Camera axes in world coordinates. Pixels increase along right and down.
#[derive(Serialize, Deserialize, Clone)]
pub struct Camera {
    pub id: String,
    pub center_m: Vec3,
    pub right: Vec3,
    pub down: Vec3,
    pub forward: Vec3,
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

impl Camera {
    pub fn read_image(&self, dir: &Path, frame: &Frame) -> Result<image::GrayImage> {
        let path = dir.join(&frame.image);
        let image = image::open(&path)
            .with_context(|| format!("reading {}", path.display()))?
            .into_luma8();
        ensure!(
            image.dimensions() == (self.width, self.height),
            "image dimensions disagree with camera {}",
            self.id
        );
        Ok(image)
    }

    pub fn ray(&self, p: Pixel) -> Vec3 {
        (self.forward
            + self.right * ((p.x - self.cx) / self.fx)
            + self.down * ((p.y - self.cy) / self.fy))
            .normalize()
    }

    pub fn project(&self, p: Vec3) -> Option<Pixel> {
        let d = p - self.center_m;
        let depth = d.dot(&self.forward);
        (depth > 0.).then(|| {
            Pixel::new(
                self.fx * d.dot(&self.right) / depth + self.cx,
                self.fy * d.dot(&self.down) / depth + self.cy,
            )
        })
    }
}

#[derive(Serialize, Deserialize)]
pub struct Frame {
    pub camera: String,
    pub captured_us: u64,
    pub image: PathBuf,
}

impl Frame {
    pub fn in_sync(&self, group_time_us: u64) -> bool {
        self.captured_us.abs_diff(group_time_us) <= 10
    }
}

#[derive(Serialize, Deserialize)]
pub struct Exposure {
    pub time_us: u64,
    pub views: Vec<Frame>,
}

#[derive(Serialize, Deserialize)]
pub struct Capture {
    pub version: u32,
    pub ball_radius_m: f64,
    pub cameras: Vec<Camera>,
    pub exposures: Vec<Exposure>,
}

impl Capture {
    pub fn validate(&self) -> Result<HashMap<&str, &Camera>> {
        ensure!(
            self.version == 1,
            "unsupported capture version {}",
            self.version
        );
        ensure!(
            self.ball_radius_m.is_finite() && self.ball_radius_m > 0.,
            "invalid ball radius"
        );
        let mut cameras = HashMap::new();
        for c in &self.cameras {
            ensure!(
                !c.id.is_empty() && cameras.insert(c.id.as_str(), c).is_none(),
                "empty or duplicate camera ID"
            );
            ensure!(
                c.width > 0 && c.height > 0 && c.fx > 0. && c.fy > 0.,
                "invalid intrinsics for {}",
                c.id
            );
            let axes = Matrix3::from_columns(&[c.right, c.down, c.forward]);
            ensure!(
                (axes.transpose() * axes - Matrix3::identity()).norm() < 1e-5
                    && axes.determinant() > 0.,
                "invalid camera axes for {}",
                c.id
            );
        }
        ensure!(cameras.len() >= 2, "need at least two calibrated cameras");
        ensure!(
            self.exposures
                .windows(2)
                .all(|w| w[1].time_us > w[0].time_us),
            "timestamps must increase"
        );
        for exposure in &self.exposures {
            let mut seen = HashSet::new();
            for frame in &exposure.views {
                ensure!(
                    cameras.contains_key(frame.camera.as_str()) && seen.insert(&frame.camera),
                    "unknown or duplicate camera {} at {} us",
                    frame.camera,
                    exposure.time_us
                );
            }
        }
        Ok(cameras)
    }
}
