use crate::{detect::Detection, tracker::BallTracker};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{fs, path::Path, process::Command};

#[derive(Serialize)]
pub struct FrameResult {
    frame: usize,
    presentation_us: u64,
    ball: Option<Detection>,
}

pub fn run(video: &Path) -> Result<Vec<FrameResult>> {
    let frames = tempfile::tempdir()?;
    let status = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(video)
        .args([
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-enc_time_base",
            "1:1000000",
            "-frame_pts",
            "1",
            "-pix_fmt",
            "rgb24",
        ])
        .arg(frames.path().join("%016d.png"))
        .status()
        .context("starting ffmpeg")?;
    ensure!(
        status.success(),
        "ffmpeg could not decode {}",
        video.display()
    );
    let mut images = Vec::new();
    for file in fs::read_dir(frames.path())? {
        let path = file?.path();
        let time = path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("missing frame timestamp")?
            .parse::<u64>()?;
        images.push((time, path));
    }
    images.sort_by_key(|(time, _)| *time);
    ensure!(!images.is_empty(), "no video frames");
    let load = |path: &Path| -> Result<_> { Ok(image::open(path)?.into_luma8()) };
    let mut tracker = BallTracker::new(load(&images[0].1)?, &load(&images.last().unwrap().1)?);
    images
        .iter()
        .enumerate()
        .map(|(frame, (time, path))| {
            let image = load(path)?;
            let ball = tracker.as_mut().and_then(|t| t.observe(&image, *time));
            Ok(FrameResult {
                frame,
                presentation_us: *time,
                ball,
            })
        })
        .collect()
}
