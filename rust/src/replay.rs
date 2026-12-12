//! Package a measured shot and its input images for offline inspection.
use crate::{
    analyze,
    capture::{Camera, Capture, read_json},
};
use anyhow::{Context, Result};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::Serialize;
use std::{collections::BTreeMap, fs, io::Write, path::Path};

#[derive(Serialize)]
struct View {
    // A late frame has no image payload because it did not enter the analyzer.
    png: Option<String>,
}

#[derive(Serialize)]
struct ReplayExposure<'a> {
    time_us: u64,
    views: BTreeMap<&'a str, View>,
}

#[derive(Serialize)]
struct Replay<'a> {
    cameras: &'a [Camera],
    exposures: Vec<ReplayExposure<'a>>,
    report: analyze::Report,
}

pub fn write(dir: &Path, mut output: impl Write) -> Result<()> {
    let capture: Capture = read_json(&dir.join("capture.json"))?;
    let report = analyze::measure(dir, &capture)?;
    let mut exposures = Vec::new();
    for exposure in &capture.exposures {
        let mut views = BTreeMap::new();
        for frame in &exposure.views {
            let png = if frame.in_sync(exposure.time_us) {
                let path = dir.join(&frame.image);
                let bytes =
                    fs::read(&path).with_context(|| format!("embedding {}", path.display()))?;
                Some(STANDARD.encode(bytes))
            } else {
                None
            };
            views.insert(frame.camera.as_str(), View { png });
        }
        exposures.push(ReplayExposure {
            time_us: exposure.time_us,
            views,
        });
    }
    let data = Replay {
        cameras: &capture.cameras,
        exposures,
        report,
    };
    // Camera IDs are supplied by the capture. Escape '<' so an ID cannot close the data element.
    let encoded = serde_json::to_string(&data)?.replace('<', "\\u003c");
    let (head, tail) = include_str!("replay.html")
        .split_once("<!--SHOT_DATA-->")
        .expect("replay template data slot");
    write!(output, "{head}{encoded}{tail}")?;
    Ok(())
}
