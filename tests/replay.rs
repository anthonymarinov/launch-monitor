use serde_json::Value;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn cli(command: &str, dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_launch-monitor"))
        .arg(command)
        .arg(dir)
        .args(args)
        .output()
        .unwrap()
}

fn success(output: Output) -> Vec<u8> {
    assert!(
        output.status.success(),
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    output.stdout
}

fn report(command: &str, dir: &Path) -> Value {
    serde_json::from_slice(&success(cli(command, dir, &[]))).unwrap()
}

#[test]
fn stereo_replay_uses_images_without_ground_truth() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("stereo");
    success(cli("simulate", &dir, &[]));
    assert_eq!(report("evaluate", &dir)["passed"], true);
    fs::remove_file(dir.join("truth.json")).unwrap();
    let result = report("analyze", &dir);
    assert_eq!(result["launch_time_us"], 1875);
    assert_eq!(result["track"].as_array().unwrap().len(), 17);
    assert!((result["speed_mps"].as_f64().unwrap() - 55.).abs() < 0.5);
    assert!((result["elevation_deg"].as_f64().unwrap() - 14.).abs() < 1.);
    assert!((result["azimuth_deg"].as_f64().unwrap() - 4.).abs() < 1.);
    assert!((result["spin_rpm"].as_f64().unwrap() - 3200.).abs() < 150.);

    // A fresh camera exposure cannot be inferred from a duplicate file.
    for cam in ["cam1", "cam2"] {
        for i in 1..17 {
            fs::copy(
                dir.join(cam).join("0000.png"),
                dir.join(cam).join(format!("{i:04}.png")),
            )
            .unwrap();
        }
    }
    let still = cli("analyze", &dir, &[]);
    assert!(!still.status.success());
    assert!(String::from_utf8_lossy(&still.stderr).contains("no sustained launch"));
}

#[test]
fn imperial_shot_units_match_the_metric_measurements() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("imperial");
    success(cli(
        "simulate",
        &dir,
        &["--speed-mph", "100", "--azimuth-deg", "-7"],
    ));
    let shot = report("analyze", &dir);
    let mph = shot["speed_mph"].as_f64().unwrap();
    assert!((mph - 100.).abs() < 1.);
    assert!((mph * 0.44704 - shot["speed_mps"].as_f64().unwrap()).abs() < 1e-10);
    for point in shot["track"].as_array().unwrap() {
        for (axis, field, meters_per_unit) in [
            (0, "downrange_yd", 0.9144),
            (1, "left_offset_yd", 0.9144),
            (2, "height_ft", 0.3048),
        ] {
            let meters = point["center_m"][axis].as_f64().unwrap();
            assert!((point[field].as_f64().unwrap() * meters_per_unit - meters).abs() < 1e-10);
        }
    }
}

#[test]
fn camera_count_and_missing_views() {
    let temp = tempfile::tempdir().unwrap();
    for count in ["2", "3", "4"] {
        let dir = temp.path().join(count);
        success(cli(
            "simulate",
            &dir,
            &[
                "--cameras",
                count,
                "--degraded",
                "--speed-mps",
                "46",
                "--spin-rpm",
                "4400",
                "--tilt-deg",
                "-27",
                "--azimuth-deg",
                "-7",
            ],
        ));
        let result = report("analyze", &dir);
        let points = result["track"].as_array().unwrap();
        assert_eq!(points.len(), if count == "2" { 16 } else { 17 });
        if count != "2" {
            assert_eq!(
                points[8]["views_used"].as_u64().unwrap(),
                count.parse::<u64>().unwrap() - 1
            );
        }
        assert_eq!(report("evaluate", &dir)["passed"], true);
    }
}

#[test]
fn late_view_is_excluded_and_unmarked_ball_has_no_spin_estimate() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("late");
    success(cli(
        "simulate",
        &dir,
        &["--cameras", "3", "--camera2-delay-us", "80", "--unmarked"],
    ));
    let result = report("analyze", &dir);
    assert_eq!(result["rejected_timing_views"], 17);
    assert!(result["spin_rpm"].is_null());
    assert!(
        result["track"]
            .as_array()
            .unwrap()
            .iter()
            .all(|p| p["views_used"] == 2)
    );
    assert_eq!(report("evaluate", &dir)["passed"], true);

    let manifest_path = dir.join("capture.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    for e in manifest["exposures"].as_array_mut().unwrap() {
        e["views"].as_array_mut().unwrap().truncate(2);
    }
    fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let failure = cli("analyze", &dir, &[]);
    assert!(!failure.status.success());
    assert!(String::from_utf8_lossy(&failure.stderr).contains("insufficient 3D track"));
}

#[test]
fn bundled_shot_replay_embeds_images_and_measured_overlays() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/stereo");
    let html = String::from_utf8(success(cli("replay", &dir, &[]))).unwrap();
    let data = html
        .split_once(r#"<script type="application/json" id="shot">"#)
        .unwrap()
        .1;
    let replay: Value = serde_json::from_str(data.split_once("</script>").unwrap().0).unwrap();
    assert_eq!(replay["report"], report("analyze", &dir));
    assert_eq!(
        replay["exposures"][8]["time_us"],
        replay["report"]["track"][8]["time_us"]
    );
    for camera in ["cam1", "cam2"] {
        let png = replay["exposures"][8]["views"][camera]["png"]
            .as_str()
            .unwrap();
        assert!(png.starts_with("iVBORw0KGgo"));
        let marks = &replay["report"]["track"][8]["observations"][camera]["dots"];
        assert!(!marks.as_array().unwrap().is_empty());
    }
    assert_eq!(report("evaluate", &dir)["passed"], true);
}
