//! Optional regression on the locally supplied recording. The labels were made
//! before the tracker change. The contact frame has no reliable reference center.
use serde_json::Value;
use std::{path::Path, process::Command};

#[test]
#[ignore = "requires the local data/swing.mov and ffmpeg"]
fn local_swing_ball_track() {
    let video = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/swing.mov");
    assert!(video.exists(), "missing {}", video.display());
    let result = Command::new(env!("CARGO_BIN_EXE_launch-monitor"))
        .arg("track2d")
        .arg(video)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let frames: Vec<Value> = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(frames.len(), 86);
    assert!(
        frames
            .windows(2)
            .all(|w| w[0]["presentation_us"].as_u64() < w[1]["presentation_us"].as_u64())
    );
    for (i, x, y, tolerance) in [
        (0, 347., 1220., 10.),
        (27, 347., 1220., 10.),
        (29, 608., 1093., 20.),
        (30, 761., 1027., 12.),
        (31, 862., 982., 12.),
        (32, 1006., 923., 12.),
        (33, 1050., 903., 20.),
    ] {
        let center = &frames[i]["ball"]["center"];
        let dx = center[0].as_f64().unwrap() - x;
        let dy = center[1].as_f64().unwrap() - y;
        assert!(dx.hypot(dy) <= tolerance, "frame {i}: {center}");
    }
    assert!(frames[28]["ball"].is_null(), "ambiguous club/ball contact");
    assert_eq!(frames[33]["ball"]["clipped"], true);
    assert!(frames[34..].iter().all(|f| f["ball"].is_null()));
}
