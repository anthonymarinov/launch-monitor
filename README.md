# Golf launch monitor

This DIY golf launch monitor measures one shot at a time from a fixed, calibrated camera rig. The Rust tracker estimates ball speed, launch elevation, horizontal launch direction, and marked-ball spin from synchronized grayscale images. It runs on the CPU using Cargo, with Rust PNG decoding and linear algebra.

## Inspect the stereo example

![Two camera frames with detected centers and markings above a side view of the reconstructed flight](examples/replay.png)

From the repository root, generate an interactive replay of the bundled shot.

```sh
cargo run --release --locked -- replay examples/stereo > replay.html
```

Open `replay.html` in a browser. Play or scrub the exposures to see each camera's detected center, ball markings and accepted track. Ball speed is displayed in mph. Both projections show downrange distance in yards. The side view shows height in feet, and the top view shows lateral offset in yards. The frame time is relative to the detected launch. Playback advances slowly for inspection. The page embeds its images and runs offline. The [slow-motion camera footage](examples/stereo/stereo-slow.mp4) shows the same input without overlays.

## Run a virtual shot

Run these commands from the repository root with a current stable Rust toolchain.

```sh
cargo run --release --locked -- simulate captures/first-shot
cargo run --release --locked -- analyze captures/first-shot
cargo run --release --locked -- evaluate captures/first-shot
cargo test --release --locked
```

`simulate` creates a new directory, writes the camera calibration and timestamped PNG paths to `capture.json`, and stores the exact trajectory and angular velocity in `truth.json`. Choose a fresh directory for each simulation. The default shot uses two virtual cameras, a short stationary lead-in, and 14 exposures from launch onward at 1,600 frames/s.

`analyze` reads only the manifest and pixels. Its JSON output includes `speed_mph` and per-frame `downrange_yd`, `left_offset_yd`, and `height_ft` in the calibrated world frame. It also includes the original SI measurements, contributing view count, reprojection error in pixels, fitted velocity, angles in degrees, spin in RPM, and spin axis in world coordinates. Redirect stdout to save a report. World X points downrange, Y left of the target line, and Z up. A positive spin vector follows the right-hand rule.

`evaluate` replays the same images, then compares the result with ground truth. It exits unsuccessfully if less than 80% of exposure groups yield 3D points, position RMSE exceeds 2 mm, launch velocity vector error exceeds 0.75 m/s, spin rate error exceeds 150 RPM, or spin axis error exceeds 5°. For a plain ball the expected spin measurement is null. These thresholds are regression criteria for this simulator.

## Exercise the virtual rig

```sh
cargo run --release -- simulate captures/three --cameras 3 --degraded \
    --speed-mph 103 --azimuth-deg -7 --spin-rpm 4400 --tilt-deg -27
cargo run --release -- evaluate captures/three

cargo run --release -- simulate captures/late --cameras 4 --camera2-delay-us 80
cargo run --release -- analyze captures/late
```

The renderer intersects each pixel ray with a moving sphere, rotates an irregular dot pattern on its surface, and shades the visible hemisphere. The degraded case adds background noise, integrates three samples across a 40 µs exposure, and drops a view during flight. Change `--period-us` to vary the frame interval, or `--unmarked` to test unavailable spin. Run `simulate --help` for all options. The three- and four-camera rigs add views to the original pair.

The regression suite exercises the CLI on temporary image captures. It checks frozen footage, truth-free replay, changes in launch and spin direction, dropped frames with different camera counts, and out-of-sync cameras. A separate geometry test checks disparity and depth using hand-calculated image coordinates.

## Track a single-camera clip

From the repository root, run the 2D tracker on a short, fixed-camera shot with the ball visible at rest in the first frame and the tee clear in the last frame. This command requires FFmpeg on the executable path.

```sh
cargo run --release --locked -- track2d data/swing.mov > swing-track.json
cargo test --release --locked --test real_swing -- --ignored
```

The CLI decodes upright PNGs into a temporary directory and records frame indices, video presentation timestamps in microseconds, and ball observations in pixels. A missing observation is JSON `null`. A partial silhouette has `clipped: true` and uses the last complete silhouette size to estimate its center along the clipped axis. The local regression compares a few frames with approximate hand labels and checks the whole post-exit sequence. The original movie stays in the ignored data directory.

## How the measurements work

1. Each camera has its own ball tracker. It finds a compact bright region that disappeared between the first and last frame, then uses the cleared tee patch and the original background to isolate foreground motion. Ball size, appearance and predicted center help select a measured outline. Dark surface markings supply spin observations on complete silhouettes.
2. Each valid ball center defines a ray. The tracker fits the 3D point closest to the rays from all usable views. It rejects poor geometry, points behind cameras, and inconsistent projections.
3. Two successive intervals of motion above 3 m/s mark the start of the shot. A least-squares fit of the early flight points accounts for gravity. The reported launch time is the start of the first accepted moving interval.
4. Rays through the dot centers intersect the visible surface of the reconstructed sphere. Mutual nearest-neighbor matches between adjacent exposures supply pairs of surface normals. A rigid rotation fit rejects inconsistent pairs, and the tracker averages angular velocities across accepted intervals. It needs at least two usable spin intervals. Large rotations between frames can cause ambiguous dot matches.

## Replay a physical rig

Use a generated `capture.json` as the input example. Supply one short sequence covering a single launch. Each camera has an ID, image dimensions, focal lengths and principal point in pixels, a center in meters, and three orthonormal world-space axes pointing right, down, and forward. Supply undistorted PNGs and the intrinsics appropriate for those images. Set the measured ball radius in meters.

Each exposure group has a nominal `time_us`. Each view lists its camera ID, PNG path relative to the manifest, and actual exposure midpoint `captured_us` on the same clock. Omit missing views. The current timing tolerance is 10 µs from the group time, equivalent to 0.7 mm of travel at 70 m/s. Two accepted views suffice for reconstruction. A third or fourth uses the same input format and solver.

The tracker assumes a fixed camera, a ball brighter than its local background, and clearly resolved markings for spin. Global camera motion, a moving circular distractor at the tee, or an obstructed final tee patch can invalidate acquisition. Calibration acquisition, clock synchronization, lens correction and real-camera capture are hardware integration steps. The generated images use ideal camera calibration and simplified lighting. A first hardware validation would replay the original frames, compare the detected centers against manual labels, and compare launch and spin with independent measurements of the same shots.


## Planned club delivery measurements

Keep pre-impact images from every camera. A club tracker can extract identified clubface markers alongside the existing ball observations using the same camera calibration, exposure timestamps and pixel-ray triangulation. Give each club a measured marker layout and a defined face-center reference point. Fit the head pose at each well-observed exposure, then estimate face-center velocity over a short pre-impact window. Its magnitude gives club-head speed in mph, its horizontal direction gives club path, and its vertical angle gives attack angle.

Face angle and dynamic loft also need the face normal. Test those with a rigid multi-marker virtual head of known orientation, including marker occlusion and an unobservable pose. The first physical validation should compare marker tracks and delivery metrics with independent measurements from the same strikes. The current phone clip supports 2D ball tracking only. Foresight also distinguishes the data available with a single club marker and with a multi-marker face layout. [GCQuad user manual](https://support.foresightsports.com/sites/default/files/files/GCQuad_User_Manual.pdf)
