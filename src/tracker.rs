//! One short, fixed-camera shot. The final frame supplies the clean tee patch
//! for offline replay. Everything outside that patch uses the pre-shot background.
use crate::capture::Pixel;
use crate::detect::{Blob, Detection, blobs, observation};
use image::GrayImage;

#[derive(Clone, Copy)]
struct Sample {
    center: Pixel,
    time: u64,
}

pub struct BallTracker {
    background: GrayImage,
    first: GrayImage,
    tee: Blob,
    core_luma: std::ops::RangeInclusive<u8>,
    last_full_size: (usize, usize),
    previous: Option<Sample>,
    velocity: Option<Pixel>,
    flight: bool,
    misses: u8,
}

const CONTRAST: u8 = 24;

impl BallTracker {
    pub fn new(first: GrayImage, last: &GrayImage) -> Option<Self> {
        if first.dimensions() != last.dimensions() {
            return None;
        }
        let changed = first
            .iter()
            .zip(last.iter())
            .map(|(&a, &b)| a.saturating_sub(b) > CONTRAST)
            .collect();
        let choose = |mask| {
            blobs(mask, first.width() as usize)
                .into_iter()
                .filter(|b| {
                    !b.clipped(&first) && b.aspect() >= 0.65 && b.fill() >= 0.4 && b.fill() < 0.94
                })
                .max_by(|a, b| a.tee_score().total_cmp(&b.tee_score()))
        };
        let departure = choose(changed);
        let clean_patch = departure.is_some();
        let tee = departure.or_else(|| choose(first.iter().map(|&p| p >= 155).collect()))?;
        let center = tee.center();
        let r = tee.radius();
        let mut background = first.clone();
        let mut core = vec![];
        for y in tee.top..=tee.bottom {
            for x in tee.left..=tee.right {
                if (Pixel::new(x as f64, y as f64) - center).norm() <= r * 0.65 {
                    core.push(first[(x as u32, y as u32)][0]);
                }
            }
        }
        core.sort_unstable();
        // A second mask isolates the brighter core when moving foreground objects touch.
        let core_luma =
            core[core.len() / 4]..=core[3 * core.len() / 4].saturating_add(CONTRAST / 2);
        if clean_patch {
            let pad = r.ceil() as usize;
            for y in
                tee.top.saturating_sub(pad)..=(tee.bottom + pad).min(first.height() as usize - 1)
            {
                for x in
                    tee.left.saturating_sub(pad)..=(tee.right + pad).min(first.width() as usize - 1)
                {
                    background[(x as u32, y as u32)] = last[(x as u32, y as u32)];
                }
            }
        } else {
            // A stationary shot can end with the ball still on the tee.
            for y in tee.top..=tee.bottom {
                for x in tee.left..=tee.right {
                    background[(x as u32, y as u32)][0] = 0;
                }
            }
        }
        Some(Self {
            background,
            first,
            last_full_size: tee.dimensions(),
            tee,
            core_luma,
            previous: None,
            velocity: None,
            flight: false,
            misses: 0,
        })
    }

    fn tee_unchanged(&self, frame: &GrayImage) -> bool {
        let center = self.tee.center();
        let radius = self.tee.radius() * 0.65;
        let mut same = 0;
        let mut total = 0;
        for y in (self.tee.top..=self.tee.bottom).step_by(2) {
            for x in (self.tee.left..=self.tee.right).step_by(2) {
                if (Pixel::new(x as f64, y as f64) - center).norm_squared() <= radius * radius {
                    let p = (x as u32, y as u32);
                    same += usize::from(frame[p][0].abs_diff(self.first[p][0]) < CONTRAST);
                    total += 1;
                }
            }
        }
        same * 4 >= total * 3
    }

    fn candidates(&self, frame: &GrayImage, resting: bool) -> Vec<Blob> {
        let radius = self.tee.radius();
        let baseline: Vec<bool> = frame
            .iter()
            .zip(self.background.iter())
            .map(|(&now, &background)| now.saturating_sub(background) > CONTRAST)
            .collect();
        let plausible = |b: &Blob| {
            (0.55..=1.8).contains(&(b.radius() / radius)) && b.fill() >= 0.35 && b.aspect() >= 0.45
        };
        let mut candidates = blobs(baseline.clone(), frame.width() as usize);
        candidates.retain(plausible);
        if !resting {
            let bright_core = baseline
                .into_iter()
                .zip(frame.iter())
                .map(|(on, &luma)| on && self.core_luma.contains(&luma))
                .collect();
            // A highlight is useful evidence on a merged silhouette. On an isolated
            // ball, use the full outline to avoid pulling the center toward the light.
            let mut cores = blobs(bright_core, frame.width() as usize);
            cores.retain(|core| {
                plausible(core)
                    && !candidates.iter().any(|body| {
                        body.left <= core.left
                            && body.right >= core.right
                            && body.top <= core.top
                            && body.bottom >= core.bottom
                    })
            });
            candidates.extend(cores);
        }
        candidates
    }

    pub fn observe(&mut self, frame: &GrayImage, time: u64) -> Option<Detection> {
        if self.misses >= 3 || frame.dimensions() != self.background.dimensions() {
            return None;
        }
        let tee = self.tee.center();
        let radius = self.tee.radius();
        let resting = !self.flight && self.tee_unchanged(frame);
        let elapsed = self
            .previous
            .map_or(0., |p| time.saturating_sub(p.time) as f64);
        let prediction = self.previous.map_or(tee, |p| {
            p.center + self.velocity.unwrap_or_default() * elapsed
        });
        let gate = if resting {
            0.6
        } else if self.velocity.is_some() {
            3.5
        } else {
            12.
        };
        let mut best = None;
        let mut best_cost = f64::INFINITY;
        for b in self.candidates(frame, resting) {
            let scale = b.radius() / radius;
            let offset = (b.center() - prediction).norm() / radius;
            if offset > gate || (b.clipped(frame) && !self.flight) {
                continue;
            }
            let cost = offset / gate
                + 1.4 * scale.ln().abs()
                + (0.75 - b.fill()).abs()
                + 0.5 * (1. - b.aspect());
            if cost < best_cost {
                best = Some(b);
                best_cost = cost;
            }
        }
        let Some(b) = best else {
            if self.flight {
                self.misses += 1;
            }
            return None;
        };
        // A changed tee patch with an object still inside the ball footprint
        // is ambiguous at contact. Wait for separation or the resting template.
        let distorted = b.aspect() < 0.8 * self.tee.aspect() || b.fill() < 0.8 * self.tee.fill();
        if !self.flight && !resting && distorted && (b.center() - tee).norm() < radius {
            return None;
        }
        let detection = observation(frame, &b, self.last_full_size);
        if !detection.clipped {
            self.last_full_size = b.dimensions();
        }
        let center = detection.center;
        if !resting && (center - tee).norm() > radius {
            if self.flight
                && let Some(previous) = self.previous
                && elapsed > 0.
            {
                self.velocity = Some((center - previous.center) / elapsed);
            }
            self.flight = true;
        }
        self.previous = Some(Sample { center, time });
        self.misses = 0;
        Some(detection)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    // Independent raster fixture: a static round distractor, a moving thin club,
    // and a ball whose contrast, radius and trajectory vary independently.
    fn scene(ball: Option<(i32, i32)>, radius: i32, light: u8, club_x: i32) -> GrayImage {
        GrayImage::from_fn(160, 120, |x, y| {
            let (x, y) = (x as i32, y as i32);
            let disk = |cx, cy, r| (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r;
            let value = if ball.is_some_and(|(cx, cy)| disk(cx, cy, radius)) {
                light
            } else if disk(78, 95, 16) {
                235
            } else if (x - club_x).abs() <= 2 && y < 53 {
                205
            } else {
                70 + (x % 8) as u8
            };
            Luma([value])
        })
    }

    #[test]
    fn tracks_different_launch_directions_sizes_and_light_levels() {
        for (start, step, radius, light) in [
            ((24, 25), (15, 6), 6, 130),
            ((132, 62), (-16, -4), 10, 225),
            ((42, 95), (3, -12), 8, 180),
        ] {
            let first = scene(Some(start), radius, light, 8);
            let mut tracker =
                BallTracker::new(first.clone(), &scene(None, radius, light, 140)).unwrap();
            for i in 0..7 {
                let center = (start.0 + i * step.0, start.1 + i * step.1);
                let frame = scene(Some(center), radius, light, 8 + i * 13);
                let hit = tracker.observe(&frame, i as u64 * 1000).unwrap_or_else(|| {
                    panic!("missing center {center:?} in scene {start:?}, frame {i}")
                });
                assert!((hit.center - Pixel::new(center.0 as f64, center.1 as f64)).norm() < 1.);
            }
            for i in 7..12 {
                assert!(
                    tracker
                        .observe(&scene(None, radius, light, 8 + i * 10), i as u64 * 1000)
                        .is_none()
                );
            }
        }
    }

    #[test]
    fn tolerates_a_missing_measurement_and_a_clipped_exit() {
        let first = scene(Some((36, 58)), 9, 215, 5);
        let empty = scene(None, 9, 215, 5);
        let mut tracker = BallTracker::new(first, &empty).unwrap();
        for (i, x) in [
            Some(36),
            Some(56),
            Some(76),
            None,
            Some(116),
            Some(136),
            Some(156),
            None,
        ]
        .into_iter()
        .enumerate()
        {
            let hit = tracker.observe(&scene(x.map(|x| (x, 58)), 9, 215, 5), i as u64 * 500);
            match x {
                Some(x) => {
                    let detection = hit.unwrap();
                    assert!((detection.center.x - x as f64).abs() < 1.);
                    assert_eq!(detection.clipped, x == 156);
                }
                None => assert!(hit.is_none()),
            }
        }
    }

    #[test]
    fn round_club_head_approaching_a_stationary_ball_does_not_trigger_flight() {
        let scene = |head_x: i32, ball_x: Option<i32>| {
            GrayImage::from_fn(180, 100, |x, y| {
                let (x, y) = (x as i32, y as i32);
                let on_ball = ball_x.is_some_and(|cx| (x - cx).pow(2) + (y - 57).pow(2) <= 64);
                let on_head = (x - head_x).pow(2) + 2 * (y - 76).pow(2) < 160;
                Luma([if on_ball {
                    228
                } else if on_head {
                    190
                } else {
                    60
                }])
            })
        };
        let mut tracker = BallTracker::new(scene(-20, Some(50)), &scene(120, None)).unwrap();
        for (i, (head, ball)) in [(10, 50), (28, 50), (44, 50), (55, 70), (65, 90), (75, 110)]
            .into_iter()
            .enumerate()
        {
            let hit = tracker
                .observe(&scene(head, Some(ball)), i as u64 * 1000)
                .unwrap();
            assert!((hit.center - Pixel::new(ball as f64, 57.)).norm() < 1.);
        }
    }

    #[test]
    fn thin_club_motion_without_a_ball_does_not_acquire_a_tee() {
        let strip = |cx: i32| {
            GrayImage::from_fn(90, 90, |x, y| {
                Luma([if (x as i32 - cx).abs() < 3 && y < 74 {
                    240
                } else {
                    80
                }])
            })
        };
        assert!(BallTracker::new(strip(10), &strip(80)).is_none());
    }
}
