use crate::capture::Pixel;
use image::GrayImage;

#[derive(serde::Serialize)]
pub struct Detection {
    pub center: Pixel,
    pub dots: Vec<Pixel>,
    pub clipped: bool,
}

pub(super) struct Blob {
    area: usize,
    sum: Pixel,
    pub(super) left: usize,
    pub(super) right: usize,
    pub(super) top: usize,
    pub(super) bottom: usize,
}

// Consume one four-connected component in a binary mask.
fn component(mask: &mut [bool], width: usize, start: usize) -> Blob {
    let mut blob = Blob {
        area: 0,
        sum: Pixel::zeros(),
        left: width,
        right: 0,
        top: mask.len() / width,
        bottom: 0,
    };
    let mut stack = vec![start];
    let len = mask.len();
    mask[start] = false;
    while let Some(i) = stack.pop() {
        let (x, y) = (i % width, i / width);
        blob.area += 1;
        blob.sum += Pixel::new(x as f64, y as f64);
        blob.left = blob.left.min(x);
        blob.right = blob.right.max(x);
        blob.top = blob.top.min(y);
        blob.bottom = blob.bottom.max(y);
        let mut visit = |j| {
            if mask[j] {
                mask[j] = false;
                stack.push(j);
            }
        };
        if x > 0 {
            visit(i - 1);
        }
        if x + 1 < width {
            visit(i + 1);
        }
        if y > 0 {
            visit(i - width);
        }
        if i + width < len {
            visit(i + width);
        }
    }
    blob
}

impl Blob {
    pub fn center(&self) -> Pixel {
        Pixel::new(
            (self.left + self.right) as f64 * 0.5,
            (self.top + self.bottom) as f64 * 0.5,
        )
    }
    pub fn dimensions(&self) -> (usize, usize) {
        (self.right - self.left + 1, self.bottom - self.top + 1)
    }
    pub fn radius(&self) -> f64 {
        let (w, h) = self.dimensions();
        (w + h) as f64 * 0.25
    }
    pub fn aspect(&self) -> f64 {
        let (w, h) = self.dimensions();
        w.min(h) as f64 / w.max(h) as f64
    }
    pub fn fill(&self) -> f64 {
        let (w, h) = self.dimensions();
        self.area as f64 / (w * h) as f64
    }
    pub fn clipped(&self, image: &GrayImage) -> bool {
        self.left == 0
            || self.top == 0
            || self.right + 1 == image.width() as usize
            || self.bottom + 1 == image.height() as usize
    }
    pub fn tee_score(&self) -> f64 {
        let roundness = self.aspect() * (self.fill() / 0.75).min(1.) * (0.80 / self.fill()).min(1.);
        self.area as f64 * roundness.powi(4)
    }
}

pub fn blobs(mut mask: Vec<bool>, width: usize) -> Vec<Blob> {
    let mut found = Vec::new();
    for i in 0..mask.len() {
        if mask[i] {
            let b = component(&mut mask, width, i);
            let (w, h) = b.dimensions();
            if w.min(h) >= 8 {
                found.push(b);
            }
        }
    }
    found
}

// Estimate the hidden half only when one silhouette edge was cut by the frame.
fn clipped_axis(low: usize, high: usize, limit: u32, expected: usize) -> f64 {
    let middle = (low + high) as f64 * 0.5;
    let half = (expected - 1) as f64 * 0.5;
    if high - low + 1 >= expected {
        middle
    } else if low == 0 {
        high as f64 - half
    } else if high + 1 == limit as usize {
        low as f64 + half
    } else {
        middle
    }
}

pub fn observation(image: &GrayImage, b: &Blob, last_full_size: (usize, usize)) -> Detection {
    let w = image.width() as usize;
    let (bw, bh) = b.dimensions();
    let center = b.center();
    if b.clipped(image) {
        return Detection {
            center: Pixel::new(
                clipped_axis(b.left, b.right, image.width(), last_full_size.0),
                clipped_axis(b.top, b.bottom, image.height(), last_full_size.1),
            ),
            dots: Vec::new(),
            clipped: true,
        };
    }
    let radius = b.radius();
    let mut dark = vec![false; bw * bh];
    for y in 0..bh {
        for x in 0..bw {
            let p = Pixel::new((b.left + x) as f64, (b.top + y) as f64);
            dark[y * bw + x] = (p - center).norm_squared() < (radius * 0.93).powi(2)
                && image.as_raw()[(b.top + y) * w + b.left + x] < 100;
        }
    }
    let mut dots = Vec::new();
    for i in 0..dark.len() {
        if !dark[i] {
            continue;
        }
        let mark = component(&mut dark, bw, i);
        let centroid = mark.sum / mark.area as f64 + Pixel::new(b.left as f64, b.top as f64);
        if mark.area >= 3
            && mark.area as f64 <= 0.14 * radius * radius
            && (centroid - center).norm() < radius * 0.82
        {
            dots.push(centroid);
        }
    }
    Detection {
        center,
        dots,
        clipped: false,
    }
}
