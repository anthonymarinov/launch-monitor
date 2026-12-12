use crate::capture::Pixel;
use image::GrayImage;

#[derive(serde::Serialize)]
pub struct Detection {
    pub center: Pixel,
    pub dots: Vec<Pixel>,
}

struct Blob {
    area: usize,
    sum: Pixel,
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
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

pub fn detect(image: &GrayImage) -> Option<Detection> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let mut bright: Vec<_> = image.as_raw().iter().map(|&v| v >= 155).collect();
    let mut best = None;
    for i in 0..bright.len() {
        if !bright[i] {
            continue;
        }
        let b = component(&mut bright, w, i);
        let (dx, dy) = (b.right - b.left + 1, b.bottom - b.top + 1);
        let fill = b.area as f64 / (dx * dy) as f64;
        if dx.min(dy) < 8
            || dx.min(dy) as f64 / (dx.max(dy) as f64) < 0.75
            || !(0.48..=0.90).contains(&fill)
            || b.left == 0
            || b.top == 0
            || b.right + 1 == w
            || b.bottom + 1 == h
        {
            continue;
        }
        if best.as_ref().is_none_or(|prev: &Blob| prev.area < b.area) {
            best = Some(b);
        }
    }
    let b = best?;
    let (bw, bh) = (b.right - b.left + 1, b.bottom - b.top + 1);
    let center = Pixel::new(
        (b.left + b.right) as f64 * 0.5,
        (b.top + b.bottom) as f64 * 0.5,
    );
    let radius = (bw + bh) as f64 * 0.25;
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
    Some(Detection { center, dots })
}
