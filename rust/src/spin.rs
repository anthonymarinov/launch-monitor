use crate::capture::{Camera, Pixel, Vec3};
use nalgebra::{Matrix3, Rotation3, UnitQuaternion};
use std::collections::BTreeMap;

pub type Normals = BTreeMap<String, Vec<Vec3>>;

pub fn dot_normals(camera: &Camera, dots: &[Pixel], center: Vec3, radius: f64) -> Vec<Vec3> {
    let offset = center - camera.center_m;
    dots.iter()
        .filter_map(|&p| {
            let ray = camera.ray(p);
            let distance = ray.dot(&offset);
            let discriminant = radius * radius - (offset.norm_squared() - distance * distance);
            if discriminant <= 0. {
                return None;
            }
            let surface = ray * (distance - discriminant.sqrt()) - offset;
            Some(surface.normalize())
        })
        .collect()
}

fn closest(v: Vec3, choices: &[Vec3]) -> Option<usize> {
    choices
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| v.dot(a).total_cmp(&v.dot(b)))
        .map(|(i, _)| i)
}

// Orthogonal Procrustes fit on unit surface normals, constrained to a proper rotation.
fn rotation(pairs: &[(Vec3, Vec3)]) -> Option<UnitQuaternion<f64>> {
    if pairs.len() < 3 {
        return None;
    }
    let cov = pairs
        .iter()
        .fold(Matrix3::zeros(), |acc, (a, b)| acc + b * a.transpose());
    let svd = cov.svd(true, true);
    if svd.singular_values[1] < 0.05 {
        return None;
    }
    let (u, vt) = (svd.u?, svd.v_t?);
    let sign = (u * vt).determinant().signum();
    let proper = u * Matrix3::from_diagonal(&Vec3::new(1., 1., sign)) * vt;
    Some(UnitQuaternion::from_rotation_matrix(
        &Rotation3::from_matrix_unchecked(proper),
    ))
}

pub fn interval_spin(previous: &Normals, current: &Normals, seconds: f64) -> Option<Vec3> {
    let mut pairs = Vec::new();
    for (id, now) in current {
        let Some(before) = previous.get(id) else {
            continue;
        };
        for (i, &a) in before.iter().enumerate() {
            if let Some(j) = closest(a, now)
                && a.dot(&now[j]) > 0.48_f64.cos()
                && closest(now[j], before) == Some(i)
            {
                pairs.push((a, now[j]));
            }
        }
    }
    let initial = rotation(&pairs)?;
    let count = pairs.len();
    pairs.retain(|(a, b)| (initial * a - b).norm() < 0.09);
    if pairs.len() * 2 < count {
        return None;
    }
    Some(rotation(&pairs)?.scaled_axis() / seconds)
}
