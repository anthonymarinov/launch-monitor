use crate::{
    capture::{Camera, Vec3},
    detect::Detection,
};
use nalgebra::Matrix3;

// Minimize the sum of squared perpendicular distances to the calibrated viewing rays.
pub fn triangulate(views: &[(&Camera, Detection)]) -> Option<(Vec3, f64)> {
    if views.len() < 2 {
        return None;
    }
    let mut lhs = Matrix3::zeros();
    let mut rhs = Vec3::zeros();
    for (cam, observation) in views {
        let dir = cam.ray(observation.center);
        let perpendicular = Matrix3::identity() - dir * dir.transpose();
        lhs += perpendicular;
        rhs += perpendicular * cam.center_m;
    }
    if lhs.symmetric_eigen().eigenvalues.min() < 1e-4 {
        return None;
    }
    let center = lhs.lu().solve(&rhs)?;
    let mut residual = 0.;
    for (cam, observation) in views {
        let error = (cam.project(center)? - observation.center).norm();
        if error > 3. {
            return None;
        }
        residual += error * error;
    }
    Some((center, (residual / views.len() as f64).sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::Pixel;

    #[test]
    fn reconstructs_hand_calculated_parallel_camera_pair() {
        let left = Camera {
            id: "left".into(),
            center_m: Vec3::new(-0.2, 0., 0.),
            right: Vec3::x(),
            down: Vec3::y(),
            forward: Vec3::z(),
            width: 640,
            height: 480,
            fx: 1000.,
            fy: 1000.,
            cx: 320.,
            cy: 240.,
        };
        let right = Camera {
            id: "right".into(),
            center_m: Vec3::new(0.2, 0., 0.),
            ..left.clone()
        };
        let hit = |x| Detection {
            center: Pixel::new(x, 215.),
            dots: vec![],
        };
        // 200 pixels of disparity with a 0.4 m baseline gives 2 m of depth.
        let (center, rms) = triangulate(&[(&left, hit(445.)), (&right, hit(245.))]).unwrap();
        assert!((center - Vec3::new(0.05, -0.05, 2.)).norm() < 1e-10);
        assert!(rms < 1e-8);
        assert!(triangulate(&[(&left, hit(445.)), (&right, hit(445.))]).is_none());
    }
}
