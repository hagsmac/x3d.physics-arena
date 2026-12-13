//! Native Rapier for the arena: the same contract as js/arena.mjs, compiled Rust instead of WebAssembly.
//!
//!   rapier-native <scene.ir.json> [--substeps n] [--out runs]
//!
//! Reads the engine-neutral scene the X3D parser wrote, steps it at the scene's authored step (split into n
//! substeps), and writes runs/rapier-native/<scene>__s<n>.json in the arena's run format. Same settings as the
//! WASM adapter: average combine rules, per-body CCD, sleeping off.
use rapier3d::math::{Pose, Rotation, Vector};
use rapier3d::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Instant;

#[derive(Deserialize)]
struct Shape {
    kind: String,
    size: Vec<f32>,
}
#[derive(Deserialize)]
struct Body {
    name: String,
    shape: Shape,
    mass: f32,
    fixed: bool,
    position: [f32; 3],
    orientation: [f32; 4],
    linear_velocity: [f32; 3],
    angular_velocity: [f32; 3],
    friction: f32,
    restitution: f32,
    ccd: bool,
}
#[derive(Deserialize)]
struct Joint {
    kind: String,
    body1: String,
    body2: String,
    anchor: [f32; 3],
    axis: [f32; 3],
}
#[derive(Deserialize)]
struct Scene {
    name: String,
    gravity: [f32; 3],
    duration: f64,
    authored_dt: f64,
    iterations: usize,
    bodies: Vec<Body>,
    joints: Vec<Joint>,
}

fn v3(a: [f32; 3]) -> Vector {
    Vector::new(a[0], a[1], a[2])
}
fn quat(q: [f32; 4]) -> Rotation {
    Rotation::from_xyzw(q[0], q[1], q[2], q[3]).normalize()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ir = &args[1];
    let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let substeps: usize = flag("--substeps").and_then(|s| s.parse().ok()).unwrap_or(1);
    let out = flag("--out").unwrap_or_else(|| "runs".into());
    let sc: Scene = serde_json::from_str(&std::fs::read_to_string(ir).expect("read ir")).expect("parse ir");

    let t_build = Instant::now();
    let mut world = PhysicsWorld::default();
    world.gravity = v3(sc.gravity);
    world.integration_parameters.dt = (sc.authored_dt / substeps as f64) as f32;
    world.integration_parameters.num_solver_iterations = sc.iterations;
    let mut handles: HashMap<String, RigidBodyHandle> = HashMap::new();
    let mut poses: HashMap<String, Pose> = HashMap::new();
    for b in &sc.bodies {
        let pose = Pose::from_parts(v3(b.position), quat(b.orientation));
        let rb = if b.fixed { RigidBodyBuilder::fixed() } else { RigidBodyBuilder::dynamic() }
            .pose(pose)
            .linvel(v3(b.linear_velocity))
            .angvel(v3(b.angular_velocity))
            .ccd_enabled(b.ccd)
            .can_sleep(false)
            .build();
        let h = world.bodies.insert(rb);
        let s = &b.shape;
        let mut cb = match s.kind.as_str() {
            "box" => ColliderBuilder::cuboid(s.size[0] / 2.0, s.size[1] / 2.0, s.size[2] / 2.0),
            "sphere" => ColliderBuilder::ball(s.size[0]),
            _ => ColliderBuilder::capsule_y(s.size[1], s.size[0]),
        }
        .friction(b.friction)
        .restitution(b.restitution)
        .friction_combine_rule(CoefficientCombineRule::Average)
        .restitution_combine_rule(CoefficientCombineRule::Average);
        if !b.fixed {
            cb = cb.mass(b.mass);
        }
        world.colliders.insert_with_parent(cb.build(), h, &mut world.bodies);
        handles.insert(b.name.clone(), h);
        poses.insert(b.name.clone(), pose);
    }
    for j in &sc.joints {
        let (p1, p2) = (poses[&j.body1], poses[&j.body2]);
        let a = v3(j.anchor);
        let (a1, a2) = (p1.inverse_transform_point(a), p2.inverse_transform_point(a));
        let ax1 = p1.rotation.inverse() * v3(j.axis).normalize();
        let joint: GenericJoint = if j.kind == "hinge" {
            RevoluteJointBuilder::new(ax1).local_anchor1(a1).local_anchor2(a2).into()
        } else {
            SphericalJointBuilder::new().local_anchor1(a1).local_anchor2(a2).into()
        };
        world.impulse_joints.insert(handles[&j.body1], handles[&j.body2], joint, true);
    }
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

    let dynamic: Vec<&Body> = sc.bodies.iter().filter(|b| !b.fixed).collect();
    let snap = |world: &PhysicsWorld, t: f64| -> Value {
        let mut s = serde_json::Map::new();
        for b in &dynamic {
            let rb = &world.bodies[handles[&b.name]];
            let (p, q, v, w) = (rb.translation(), rb.rotation(), rb.linvel(), rb.angvel());
            s.insert(b.name.clone(), json!({"p": [p.x, p.y, p.z], "q": [q.x, q.y, q.z, q.w], "v": [v.x, v.y, v.z], "w": [w.x, w.y, w.z]}));
        }
        json!({"t": t, "s": s})
    };
    let n = (sc.duration / sc.authored_dt).round() as usize;
    let mut frames = vec![snap(&world, 0.0)];
    let mut step_ms = Vec::with_capacity(n);
    for i in 1..=n {
        let t0 = Instant::now();
        for _ in 0..substeps {
            world.step();
        }
        step_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        frames.push(snap(&world, i as f64 * sc.authored_dt));
    }
    let finite = frames.iter().all(|f| {
        f["s"].as_object().unwrap().values().all(|st| {
            st["p"].as_array().unwrap().iter().chain(st["q"].as_array().unwrap()).all(|x| x.as_f64().map_or(false, f64::is_finite))
        })
    });
    let run = json!({
        "engine": "rapier-native", "version": "rapier3d 0.36.1 (native Rust, f32, release)", "scene": sc.name,
        "h": sc.authored_dt, "substeps": substeps,
        "settings": {"solver": "TGS-soft", "iterations": sc.iterations, "combine": "average", "ccd": "per-body swept", "sleeping": "off", "build": "cargo --release"},
        "buildMs": build_ms, "stepMs": step_ms, "finite": finite, "frames": frames
    });
    let dir = format!("{}/rapier-native", out);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(format!("{}/{}__s{}.json", dir, sc.name, substeps), run.to_string()).unwrap();
    let mut sorted = step_ms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("rapier-native {:14} s{} ok finite={} median={:.4}ms", sc.name, substeps, finite, sorted[sorted.len() / 2]);
}
