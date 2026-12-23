"""Vid2Sim inference with a predicted skinning projection and elastic properties."""

import json
import math
from pathlib import Path

import numpy as np

SUBSTEPS = 16


def material_queries(mask):
    """Use the first 512 queries from the model's fixed 4096-point geometry sample."""
    if mask.shape != (64, 64, 64) or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Expected a nonempty boolean occupancy grid of shape (64, 64, 64)")
    occupied = np.flatnonzero(mask)
    order = np.random.default_rng(735).choice(len(occupied), 4096, replace=len(occupied) < 4096)
    return occupied[order[:512]]


def material_values(prediction, indices):
    """Match the lower median of each physical field on the same occupied voxels."""
    def median(name):
        grid = prediction[name]
        if grid.shape != (64, 64, 64):
            raise ValueError(f"Expected {name} to be a 64-cubed grid")
        values = grid.reshape(-1)[indices]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite samples in {name}")
        index = (len(values) - 1) // 2
        return float(np.partition(values, index)[index])

    density = median("mpm_density")
    modulus = median("lbs_youngs_modulus")
    poisson = median("lbs_poisson_ratio")
    if not (0 < density < math.inf and 0 < modulus < math.inf and 0 < poisson < 0.5):
        raise ValueError("Invalid predicted LBS density, Young's modulus or Poisson ratio")
    return density, modulus, poisson


def _unique_cubature(samples, indices):
    """Keep each integration location once, in farthest-point sampling order."""
    # At mesh seams, distinct locations can run out before sampling stops.
    # Repeated samples concentrate mass and contact forces at one vertex.
    _, first = np.unique(samples.cpu().numpy(), axis=0, return_index=True)
    keep = np.sort(first)
    return samples[keep], indices[keep]


def _prepare(scene, object_dir):
    from PIL import Image
    from simulators.sim_utils.loading import load_cubature_points, load_points_from_mesh

    camera = scene.camera
    data = Path("dataset/object/data")
    data.mkdir(parents=True)
    # Vid2Sim opens a fixed 24-frame image sequence even when fitting is disabled.
    blank = Image.new("RGB", (camera.width, camera.height))
    for i in range(24):
        blank.save(data / f"m_0_{i}.png")
    blank.save(data / "r_0_-1.png")
    transforms = {
        "camera_angle_x": 2 * math.atan(camera.width / (2 * camera.fx)),
        "camera_angle_y": 2 * math.atan(camera.height / (2 * camera.fy)),
        "frames": [{"file_path": "data/m_0_0", "transform_matrix": camera.blender_c2w().tolist()}],
    }
    (data.parent / "transforms_simulation.json").write_text(json.dumps(transforms))
    cloud = Path("outputs/object/gs_models/point_cloud/iteration_30000/point_cloud.ply")
    scene.write_gaussians(cloud)

    # Skinned assets can have a bind pose different from the rendered pose.
    for name in ("asset/mesh.glb", "observations/blender/normalized_scene.glb"):
        points, _ = load_points_from_mesh(str(object_dir / name))
        bounds = np.stack([points.min(0).values.cpu().numpy(), points.max(0).values.cpu().numpy()])
        if np.allclose(bounds, scene.mesh_bounds, atol=1e-4):
            return _unique_cubature(*load_cubature_points(points, min(len(points), 500)))
    raise ValueError("Mesh normalization disagrees with the solver frame")


def _implicit_euler(sim):
    """Solve the incremental potential with regularized Newton steps and Armijo backtracking."""
    import torch

    dt2 = sim.delta_t ** 2
    z_prev, z_dot = sim.z.clone(), sim.z_dot.clone()
    y = z_prev + sim.delta_t * z_dot
    z = y.clone()
    eye = torch.eye(z.shape[0], device=z.device)

    def state(z):
        return torch.matmul(sim.dFdz, z) + sim.bigI, (sim.B @ z + sim.x0_flat).reshape(-1, 3)

    def elastic_and_floor(z):  # Subtract the constant energy at rest.
        deformation, points = state(z)
        return float(sim.partial_material_e(deformation) + sim.partial_floor_e(points))

    first = None
    for _ in range(sim.simulation_newton_iters):
        deformation, points = state(z)
        gravity = sim.partial_grav_g(points)  # constant: gravity is linear in the positions
        gradient = sim.BMB @ (z - y) + dt2 * (
            sim.partial_material_g(deformation) + gravity + sim.partial_floor_g(points))
        hessian = sim.partial_newton_H(z, z_prev=z_prev, z_dot=z_dot)
        for power in range(0, 9, 2):  # raise the regularisation if H is not positive definite
            p = -torch.linalg.solve(hessian + 1e-4 * 10 ** power * eye, gradient)
            slope = float(gradient.T @ p)
            if slope < 0:
                break
        if not slope < 0:
            break
        first = -slope if first is None else first
        if -slope <= 1e-4 * first and first != -slope:
            break
        inertia_linear = float(p.T @ (sim.BMB @ (z - y)))
        inertia_quadratic = float(p.T @ (sim.BMB @ p))
        gravity_linear = float(gravity.T @ p)
        base = elastic_and_floor(z)
        alpha = 1.0
        for _ in range(20):
            change = (alpha * inertia_linear + 0.5 * alpha ** 2 * inertia_quadratic
                      + dt2 * (alpha * gravity_linear + elastic_and_floor(z + alpha * p) - base))
            if math.isfinite(change) and change <= 1e-4 * alpha * slope:
                break
            alpha *= 0.5
        else:
            break  # no decrease along p within float32 resolution: converged
        z = z + alpha * p
    sim.z_prev, sim.z_dot_prev = z_prev, z_dot
    sim.z = z
    sim.z_dot = (z - z_prev) / sim.delta_t


def _rollout(scene, config, cubature, weights, endpoint, values):
    import torch
    from simulators.lbs_simulator import LBSSimulator

    density, modulus, poisson = values
    config.update({
        "tag": endpoint, "yms": modulus, "prs": poisson, "rho": float(density / scene.mpm_unit**2),
        "model_type": "gs", "view_samples": 1, "penalty_weight": 1e5, "floor_level": scene.floor,
        "delta_t": scene.frame_dt / SUBSTEPS, "num_cubature_points": len(cubature[0]),
    })
    sim = LBSSimulator(config, "dataset", "outputs", "object", optimization=False, produce_data=True)
    sim.gs_context["gs_background"] = torch.zeros(3, device="cuda")
    sim.cubature_points, sim.cubature_points_idx = cubature
    sim.set_material()
    # Vid2Sim uses a gravitational potential, whose gradient points upward.
    sim.grav = -torch.tensor(scene.gravity, dtype=torch.float32, device="cuda")
    sim.lbs_model.load_state_dict(weights)
    sim.lbs_model.requires_grad_(False)
    sim.use_neural_jacobian = False
    sim.set_lbs()
    sim.initialize_simulator()
    images = []
    with torch.no_grad():
        for frame in range(scene.frames):
            if frame:
                for _ in range(SUBSTEPS):
                    _implicit_euler(sim)
                    sim.z_dot *= math.exp(-scene.drag * sim.delta_t)
            sim.render_frame(frame, [sim.gs_context["gs_views"][0]])
            images.append(sim.save_list.pop()[0].clamp(0, 1))
            sim.save_list_bg.clear()
    images = torch.stack(images)
    if not torch.isfinite(images).all():
        raise RuntimeError(f"Non-finite images during {endpoint} LBS simulation")
    return (images.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)


def render_pair(scene, object_dir, root, template, predictions, settings):
    import torch
    from omegaconf import OmegaConf

    torch.manual_seed(1214)
    np.random.seed(1214)
    config = OmegaConf.load(root / "config/objaverse.yaml")
    cubature = _prepare(scene, object_dir)
    indices = material_queries(np.load(object_dir / "features/mask.npy"))
    weights = torch.load(template, map_location="cpu", weights_only=True)
    for endpoint, alpha in settings:
        with np.load(predictions / f"{endpoint}.npz") as fields:
            weights["net.18.weight"] = torch.from_numpy(fields["lbs_weight"])
            weights["net.18.bias"] = torch.from_numpy(fields["lbs_bias"])
            values = material_values(fields, indices)
        yield endpoint, _rollout(scene, config.copy(), cubature, weights, endpoint, values)
