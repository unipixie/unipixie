"""Spring-Gaus anchor dynamics and Gaussian rendering for balls and toys."""

import math
from pathlib import Path
import random

import numpy as np

ANCHORS = 2048
SEED = 12131


def sample_anchors(xyz):
    """Sample occupied cell centers in the same order for both endpoints."""
    xyz = np.asarray(xyz, dtype=np.float32)
    for size in (0.01, 0.001):
        cells = np.unique(np.floor(xyz / size).astype(np.int32), axis=0)
        if len(cells) >= ANCHORS:
            indices = random.Random(SEED).sample(range(len(cells)), ANCHORS)
            return (cells[indices].astype(np.float32) + 0.5) * size
    raise ValueError(f"Spring-Gaus needs at least {ANCHORS} occupied cells")


def _braced_graph(neighbors, count):
    """Replace the last fixed-rank springs with links across the body."""
    if count == 0:
        return neighbors
    rng = np.random.default_rng(SEED) if count == 8 else np.random.RandomState(SEED)
    graph = neighbors.copy()
    for i, row in enumerate(neighbors):
        allowed = np.ones(len(graph), dtype=bool)
        allowed[i] = False
        allowed[row] = False
        graph[i, 16 - count:16] = rng.choice(np.flatnonzero(allowed), count, replace=False)
    return graph


def _simulator(scene, root, anchors):
    import lib.models  # Register Spring_Mass with the upstream builder.
    from lib.utils.builder import build_simulator
    from yacs.config import CfgNode

    cfg = CfgNode(new_allowed=True)
    cfg.merge_from_file(str(root / "config/mpm_synthetic/default.yaml"))
    cfg.DYNAMIC.FITTING = False
    cfg.DYNAMIC.G = scene.gravity.tolist()
    cfg.DYNAMIC.RECIPROCAL_SPRINGS = True
    data = CfgNode(dict(
        DT=scene.frame_dt, DRAG=scene.drag, BC=[[[0., scene.floor, 0.], [0., 1., 0.]]],
        GLOBAL_K=1000., GLOBAL_M=2., GLOBAL_DAMP=0.3,
    ))
    sim = build_simulator(cfg.DYNAMIC, xyz=anchors, data=data, init_velocity=[0., 0., 0.]).cuda().eval()
    if not getattr(sim, "reciprocal_springs", False):
        raise RuntimeError("Install the patched Spring-Gaus checkout with tools/setup_solvers.py spring")
    return sim


def _substeps(sim, log_k, softness):
    """Keep the time step below one eighth of the linearized stability limit."""
    import torch

    weights = torch.ones(sim.k_neighbors, device=sim.origin_len.device)
    count = sim.k_neighbors - sim.n_fix_spring
    base = torch.exp(torch.nn.functional.softplus(torch.tensor(softness)))
    weights[sim.n_fix_spring:] = (2 - base ** (torch.arange(count) / count)).clamp(0, 1)
    stiffness = (10.0 ** log_k / (sim.origin_len + sim.eps) * weights).sum(dim=1).max()
    mass = float((10.0 ** sim.global_m).min())
    dt_max = 0.125 * float(torch.sqrt(2 * mass / stiffness))
    return max(sim.n_step, math.ceil(sim.dt / dt_max / 50) * 50)


def _ball_motion(sim, positions, speed, log_k, softness, frames):
    """Capture ten reciprocal-force steps with floor contact and rolling resistance."""
    import torch

    fixed = sim.n_fix_spring
    ranks = torch.arange(sim.k_neighbors - fixed, device="cuda") / (sim.k_neighbors - fixed)
    taper = torch.cat([torch.ones(fixed, device="cuda"),
                       (2 - (1 + math.exp(softness)) ** ranks).clamp(0, 1)])
    taper[8:16] *= (2 / softness) ** 1.7
    active = int((taper > 0).sum())
    links = sim.knn_index[:, :active].contiguous()
    rest = sim.origin_len[:, :active].contiguous()
    stiffness = (10.0 ** log_k / rest) * taper[:active]
    damping = (0.3 / rest) * taper[:active].sqrt()
    mass = (10 ** sim.global_m).reshape(-1, 1)
    gravity = sim.g.cuda()
    dt = sim.dt / sim.n_step

    def step():
        delta = positions[links] - positions[:, None]
        length = delta.norm(dim=2)
        direction = delta / (length[:, :, None] + sim.eps)
        extension = length - rest
        extension = torch.where(extension.abs() < sim.edge, 0., extension)
        radial = ((speed[links] - speed[:, None]) * direction).sum(2)
        elastic = extension * stiffness * (1 + (length / rest - 1).abs()).sqrt()
        forces = (elastic + damping * radial)[:, :, None] * direction
        outgoing = forces.sum(1)
        incoming = torch.zeros_like(outgoing)
        incoming.index_add_(0, links.reshape(-1), forces.reshape(-1, 3))
        velocity = (speed + dt * (0.5 * (outgoing - incoming) / mass + gravity)) * math.exp(-1.10 * dt)
        trial = positions + dt * velocity

        # Project only inward velocities. Friction cannot reverse tangential motion.
        vx, vy, vz = velocity.unbind(dim=1)
        impulse = torch.where(trial[:, 1] < sim.ground, (-vy).clamp_min(0) * 1.10, 0.)
        tangent = (vx.square() + vz.square() + 1e-15).sqrt()
        loss = (1 - 0.004 * impulse / tangent).clamp_min(0.)
        speed.copy_(torch.stack([vx * loss, vy + impulse, vz * loss], dim=1))
        positions.copy_(trial)
        positions[:, 1].clamp_min_(sim.ground)

        # A couple opposes spin while preserving the center velocity.
        arm = positions - positions.mean(0)
        radius2 = arm.square().sum(1).mean()
        moment = torch.linalg.cross(arm, speed).mean(0)
        strength = (0.10 * radius2.sqrt() / (moment.norm() + 1e-10)).clamp_max(3.)
        rotation = (strength * impulse.mean()).clamp_max(1.) * moment / radius2
        speed.sub_(torch.linalg.cross(rotation[None], arm))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(10):
            step()
    positions.copy_(sim.init_xyz)
    speed.copy_(sim.init_v)
    for _ in range(1, frames):
        for _ in range(sim.n_step // 10):
            graph.replay()
        yield positions, speed


def _toy_motion(sim, positions, speed, frames):
    for i in range(1, frames):
        _, positions, speed, _ = sim(None, positions, speed, i)
        yield positions, speed


def _trajectory(sim, neighbors, frames, alpha, is_ball, log_k, softness):
    import torch

    count = 8 if is_ball else round(4 * (1 - alpha))
    links = _braced_graph(neighbors, count)
    sim.knn_index = torch.from_numpy(links).cuda()
    sim.origin_len = (sim.init_xyz[sim.knn_index] - sim.init_xyz[:, None]).norm(dim=2)
    sim.global_k.fill_(log_k)
    sim.soft_vector.fill_(softness)
    sim.fric_k.fill_(-1.)
    sim.n_step = _substeps(sim, max(4., log_k) if is_ball else log_k, softness)
    x, v = sim.init_xyz.clone(), sim.init_v.clone()
    if is_ball:
        motion = _ball_motion(sim, x, v, log_k, softness, frames)
    else:
        sim.damp.fill_(np.log10(0.43 * (1 - alpha) + 0.30 * alpha))
        motion = _toy_motion(sim, x, v, frames)

    trajectory = [x.cpu().numpy()]
    for positions, speed in motion:
        trajectory.append(positions.cpu().numpy())
        if not np.isfinite(trajectory[-1]).all() or not float(speed.norm(dim=1).max()) < 50.0:
            raise RuntimeError(f"Unstable Spring-Gaus simulation at alpha={alpha} frame {len(trajectory) - 1}")
    return np.stack(trajectory)


def _rotations(trajectory):
    """Best-fit rotations of the rest pose for the splats' unbound offsets."""
    points = trajectory.astype(float)
    points -= points.mean(1, keepdims=True)
    u, _, vh = np.linalg.svd(points[0].T @ points)
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vh))[:, None]
    return u @ vh


def _renderer(scene, anchors):
    import torch
    from lib.models.gaus import GaussianModel, render
    from lib.models.gaus.utils.camera_utils import Camera
    from pytorch3d.ops import knn_points
    from pytorch3d.transforms import matrix_to_quaternion, quaternion_multiply

    view = scene.camera
    inverse = np.linalg.inv(view.c2w)
    camera = Camera(
        colmap_id=0, uid=0, R=inverse[:3, :3].T, T=inverse[:3, 3],
        FoVx=2 * math.atan(view.width / (2 * view.fx)), FoVy=2 * math.atan(view.height / (2 * view.fy)),
        image=torch.zeros(3, view.height, view.width), gt_alpha_mask=None, image_name="view",
    )
    cloud = Path("static.ply")
    scene.write_gaussians(cloud)
    gaussians = GaussianModel(sh_degree=3)
    gaussians.load_ply(str(cloud))
    rest_rotation = gaussians.get_rotation.detach()
    xyz = gaussians.get_xyz.detach()
    distance, indices, _ = knn_points(xyz[None], anchors[None], K=16)
    indices = indices[0]
    weights = 1 / (distance[0].sqrt().sqrt() + 1e-14)
    weights = (weights / weights.sum(1, keepdim=True)).unsqueeze(-1)
    offset = xyz - (anchors[indices] * weights).sum(1)
    background = torch.zeros(3, device="cuda")

    def render_motion(trajectory):
        positions = torch.from_numpy(trajectory).cuda()
        rotations = torch.tensor(_rotations(trajectory), device="cuda", dtype=torch.float32)
        # Offsets use row vectors; quaternion rotations act on columns.
        turns = matrix_to_quaternion(rotations.transpose(1, 2))
        images = []
        for index, points in enumerate(positions):
            gaussians._xyz = xyz if index == 0 else (points[indices] * weights).sum(1) + offset @ rotations[index]
            gaussians._rotation = quaternion_multiply(turns[index], rest_rotation) if index else rest_rotation
            image = render(camera, gaussians, background)["render"]
            if not torch.isfinite(image).all():
                raise RuntimeError(f"Non-finite Spring-Gaus image at frame {index}")
            images.append((image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        return np.stack(images)

    return render_motion


def render_pair(scene, obj_class, root, predictions, settings):
    import torch

    with torch.no_grad():
        anchors = torch.from_numpy(sample_anchors(scene.xyz)).cuda()
        sim = _simulator(scene, root, anchors)
        neighbors = sim.knn_index.cpu().numpy()
        base_steps = sim.n_step
        render = _renderer(scene, anchors)
        for endpoint, alpha in settings:
            with np.load(predictions / f"{endpoint}.npz") as fields:
                log_stiffness = fields["spring_log10_stiffness"]
                softness = fields["spring_softness"].item()
            if (log_stiffness.shape != (ANCHORS,) or not np.isfinite(log_stiffness).all()
                    or not math.isfinite(softness)):
                raise ValueError("Expected finite log stiffness at 2048 anchors and one finite softness")
            log_k = torch.from_numpy(log_stiffness).cuda().mean().item()
            sim.n_step = base_steps
            trajectory = _trajectory(sim, neighbors, scene.frames, alpha, obj_class == "sport_balls",
                                     log_k, float(np.clip(softness, 2., 8.)))
            yield endpoint, render(trajectory)
