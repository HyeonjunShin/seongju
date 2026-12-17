"""Vectorized GPU occupancy mapping using the existing PyTorch installation."""
import numpy as np
import torch
from mapping import camera_ray_bounds

class GPUOccupancyMap:
    def __init__(self, origin, maximum, voxel, epsilon=.005, device='cuda'):
        self.device = torch.device(device)
        self.origin = np.asarray(origin, np.float32)
        self.maximum = np.asarray(maximum, np.float32)
        self.voxel, self.epsilon = voxel, epsilon
        dims = np.ceil((np.asarray(maximum, np.float64) - np.asarray(origin, np.float64)) / voxel - 1e-9).astype(int)
        self.shape = tuple(dims[::-1])
        z, y, x = torch.meshgrid(*(torch.arange(int(n), device=self.device, dtype=torch.float32) for n in self.shape), indexing='ij')
        self.centers = torch.stack((x.reshape(-1), y.reshape(-1), z.reshape(-1)), dim=1)
        self.centers = (self.centers + .5) * voxel + torch.as_tensor(self.origin, device=self.device)
        self.log_odds = torch.zeros(self.shape, device=self.device, dtype=torch.float32)
        # Torch indexing support for uint32 is incomplete. Values are saturated at uint32 max.
        self.count = torch.zeros(self.shape, device=self.device, dtype=torch.int64)
        self.rgb = torch.zeros((*self.shape, 3), device=self.device, dtype=torch.float32)
        self.weight = torch.zeros(self.shape, device=self.device, dtype=torch.float32)
        self.last_sequence = 0

    @torch.no_grad()
    def update(self, sequence, depth, rgb, base_camera, k, distortion, min_depth=0., max_depth=1.0, epsilon=None, decay=0.):
        if not 0 <= decay <= 1:
            raise ValueError('decay must be between 0 and 1')
        if sequence <= self.last_sequence:
            return False
        epsilon = self.epsilon if epsilon is None else epsilon
        if np.asarray(distortion).size != 5:
            raise ValueError('Expected five Brown-Conrady distortion coefficients')
        d = torch.as_tensor(depth.astype(np.float32) * .001, device=self.device)
        c = torch.as_tensor(rgb, device=self.device)
        inverse = torch.as_tensor(np.linalg.inv(base_camera), dtype=torch.float64, device=self.device)
        p = self.centers.to(torch.float64) @ inverse[:3, :3].T + inverse[:3, 3]
        z = p[:, 2]
        xmin, xmax, ymin, ymax = camera_ray_bounds(k, distortion, *depth.shape)
        valid = ((z > 0) & (z <= max_depth + epsilon) & (p[:, 0] >= xmin*z)
                 & (p[:, 0] <= xmax*z) & (p[:, 1] >= ymin*z) & (p[:, 1] <= ymax*z))
        ids = torch.nonzero(valid, as_tuple=True)[0]
        p = p[ids]
        x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
        k1, k2, p1, p2, k3 = (float(v) for v in np.asarray(distortion).reshape(-1))
        r2 = x*x + y*y
        radial = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2
        xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
        yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
        u = torch.round(float(k[0, 0])*xd + float(k[0, 2])).to(torch.int64)
        v = torch.round(float(k[1, 1])*yd + float(k[1, 2])).to(torch.int64)
        inside = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
        ids, p, u, v = ids[inside], p[inside], u[inside], v[inside]
        measured = d[v, u]
        valid = (measured > 0) & (measured >= min_depth) & (measured <= max_depth)
        delta = measured.to(torch.float64) - p[:, 2]
        free = valid & (delta > epsilon)
        hit = valid & (torch.abs(delta) <= epsilon)
        selected = free | hit
        selected_ids = ids[selected]
        hit_ids = ids[hit]
        log, count = self.log_odds.view(-1), self.count.view(-1)
        colors, weights = self.rgb.view(-1, 3), self.weight.view(-1)
        if decay:
            stale_ids = ids[~selected & (measured > 0) & (p[:, 2] >= min_depth) & (p[:, 2] <= max_depth)]
            log[stale_ids] *= 1 - decay
            cleared_stale = stale_ids[log[stale_ids] < np.log(.7 / .3)]
            colors[cleared_stale] = 0
            weights[cleared_stale] = 0
        log[selected_ids] = torch.clamp(log[selected_ids] + torch.where(hit[selected], .85, -.85), -4, 4)
        count[selected_ids] = torch.clamp(count[selected_ids] + 1, max=np.iinfo(np.uint32).max)
        old_weight = weights[hit_ids]
        colors[hit_ids] += (c[v[hit], u[hit]].to(torch.float32) - colors[hit_ids]) / (old_weight[:, None] + 1)
        weights[hit_ids] = old_weight + 1
        cleared = selected_ids[log[selected_ids] <= np.log(.3 / .7)]
        colors[cleared] = 0
        weights[cleared] = 0
        self.last_sequence = sequence
        return True

    def occupied(self):
        mask = self.log_odds.view(-1) >= np.log(.7 / .3)
        return self.centers[mask].cpu().numpy(), (self.rgb.view(-1, 3)[mask] / 255).cpu().numpy()

    def save_arrays(self):
        return dict(log_odds=self.log_odds.cpu().numpy(), observation_count=self.count.cpu().numpy().astype(np.uint32),
                    rgb=self.rgb.cpu().numpy(), color_weight=self.weight.cpu().numpy())
