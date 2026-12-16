"""Export the exposed faces of occupied voxels as a binary STL in metres."""
import struct
import numpy as np

# Normal, neighbour offset in ZYX, and outward-wound XYZ corner offsets.
FACES = (
    ((1, 0, 0), (0, 0, 1), ((1,0,0), (1,1,0), (1,1,1), (1,0,1))),
    ((-1, 0, 0), (0, 0, -1), ((0,0,0), (0,0,1), (0,1,1), (0,1,0))),
    ((0, 1, 0), (0, 1, 0), ((0,1,0), (0,1,1), (1,1,1), (1,1,0))),
    ((0, -1, 0), (0, -1, 0), ((0,0,0), (1,0,0), (1,0,1), (0,0,1))),
    ((0, 0, 1), (1, 0, 0), ((0,0,1), (1,0,1), (1,1,1), (0,1,1))),
    ((0, 0, -1), (-1, 0, 0), ((0,0,0), (0,1,0), (1,1,0), (1,0,0))),
)
TRIANGLE = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])

def export_stl(path, occupied, origin, voxel_size):
    occupied = np.asarray(occupied, dtype=bool)
    if occupied.ndim != 3 or not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError('Expected a 3D occupancy array and positive voxel size')
    origin = np.asarray(origin, dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('Expected a finite XYZ origin')
    padded = np.pad(occupied, 1)
    nz, ny, nx = occupied.shape
    count = 0
    with open(path, 'xb') as output:
        output.write(b'robot_base coordinates in metres'.ljust(80, b'\0'))
        output.write(struct.pack('<I', 0))
        for normal, (dz, dy, dx), corners in FACES:
            neighbour = padded[1+dz:1+dz+nz, 1+dy:1+dy+ny, 1+dx:1+dx+nx]
            indices = np.argwhere(occupied & ~neighbour)
            for start in range(0, len(indices), 50000):
                xyz = indices[start:start+50000, ::-1].astype(np.float64)
                vertices = origin + (xyz[:, None, :] + np.asarray(corners)) * voxel_size
                triangles = np.zeros((len(xyz), 2), dtype=TRIANGLE)
                triangles['normal'] = normal
                triangles['vertices'][:, 0] = vertices[:, (0, 1, 2), :]
                triangles['vertices'][:, 1] = vertices[:, (0, 2, 3), :]
                output.write(triangles.tobytes())
                count += 2 * len(xyz)
        output.seek(80)
        output.write(struct.pack('<I', count))
    return count
