"""Write the measured LiDAR voxel envelope with the historical Phase II mesher."""
import json
import sys
from pathlib import Path

import numpy as np


if __name__=='__main__':
    code, out = map(Path, sys.argv[1:])
    sys.path.insert(0, str(code))
    from build_occupancy import boundary_mesh, ply_mesh, RESOLUTION

    assert RESOLUTION == .10
    with np.load(out/'solid_cells.npz') as data:
        pts, faces = boundary_mesh(data['mask'], data['origin'])
    ply_mesh(out/'collision_mesh.ply', pts, faces)
    (out/'mesh_counts.json').write_text(json.dumps(dict(vertices=len(pts),triangles=len(faces)))+'\n')
