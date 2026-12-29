"""Independently open the composed metric surface, cast and shade each integer pixel."""
import ctypes
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
from pxr import Usd, UsdGeom, UsdShade
from .commons import array_sha

def pointer(data):
    assert data.flags.c_contiguous
    return ctypes.c_void_p(data.ctypes.data)


class Renderer:
    def __init__(self, path, library):
        path = Path(path)
        stage = Usd.Stage.Open(str(path / 'survey_visual.usdc'))
        assert UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == 'Z'
        mesh = UsdGeom.Mesh.Get(stage, '/World/RealRoom/Surface')
        assert mesh and mesh.ComputeVisibility() == 'inherited'
        assert np.array_equal(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), np.eye(4))
        assert (np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3).all()
        self.vertices = np.ascontiguousarray(mesh.GetPointsAttr().Get(), dtype='f4')
        self.faces = np.ascontiguousarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype='u4').reshape(-1, 3)
        var = UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st')
        assert var.GetInterpolation() == 'faceVarying' and not var.IsIndexed()
        self.st = np.array(var.Get()).reshape(-1, 3, 2)
        material = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
        shader = UsdShade.Shader.Get(stage, material.GetPath().AppendChild('Surface'))
        tex = UsdShade.Shader(shader.GetInput('emissiveColor').GetConnectedSource()[0])
        atlas = Path(tex.GetInput('file').Get().resolvedPath)
        assert atlas == path / 'appearance.png' and str(tex.GetInput('sourceColorSpace').Get()) == 'sRGB'
        bytes_rgb = cv2.imread(str(atlas))[:, :, ::-1]
        levels = np.arange(256, dtype='f4') / 255
        self.texture = np.where(levels > .04045, ((levels+.055)/1.055)**2.4, levels/12.92)[bytes_rgb]
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=4)
        self.scene.add_triangles(o3d.core.Tensor(self.vertices), o3d.core.Tensor(self.faces))
        ys, xs = np.indices([480, 640], dtype='f4')
        self.rays = np.dstack([(xs-319.5)/420., (ys-239.5)/420., np.ones_like(xs)])
        self.first = ctypes.CDLL(str(library)).first
        self.first.restype = None

    def render(self, pose):
        pose = np.array(pose, dtype='f4')
        directions = self.rays @ pose[:3, :3].T
        rays = np.dstack([pose[:3, 3] + directions * np.float32(.05), directions])
        hit = self.scene.cast_rays(o3d.core.Tensor.from_numpy(rays), nthreads=4)
        distance = hit['t_hit'].numpy()
        valid = np.isfinite(distance) & (distance >= 0)
        z = np.where(valid, distance + np.float32(.05), np.float32(0))
        primitive = hit['primitive_ids'].numpy()
        triangles = self.st[primitive[valid]]
        weights = hit['primitive_uvs'].numpy()[valid]
        uv = triangles[:, 0] + ((triangles[:, 1]-triangles[:, 0])*weights[:, 0:1] +
                                (triangles[:, 2]-triangles[:, 0])*weights[:, 1:2])
        uv[:, 1] = 1 - uv[:, 1]
        xy = np.zeros((480, 640, 2), dtype='f4')
        xy[valid] = uv * self.texture.shape[1::-1] - .5
        linear = cv2.remap(self.texture, xy, None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)[valid]
        rgb = np.zeros((480, 640, 3), dtype='u1')
        rgb[valid] = np.rint(np.where(linear > .0031308, 1.055*linear**(1/2.4)-.055, linear*12.92)
                             .clip(0, 1)*255).astype('u1')
        # Test off-centre rays spread across the field, including all misses.
        y, x = np.array([(17,7), (43,314), (118,585), (237,319), (310,148), (420,462), (463,632)]).T
        ray_sample = np.ascontiguousarray(rays[y, x])
        t = np.empty(len(y), dtype='f8')
        faces = np.empty(len(y), dtype='i4')
        self.first(pointer(self.vertices), pointer(self.faces), len(self.faces),
                   pointer(ray_sample), len(y), pointer(t), pointer(faces))
        subset = np.isfinite(t)
        assert np.array_equal(subset, valid[y, x]), 'Analytic hit mask mismatch'
        error = abs(t[subset] - distance[y, x][subset])
        maximum = float(error.max(initial=0))
        if maximum > 2e-4:
            raise ValueError(('Independent ray distance drift (metres)', maximum))
        info = dict(rays=array_sha(rays), rgb=array_sha(rgb), z=array_sha(z), hit=array_sha(valid),
                    pixels_hit=int(valid.sum()), independent_rays=len(y), independent_hits=int(subset.sum()),
                    analytic_max_error_m=maximum, independent_faces=faces.tolist())
        return rgb, z, info
