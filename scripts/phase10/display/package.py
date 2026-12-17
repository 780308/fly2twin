"""Compose a common metric USD mesh with one baked, emissive sRGB UV map."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build(base, layout_path, texture, output):
    output.mkdir(parents=True)
    receipt = json.loads((base/'package_receipt.json').read_text())
    for name, hashed in receipt['sha256'].items():
        if sha(base/name) != hashed:
            raise ValueError(f'Base package asset changed: {name}')
        shutil.copyfile(base/name, output/name)
    shutil.copyfile(texture, output/'appearance.png')
    stage = Usd.Stage.Open(str(output/'survey_visual.usdc'))
    mesh = UsdGeom.Mesh.Get(stage, '/World/RealRoom/Surface')
    with np.load(layout_path) as layout:
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        if not np.array_equal(faces, layout['faces']):
            raise ValueError('Different face order in display mesh')
        prim = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        prim.Set(Vt.Vec2fArray.FromNumpy(layout['uv'].reshape(-1, 2)))
    mesh.CreateSubdivisionSchemeAttr('none')
    material = UsdShade.Material.Define(stage, '/World/Looks/SurveyTexture')
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('Surface'))
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
    shader.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
    shader.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
    st = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('Coordinates'))
    st.CreateIdAttr('UsdPrimvarReader_float2')
    st.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    tex = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('Texture'))
    tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./appearance.png'))
    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st.CreateOutput('result', Sdf.ValueTypeNames.Float2))
    shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput('surface', Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    shutil.copyfile(output/'tum_patrol.usda', output/'scene.usda')
    receipt['stage'] = 'scene.usda'
    receipt['layout_sha256'] = sha(layout_path)
    receipt['representation'] = output.name
    receipt['sha256'] = {p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != 'package_receipt.json'}
    (output/'package_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('base','layout','texture','output'):
        p.add_argument(name, type=Path)
    a=p.parse_args()
    build(a.base, a.layout, a.texture, a.output)
