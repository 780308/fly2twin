"""Open both delivered USDs and verify the common physics and native SH3 payload."""
import json
from pathlib import Path
import sys

from pxr import Gf, Usd, UsdGeom, UsdPhysics

args=sys.argv[1:]
s0,s2=[Usd.Stage.Open(str(path)) for path in args[:2]]
assert s0 and s2

def physics(stage):
    cache=UsdGeom.XformCache()
    family=("PhysicsRigidBodyAPI","PhysicsCollisionAPI","PhysicsArticulationRootAPI",
            "PhysxRigidBodyAPI","PhysxArticulationAPI","PhysxSceneAPI")
    return {str(p.GetPath()):(str(p.GetTypeName()),tuple(p.GetAppliedSchemas()),
                              cache.GetLocalToWorldTransform(p))
            for p in stage.Traverse() if p.IsA(UsdPhysics.Scene) or p.IsA(UsdPhysics.Joint)
            or any(x in p.GetAppliedSchemas() for x in family)}

physics0,physics2=physics(s0),physics(s2)
assert physics0==physics2
for s in [s0,s2]:
    assert UsdGeom.GetStageMetersPerUnit(s)==1 and UsdGeom.GetStageUpAxis(s)=="Z"
prim_path="/World/Visual/PhaseIXGaussian"
prim=s2.GetPrimAtPath(prim_path)
assert not s0.GetPrimAtPath(prim_path) and prim.GetTypeName()=="ParticleField3DGaussianSplat"
assert not prim.HasAPI(UsdPhysics.CollisionAPI)
positions=prim.GetAttribute("positions").Get()
degree=prim.GetAttribute("radiance:sphericalHarmonicsDegree").Get()
assert len(positions)==906517 and degree==3
assert UsdGeom.XformCache().GetLocalToWorldTransform(prim)==Gf.Matrix4d(1.)
room1,room2=(UsdGeom.Imageable.Get(s,"/World/RealRoom/Surface") for s in (s0,s2))
assert room1.ComputeVisibility()==UsdGeom.Tokens.inherited and room2.ComputeVisibility()==UsdGeom.Tokens.invisible
report={"stage_paths":args[:2],"same_composed_physics":list(physics0),"composed_physics_prim_count":len(physics0),
        "t2_prim":prim_path,"gaussian_count":len(positions),"sh_degree":degree,
        "t0_tsdf_visible":True,"t2_tsdf_visible":False,"t2_gaussian_collision_enabled":False,
        "world_axes":"metric Z-up; Gaussian world transform identity"}
Path(args[2]).write_text(json.dumps(report,indent=2)+"\n")
