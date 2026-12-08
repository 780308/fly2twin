"""Author the metric articulated robot from a single versioned parameter file."""
import math

from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROBOT = "/World/DynamicRobot"
BASE = f"{ROBOT}/Base"
WHEELS = ("LeftWheel", "RightWheel")
SCENE = "/World/PhaseVIPhysics"


def box(stage, path, position, size, color):
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1.)
    shape.AddTranslateOp().Set(Gf.Vec3d(*position))
    shape.AddScaleOp().Set(Gf.Vec3f(*size))
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return shape.GetPrim()


def material(stage, name, params):
    surface = UsdShade.Material.Define(stage, f"/World/PhaseVIMaterials/{name}")
    physics = UsdPhysics.MaterialAPI.Apply(surface.GetPrim())
    physics.CreateStaticFrictionAttr(params["static"])
    physics.CreateDynamicFrictionAttr(params["dynamic"])
    physics.CreateRestitutionAttr(0.)
    compliance = PhysxSchema.PhysxMaterialAPI.Apply(surface.GetPrim())
    compliance.CreateFrictionCombineModeAttr(params["combine"])
    return surface


def bind_surface(prim, surface):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(surface, materialPurpose="physics")


def collision(prim, cfg, surface):
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    physics = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    physics.CreateContactOffsetAttr(cfg["contact_offset_m"])
    physics.CreateRestOffsetAttr(cfg["rest_offset_m"])
    bind_surface(prim, surface)


def rigid(stage, path, position, params, diag, config):
    obj = UsdGeom.Xform.Define(stage, path)
    obj.AddTranslateOp().Set(Gf.Vec3d(*position))
    prim = obj.GetPrim()
    api = UsdPhysics.RigidBodyAPI.Apply(prim)
    api.CreateRigidBodyEnabledAttr(True)
    api.CreateKinematicEnabledAttr(False)
    physx = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    physx.CreateDisableGravityAttr(False)
    physx.CreateSleepThresholdAttr(0.)
    physx.CreateMaxDepenetrationVelocityAttr(config["max_depenetration_velocity_m_s"])
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(params["mass_kg"])
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*params.get("inertia_kg_m2", diag)))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*params.get("com_m", [0, 0, 0])))
    qx, qy, qz, qw = params.get("inertia_axes_xyzw", [0., 0., 0., 1.])
    mass.CreatePrincipalAxesAttr(Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz)))
    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    return prim


def attach(joint, link_path, anchor):
    joint.CreateBody0Rel().SetTargets([Sdf.Path(BASE)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(link_path)])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*anchor))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateCollisionEnabledAttr(False)


def write_model(path, config):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    root = UsdGeom.Xform.Define(stage, ROBOT)
    root.AddTranslateOp().Set(Gf.Vec3d(0))
    root.AddOrientOp().Set(Gf.Quatf(1))
    root.GetPrim().CreateAttribute("fly2twin:modelName", Sdf.ValueTypeNames.String).Set(config["name"])
    p = config["physics"]
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    art = PhysxSchema.PhysxArticulationAPI.Apply(root.GetPrim())
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(p["solver_position_iterations"])
    art.CreateSolverVelocityIterationCountAttr(p["solver_velocity_iterations"])

    body_mat, tire_mat, support_mat = (material(stage, key, config["material"][key]) for key in ("body", "tire", "support"))
    ch = config["chassis"]
    sx, sy, sz = ch["size_m"]
    inertia = [ch["mass_kg"] * axis / 12 for axis in (sy*sy+sz*sz, sx*sx+sz*sz, sx*sx+sy*sy)]
    rigid(stage, BASE, [0, 0, 0], ch, inertia, p)
    chassis = box(stage, f"{BASE}/Chassis", ch["center_m"], ch["size_m"], (.10, .63, .68))
    collision(chassis, p, body_mat)

    if "sensor_collision" in ch:
        sensor = ch["sensor_collision"]
        housing = UsdGeom.Cylinder.Define(stage, f"{BASE}/SensorHousing")
        housing.CreateAxisAttr("Z")
        housing.CreateRadiusAttr(sensor["radius_m"])
        housing.CreateHeightAttr(sensor["length_m"])
        housing.AddTranslateOp().Set(Gf.Vec3d(*sensor["center_m"]))
        housing.CreateDisplayColorAttr([Gf.Vec3f(.17)])
        collision(housing.GetPrim(), p, body_mat)

    wh = config["wheel"]
    radial = wh["mass_kg"] * (3 * wh["radius_m"]**2 + wh["width_m"]**2) / 12
    axial = wh["mass_kg"] * wh["radius_m"]**2 / 2
    for side, side_sign in zip(WHEELS, (1, -1)):
        link = f"{ROBOT}/{side}"
        anchor = [wh["x_m"], side_sign * wh["track_m"] / 2, wh["z_m"]]
        rigid(stage, link, anchor, wh, [radial, axial, radial], p)
        tire = UsdGeom.Cylinder.Define(stage, f"{link}/Tire")
        tire.CreateAxisAttr("Y")
        tire.CreateRadiusAttr(wh["radius_m"])
        tire.CreateHeightAttr(wh["width_m"])
        tire.CreateDisplayColorAttr([Gf.Vec3f(.17)])
        collision(tire.GetPrim(), p, tire_mat)
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{ROBOT}/Joints/{side}")
        joint.CreateAxisAttr("Y")
        attach(joint, link, anchor)
        api = PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
        api.CreateJointFrictionAttr(0.)
        api.CreateMaxJointVelocityAttr(math.degrees(p["max_joint_velocity_rad_s"]))
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.)
        drive.CreateDampingAttr(config["drive"]["damping_N_m_per_rad_s"] * math.pi / 180)
        drive.CreateMaxForceAttr(config["drive"]["force_limit_N_m"])
        drive.CreateTargetVelocityAttr(0.)

    for index, support in enumerate(config["supports"]):
        part = f"Support{index}"
        anchor = support["position_m"]
        link = f"{ROBOT}/{part}"
        inertia = [0.4 * support["mass_kg"] * support["radius_m"]**2] * 3
        rigid(stage, link, anchor, support, inertia, p)
        sphere = UsdGeom.Sphere.Define(stage, f"{link}/Contact")
        sphere.CreateRadiusAttr(support["radius_m"])
        sphere.CreateDisplayColorAttr([Gf.Vec3f(.84, .66, .25)])
        collision(sphere.GetPrim(), p, support_mat)
        cls = UsdPhysics.FixedJoint if support["joint"] == "fixed" else UsdPhysics.SphericalJoint
        joint = cls.Define(stage, f"{ROBOT}/Joints/{part}")
        attach(joint, link, anchor)

    stage.GetRootLayer().Save()
