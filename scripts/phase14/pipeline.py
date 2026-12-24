"""Explicit Phase XIV dependencies. Separate image generation, construction, observation and adjudication."""
from pathlib import Path

from scripts.phase12.runtime import REPO, files, read, sha
from .acquire import freeze, sense

A = ("H", "M90", "M36", "L", "H_r", "M90_r", "M90_b")
PNP = ("A_H", "A_M90", "A_H_r", "A_M90_r")


class Study:
    def __init__(self, lab, drive):
        self.lab, self.run, self.drive = lab, lab.run, drive
        self.lists = freeze(lab)
        # Check every list byte. The new preflight certificate itself has a fresh clock and PID.
        frozen = REPO/"study/phase14/lists"
        def comparable(path):
            values = files(path)
            values.pop("lock.json")
            receipt = read(path/"lock.json")
            receipt.pop("geometry_checks_sha256")
            return values, receipt
        if comparable(self.lists) != comparable(frozen):
            raise RuntimeError("Formal lists disagree with published freeze")
        self.stage = lab.stage

    def acquire(self):
        self.pool = sense(self.lab, self.lists/"build.json", "capture/build")
        self.dev = sense(self.lab, self.lists/"dev.json", "capture/dev")
        self.ideal = sense(self.lab, self.lists/"gallery_low.json", "capture/gallery_low")

    def task_data(self, split, target):
        lists = self.lists
        paths = [target, lists/f"{split}.json", lists/f"{split}_low.json", lists/"gallery_high.json",
                 lists/"gallery_low.json", lists/"build.json", lists/"groups.json"]
        name = "eligibility/"+split
        return self.stage(name, ["scripts.phase14.eligibility", *paths, self.run/name], paths)

    def prepare_rig(self):
        prior = self.lab.history/"icl/run_001"
        parents = [prior/"A/scene", self.drive, prior/"survey/world.json"]
        self.rig = self.stage("rig", ["scripts.phase14.package", "scaffold", *parents, self.run/"rig"], parents)
        return self.rig

    def build(self, group, assignment=None):
        run = self.run
        source = group.removesuffix("_r")
        raw = run/"inputs"/source
        model = run/"build"/group
        paths = [self.pool, self.lists/"build.json", assignment or self.lists/"groups.json"]
        self.stage("inputs/"+source, ["scripts.phase14.construct", "deliver", *paths, source, raw], paths)
        self.stage("build/"+group, ["scripts.phase14.construct", "fuse", raw, model], [raw])
        pkg = self.stage("package/"+group, ["scripts.phase14.package","mount",model,self.rig,run/"package"/group],
                         [model,self.rig])/"scene"
        reads = [model,raw,pkg,self.rig]
        self.stage("validate/"+group, ["scripts.phase14.package", "reopen", *reads,run/"validate"/group], reads)

    def observe(self, tag, split, *, repeat=False):
        group = tag[2:]
        gauss = tag.startswith("C_")
        requests = {split:self.lists/(split+".json")}
        if split == "dev" and not repeat:
            requests.update(gallery=self.lists/"gallery_low.json", motion=self.rig/"motion.json")
            if tag == "A_H":
                requests["high"] = self.lists/"gallery_high.json"
        if gauss:
            source = {"train": self.run/"train"/group, "build": self.run/"build"/group/"survey",
                      "raw": self.run/"inputs"/group}
            # Gaussian.open_training expects a parent of survey. Only mount survey under that parent.
        else:
            source = {"package":self.run/"package"/group/"scene"}
        name = ("reload/" if repeat else "observe/")+split+"/"+tag
        cmd = ["scripts.phase14.observe","--tag",tag,"--out",self.run/name]
        for key, path in source.items():
            cmd.extend(["--"+key, path.parent if key == "build" else path])
        for item, request in requests.items():
            cmd.extend(["--requests",item,request])
        return self.stage(name,cmd,[*source.values(),*requests.values()],cuda=gauss)

    def score(self, tag, split, target, *, repeat=False):
        base = "A_M36" if split == "explore" else tag[:2]+"H"
        view = ("reload/" if repeat else "observe/")+split
        reads = [self.lists/(split+".json"), target, self.run/view/tag/split]
        name = ("rescore/" if repeat else "score/")+split+"/"+tag
        cmd = ["scripts.phase14.quality","--request",reads[0],"--target",target,"--candidate",reads[2],
               "--split",split,"--run-id",self.run.name,"--out",self.run/name]
        if tag != base:
            reads.append(self.run/view/base/split)
            cmd.extend(["--anchor",reads[-1]])
        return self.stage(name,cmd,reads,metrics=True)

    def localize(self, tag, split, queries):
        high = tag == "A_H_high"
        lib = self.run/"observe/dev"/("A_H" if high else tag)/("high" if high else "gallery")
        if tag == "world":
            lib = self.ideal
        poses = self.lists/("gallery_high.json" if high else "gallery_low.json")
        q = self.lists/(split+"_low.json")
        name = "local/"+split+"/"+tag
        cmd = ["scripts.phase14.localize","--gallery",lib,"--query",queries,"--gallery-poses",poses,
               "--query-poses",q,"--out",self.run/name/"results"]
        reads = [lib/"rgb", queries/"rgb", poses, q]
        if tag in PNP:
            cmd.append("--pnp")
            reads.append(lib/"z")
        folder = self.stage(name,cmd,reads,metrics=True)/"results"
        if tag not in ("A_H","C_H","A_H_high"):
            base = self.run/"local"/split/("C_H" if tag.startswith("C_") else "A_H")/"results"
            pair = "compare/"+split+"/"+tag
            self.stage(pair,["scripts.phase14.localize","compare","--base",base,"--treatment",folder,
                             "--out",self.run/pair/"results"],[base,folder])

    def measure(self, tag, split, target, queries):
        self.observe(tag,split)
        self.score(tag,split,target)
        if tag == "A_H":
            self.localize("A_H_high",split,queries)
        self.localize(tag,split,queries)
        if tag == "A_H":
            self.localize("world",split,queries)

    def develop(self, groups=A):
        self.acquire()
        self.prepare_rig()
        queries = self.task_data("dev",self.dev)
        for group in groups:
            self.build(group)
            self.measure("A_"+group,"dev",self.dev,queries)

    def gate(self):
        from .counts import REQUIRED
        reference = REPO/"study/phase14"
        paths = [reference/"evidence/sensor/calibration.json",reference/"protocol.md",reference/"explore-lock.md"]
        base = self.run/"score/dev"
        code = ["scripts.phase14.decision",base,*paths,self.run/"decision"]
        out = self.stage("decision",code,[*(base/tag/"frames.csv" for tag in REQUIRED),*paths])
        return read(out/"trigger.json")

    def gaussian(self, group, *, pilot):
        if group not in ("H","M90") or (pilot and group != "H"):
            raise ValueError("Only the registered Gaussian comparison is allowed")
        root = self.run
        build, raw = root/"build"/group, root/"inputs"/group
        seed = root/"seed"/group
        args = ["--build",build,"--raw",raw]
        reads = [build/"survey",raw]
        module = "scripts.phase14.gaussian"
        self.stage("seed/"+group,[module,"seed",*args,"--out",seed],reads)
        stage = "pilot_C/"+group if pilot else "train/"+group
        budget = ["--seed",seed,"--steps","2000" if pilot else "50000"]
        train = self.stage(stage,[module,"train",*args,*budget,"--out",root/stage],
                           [*reads,seed],cuda=True,persist=True)
        verify = "witness/"+("pilot_" if pilot else "")+group
        witness = self.stage(verify,[module,"verify",*args,*budget,"--train",train,"--render-check",
                            "--near",".05","--far","10","--out",root/verify],[*reads,seed,train],cuda=True)
        report = read(witness/"receipt.json")
        if (report["status"] != "PASS" or report["iteration"] != int(budget[-1])
                or not any(r["paired_pixels"] for r in report["witnesses"])):
            raise RuntimeError("C readback failed")

    def develop_c(self, pilot_only=False):
        gate = self.gate()
        if gate["E2"] != "GO_AFTER_RESOURCE_CHECK":
            raise RuntimeError("No growth above repeat noise, adjudicate the independent support alternative")
        self.gaussian("H",pilot=True)
        if pilot_only:
            return
        queries = self.task_data("dev",self.dev)
        for group in ("H","M90"):
            self.gaussian(group,pilot=False)
            self.measure("C_"+group,"dev",self.dev,queries)

    def explore(self):
        if not self.gate()["explore"]:
            print("No prespecified gap. Skip exploration.")
            return
        ids = [a for a in read(self.lists/"groups.json")["M36"] if a.endswith("_h140")]
        assert len(ids) == 326
        depth = self.run/"inputs/M36/depth"
        scouts = [depth/(ids[round(i*325/71)]+".png") for i in range(72)]
        roster = self.lists/"build.json"
        rule = REPO/"study/phase14/explore-lock.md"
        selected = self.stage("guide",["scripts.phase14.guided",roster,depth,rule,self.run/"guide"],
                              [roster,rule,*scouts])
        seen = read(self.run/"_state/guide.json")
        actual = read(self.run/"_attempts"/seen["attempt"]/"guide/reads.json")
        if {k for k in actual if k.endswith(".png")} != set(map(str,scouts)):
            raise RuntimeError("Unexpected scout inputs")
        self.build("G36",assignment=selected/"groups.json")
        target = sense(self.lab,self.lists/"explore.json","capture/explore")
        for label in ("A_M36","A_G36"):
            self.observe(label,"explore")
            self.score(label,"explore",target)

    def confirm(self, *, reload):
        """Require the committed second lock *before* exposing independent confirmation images."""
        import subprocess
        from .acquire import HASH
        doc = REPO/"study/phase14/confirmation.json"
        path = str(doc.relative_to(REPO))
        if subprocess.check_output(["git","show","HEAD:"+path],cwd=REPO) != doc.read_bytes():
            raise ValueError("The confirmation lock has not been committed")
        seal = read(doc)
        order = ["A_"+g for g in A]+["C_H","C_M90"]
        if (seal["arms"] != order or seal["protocol"] != HASH or seal["labels_released_before_lock"]
                or seal["lists"] != read(self.lists/"lock.json")["products"]):
            raise ValueError("Incompatible group or pose lock")
        for key, value in seal["code"].items():
            if sha(REPO/key) != value:
                raise ValueError(f"Locked implementation changed: {key}")
        if seal["development_root"] == str(self.run):
            for key, value in seal["parents"].items():
                record = read(self.run/"_state"/(key+".json"))
                if record["status"] != "complete" or record["product"] != value:
                    raise ValueError(f"Parent changed after development: {key}")
        target = sense(self.lab,self.lists/"confirm.json","capture/confirm")
        queries = self.task_data("confirm",target)
        for label in order:
            self.measure(label,"confirm",target,queries)
        if reload:
            for label in ("A_H","A_M90","C_H","C_M90"):
                self.observe(label,"confirm",repeat=True)
                self.score(label,"confirm",target,repeat=True)
