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
        if files(self.lists) != files(REPO/"study/phase14/lists"):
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

    def build(self, group):
        run = self.run
        source = group.removesuffix("_r")
        raw = run/"inputs"/source
        model = run/"build"/group
        paths = [self.pool, self.lists/"build.json", self.lists/"groups.json"]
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
        base = tag[:2]+"H"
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
