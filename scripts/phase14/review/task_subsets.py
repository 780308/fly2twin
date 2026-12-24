"""Decode the two sealed CPU rankings independently; check the exact PnP input contract."""
import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.phase14.review.freeze import REPO, git, read
from scripts.phase14.review.gaussian import sha


def packet_size(specs):
    size=0
    for shape,dtype in specs:
        header=io.BytesIO()
        dtype=np.dtype(dtype)
        np.lib.format.write_array_header_1_0(header,dict(descr=dtype.str,fortran_order=False,shape=shape))
        size+=header.tell()+int(np.prod(shape))*dtype.itemsize
    return size


def rank_inputs(loc):
    audit=read(loc/"audit.json")
    slots=read(loc/"unseal.json")["slot_ids"]
    q,g=slots["query"],slots["gallery"]
    pnp=read(loc/"pnp.json")
    c=pnp["candidate_slots"]
    nq,ng,nc=len(q),len(g),len(c)
    assert q==pnp["query_slots"]
    assert len(set(q))==nq and len(set(g))==ng and set(c)<=set(g)
    seal=loc/"ranking_opaque.npz"
    assert sha(seal)==audit["ranking_sealed"]["sha256"]
    assert audit["ranking_sealed"]["monotonic_ns"]<audit["pose_unseal_start_monotonic_ns"]
    image=(480,640,3)
    common=[((nq,*image),"u1")]
    rank_stream=common+[((ng,*image),"u1")]
    pnp_stream=common+[((nc,*image),"u1"),((nc,480,640),"<f4"),((nc,4,4),"<f8"),
                       ((3,3),"<f8"),((3,3),"<f8"),((nq,5),"<i8"),((nc,),"u1")]
    tested={}
    for kind,spec in (("rank",rank_stream),("pnp",pnp_stream)):
        worker=audit["workers"][kind]
        binary=packet_size(spec)
        allowed={"/usr","/opt/python","/app/worker.py"}
        if kind=="rank":
            allowed.add("/model/hub/checkpoints/alexnet-owt-7be5be79.pth")
        assert set(worker["mounts_read_only"].values())==allowed
        assert worker["input_bytes"]==binary and worker["returncode"]==0
        tested[kind]=dict(packet_bytes=binary,readonly_mounts=sorted(allowed),arrays=[list(a) for a,t in spec],
                          worker_sha256=worker["worker_sha256"])
    with np.load(seal) as a:
        ranked={qid:[g[ix] for ix in ordered] for qid,ordered in zip(q,a["ranks"],strict=True)}
    assert set(c)=={g for order in ranked.values() for g in order[:5]}
    return set(g),ranked,tested


def split_audit(run,split):
    arms=["H","M90"]
    load=[rank_inputs(run/f"local/{split}/A_{arm}/results") for arm in arms]
    common=load[0][0]&load[1][0]
    common_query=set(load[0][1])&set(load[1][1])
    pair=read(run/f"compare/{split}/A_M90/results/comparison.json")
    assert common==set(pair["common_gallery_ids"]) and common_query==set(pair["common_query_ids"])
    query=read(run/f"lists/{split}_low.json")["frames"]
    galleries=read(run/"lists/gallery_low.json")["frames"]
    g={r["id"]:np.array(r["c2w"]) for r in galleries}
    thresholds={}
    for gate in (.45,.50,.55):
        expected=pair["by_threshold_m"][f"{gate:.2f}"]
        reports={}
        for subset in ("all","matchable","common_gallery_all_queries","common_available","common_available_matchable"):
            counters=[]
            for i,(available,rankings,_) in enumerate(load):
                kept=common if subset.startswith("common") else available
                count=one=five=0
                for r in query:
                    q=np.array(r["c2w"])
                    eligible={k for k,m in g.items() if np.linalg.norm(q[:3,3]-m[:3,3])<=gate and
                              np.degrees(Rotation.from_matrix(q[:3,:3].T@m[:3,:3]).magnitude())<=30.}
                    if subset=="matchable" and not eligible: continue
                    if subset.startswith("common_available") and r["id"] not in common_query: continue
                    if subset=="common_available_matchable" and not (eligible&common): continue
                    order=[k for k in rankings.get(r["id"],[]) if k in kept]
                    count+=1
                    one+=bool(eligible&set(order[:1]))
                    five+=bool(eligible&set(order[:5]))
                reported=expected[subset][("base","treatment")[i]]
                assert (count,one,five)==(reported["top1"]["n"],reported["top1"]["hits"],reported["top5"]["hits"])
                counters.append(dict(arm=arms[i],n=count,top1=one,top5=five))
            reports[subset]=counters
        thresholds[f"{gate:.2f}"]=reports
    return dict(galleries=[len(t[0]) for t in load],common_gallery=len(common),common_queries=len(common_query),
                thresholds=thresholds,worker_inputs={a:v[2] for a,v in zip(arms,load)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=["dev","confirm"])
    p.add_argument("out",type=Path)
    args=p.parse_args()
    run=REPO.parent/"fly2twin_work/phase14_robot_view/icl/main_001"
    report=split_audit(run,args.split)
    report.update(status="PASS",split=args.split,version=git("rev-parse","HEAD").decode().strip(),review_sha256=sha(Path(__file__)),
                  checked_utc=datetime.now(timezone.utc).isoformat(),python=sys.version.split()[0],
                  command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.task_subsets",args.split,str(args.out)]),cwd=str(REPO))
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(report["thresholds"]["0.50"]["common_available_matchable"])


if __name__=="__main__": main()
