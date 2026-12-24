"""Attribute each fresh visual stage once. Shared costs and the selected per-frame times are different views."""
from collections import defaultdict
from math import isclose

from .counts import groupby
from .task_table import rows, write


def charge(stage):
    parts = stage.split("/")
    role = parts[0]
    if role in ("observe","score","local","compare","reload","rescore"):
        return parts[2], role+"_"+parts[1]
    if role in ("inputs","build","package","validate"):
        return "A_"+parts[1], role
    if stage == "guide":
        return "A_G36", "guide"
    if role == "pilot_C" or stage == "witness/pilot_H":
        return "pilot", role
    if role in ("seed","train","witness"):
        return "C_"+parts[1], role
    if role in ("proposal","check","lists","capture","rig","eligibility","decision"):
        return "shared", "_".join(parts)
    raise ValueError(f"Unattributed expense: {stage}")


def costs(folder,out):
    inventory = rows(folder/"costs.csv")
    inputs = groupby(rows(folder/"inputs.csv"),"group")
    fields = defaultdict(dict)
    total = 0.
    for row in inventory:
        key, category = charge(row["stage"])
        if int(row["exit"]) != 0 or float(row["seconds"]) <= 0 or category in fields[key]:
            raise ValueError("Duplicate, incomplete or failed work")
        fields[key][category] = row
        total += float(row["seconds"])
    account = []
    for key,entries in sorted(fields.items()):
        def wall(*categories):
            return sum(float(entries[k]["seconds"]) for k in categories if k in entries)
        def peak(field):
            return max((float(x[field]) for x in entries.values() if x[field]),default=None)
        views = inputs.get(key[2:].removesuffix("_r"),[])
        heights = [r["id"].rsplit("_",1)[1] for r in views]
        first = entries.get("observe_dev",entries.get("observe_explore"))
        account.append(dict(run=inventory[0]["run"],asset=key,stages=len(entries),
            selected_sensor_s=sum(float(v["sensor_s"]) for v in views) if views else None,
            ordered_height_changes=sum(a!=b for a,b in zip(heights,heights[1:])) if views else None,
            select_s=wall("inputs","guide"),build_s=wall("build"),package_s=wall("package"),
            seed_s=wall("seed"),fit_stage_s=wall("train","pilot_C"),validate_s=wall("validate","witness"),
            first_load_and_render_s=(float(first["load_s"])+float(first["first_render_s"])) if first else None,
            observe_dev_views=entries.get("observe_dev",{}).get("n"),observe_dev_s=wall("observe_dev"),
            observe_confirm_views=entries.get("observe_confirm",{}).get("n"),observe_confirm_s=wall("observe_confirm"),
            eval_dev_s=wall("score_dev","local_dev","compare_dev"),
            quality_confirm_s=wall("score_confirm"),task_confirm_s=wall("local_confirm","compare_confirm"),
            repeat_s=wall("reload_confirm","rescore_confirm"),explore_s=wall("observe_explore","score_explore"),
            shared_s=wall(*entries) if key=="shared" else None,charged_s=wall(*entries),
            worker_cpu_s=sum(float(e["worker_cpu_s"]) for e in entries.values()),
            peak_rss_mib=peak("peak_rss_kib")/1024,peak_allocated_mib=peak("peak_allocated_mib"),
            peak_reserved_mib=peak("peak_reserved_mib")))
    if not isclose(sum(x["charged_s"] for x in account),total):
        raise ValueError("Cost partition failed")
    write(out/"cost_by_stage.csv",account)
