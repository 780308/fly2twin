"""Independently apply the precommitted room gates and show the held-out query overlap and ICL limits."""
from collections import Counter
from .common import EVIDENCE, LIST, NEW, R, errors, publish, read, rows
from .series import ICL

BASE='AlexNet_V00_A_X'
METHODS=('AlexNet_V11_A_X','NetVLAD_V11_A_X')


def classify(root,tag,truth):
    item=read(root/'series'/(tag+'.json'))
    from pathlib import Path
    winners=read(Path(item['choice'])/'winners.json')
    out={}
    for q,cam in truth.items():
        w=winners[q]
        if w['estimate_c2w'] is None:
            out[q]=dict(correct=False,wrong=False,strict=False,severe=False)
        else:
            d,a=errors(w['estimate_c2w'],cam['c2w'])
            ok=d<=.5 and a<=30
            out[q]=dict(correct=ok,wrong=not ok,strict=d<=.05 and a<=5,severe=d>1 or a>60)
    return out


def aggregate(states,ids):
    return {k:sum(states[i][k] for i in ids) for k in ('correct','wrong','strict','severe')}


def comparison(base,test,truth):
    a,b=[aggregate(v,truth) for v in (base,test)]
    new_severe=sorted(q for q in truth if test[q]['severe'] and not base[q]['severe'])
    segment=Counter()
    for q in truth:
        segment[truth[q]['segment']]+=int(test[q]['correct'])-int(base[q]['correct'])
    return dict(before=a,after=b,gain=b['correct']-a['correct'],segments=segment,
                gain_ids=[q for q in sorted(truth) if test[q]['correct'] and not base[q]['correct']],
                loss_ids=[q for q in sorted(truth) if base[q]['correct'] and not test[q]['correct']],
                new_severe=new_severe)


def main():
    review=EVIDENCE/'review/independent'
    assert (review/'icl_replays.json').is_file() and (review/'room_replays.json').is_file()
    dev=R/'room/dev_001'
    confirm=R/'room/confirm_001'
    qd=rows(LIST/'confirm_low.json')
    qc=rows(NEW/'poses.json')
    qi=rows(ICL/'lists/confirm_low.json')
    gc=rows(LIST/'gallery_low.json')
    near={q for q,f in qc.items() if min(errors(f['c2w'],g['c2w'])[0] for g in gc.values())<.05}
    base_dev=classify(dev,BASE,qd)
    base_confirm=classify(confirm,BASE,qc)
    base_icl=classify(R/'icl/regAlex00_001',BASE,qi)
    cold0=classify(R/'room/repeat00_001',BASE,qd)
    details={}
    for tag,short in zip(METHODS,('','Net'),strict=True):
        d=classify(dev,tag,qd)
        c=classify(confirm,tag,qc)
        r=classify(R/'room'/('repeat'+short+'11_001'),tag,qd)
        i=classify(R/'icl'/('reg'+('Net' if short else 'Alex')+'11_001'),tag,qi)
        development=comparison(base_dev,d,qd)
        confirmation=comparison(base_confirm,c,qc)
        icl=comparison(base_icl,i,qi)
        a,b=[sum(v[q]['correct']-u[q]['correct'] for q in qd) for u,v in ((base_dev,cold0),(d,r))]
        noise=max(abs(a),abs(b),abs(a-b))
        guards=dict(full_four_segments=len(qc)==40 and sorted(Counter(f['segment'] for f in qc.values()).values())==[10]*4,
                    sufficient_gain=confirmation['gain']>=2,strictly_above_noise=confirmation['gain']>noise,
                    positive_segments=sum(v>0 for v in confirmation['segments'].values())>=3,
                    strict_nondecrease=confirmation['after']['strict']>=confirmation['before']['strict'],
                    wrong_nonincrease=confirmation['after']['wrong']<=confirmation['before']['wrong'],
                    no_new_severe=not confirmation['new_severe'],development_positive=development['gain']>0)
        details[tag]=dict(development=development,confirmation=confirmation,icl_regression=icl,
                       repeat_envelope_frames=noise,room_gates=guards,room_candidate=all(guards.values()),
                       near_position_N=len(near),near_position_C=[aggregate(v,near)['correct'] for v in (base_confirm,c)],
                       elsewhere_N=len(qc)-len(near),elsewhere_C=[aggregate(v,set(qc)-near)['correct'] for v in (base_confirm,c)])
    net0='NetVLAD_V00_A_X'
    net1=METHODS[1]
    within_net={name:comparison(classify(root,net0,truth),classify(root,net1,truth),truth)
                for name,root,truth in [('dev',dev,qd),('confirm',confirm,qc)]}
    publish('adoption',dict(primary=METHODS[0],nominated=METHODS[1],decisions=details,
            within_netvlad=within_net,independence='one already-known rendered hall, four short routes; ICL data historical',
            recommendation_scope='room-specific only when ICL has a new severe ID; keep existing default'))


if __name__=='__main__':
    main()
