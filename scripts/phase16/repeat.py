"""Compare raw-pixel direct runs, exhaustive-cache replays and clean-room repeats."""
from pathlib import Path
from scripts.phase12.runtime import read,write,sha,files
from .freeze import R,D,LOCK
from .ledger import verify
from .series import inspect_series
from .pairs import load_candidates

DIRECT=['direct00_001','direct11_001','repeat00_001','repeat11_001','repeatNet00_001','repeatNet11_001']
TIME_KEYS={'pnp_s','match_s','filter_s','choice_s'}


def equal(a,b):
    return {k:v for k,v in a.items() if k not in TIME_KEYS}=={k:v for k,v in b.items() if k not in TIME_KEYS}


def check(root):
    old=R/'room/dev_001'
    launch=read(root.parent/(root.name+'.launch.json'))
    assert launch['exit']==0 and launch['trace']==sha(root/'opens') and launch['blind']==sha(root/'blind.json')
    assert read(root/'blind.json')['series']==files(root/'series')
    assert len([n for n in launch['opened'] if n.startswith('/input/query/rgb/')])==40
    assert not any(k.startswith('/input/query/') and not k.startswith('/input/query/rgb/') for k in launch['data'])
    generated=read(root/'gallery/sandbox.json')
    assert generated['trace']==sha(root/'gallery/opens')
    assert not any(n.startswith('/input/query/') for n in generated['read'])
    sizes={}
    for sub in ['V00','V10','V01','V11','masks']:
        hashes=files(root/'gallery'/sub)
        assert hashes==files(old.parent/'gallery_001'/sub)
        sizes[sub]=len(hashes)
    results={}
    for item in sorted((root/'series').glob('*.json')):
        a=inspect_series(item)
        b=inspect_series(old/'series'/item.name)
        name=item.stem
        left=read(Path(a['rank'])/'ranks.json')
        right=read(Path(b['rank'])/'ranks.json')
        assert all(left[k]==right[k] for k in ('scores','ranking','active','empty','opaque_g','opaque_q'))
        uids=set(left['ranking'])
        gids=set(left['active'])
        raw=load_candidates(list(map(Path,a['solved'])),uids,gids)
        cached=load_candidates(list(map(Path,b['solved'])),uids,gids,True)
        assert len(raw)==200 and all(equal(v,cached[k]) for k,v in raw.items())
        wind=read(Path(a['choice'])/'winners.json')
        winc=read(Path(b['choice'])/'winners.json')
        assert all(equal(w,winc[q]) for q,w in wind.items())
        qa,qb=[read(folder/'scored'/name/'queries.json') for folder in (root,old)]
        assert all(all(row[k]==ref[k] for k in ('q','chosen','g','estimate_c2w','state',
                    'strict','severe','t','r','R','C','geometric5')) for row,ref in zip(qa,qb,strict=True))
        summary=read(root/'scored'/name/'summary.json')
        verify(root/'scored'/name)
        assert summary['U'] is None
        results[name]=dict(pair_equal=200,ranking_equal=3840,winner_equal=40,queries_equal=40,
             query_sha=sha(root/'scored'/name/'queries.json'),**summary)
    return dict(launch=sha(root.parent/(root.name+'.launch.json')),blind=sha(root/'blind.json'),
                start=launch['started'],end=launch['ended'],gallery_files_equal=sizes,series=results)


def main():
    rooms=R/'room'
    reports={key:check(rooms/key) for key in DIRECT}
    noise={}
    ref='AlexNet_V00_A_X'
    for tag,source in [('AlexNet_V11_A_X','repeat11_001'),('NetVLAD_V11_A_X','repeatNet11_001')]:
        rates=[]
        for key,run in [(ref,'repeat00_001'),(tag,source)]:
            current=read(rooms/'dev_001/scored'/key/'summary.json')['C']
            rates.append([current,reports[run]['series'][key]['C']])
        changes=[b-a for a,b in rates]
        changes.append(changes[1]-changes[0])
        noise[tag]=dict(counts=rates,change_frames=changes,envelope=max(map(abs,changes)))
    print('Independent direct-versus-full comparisons',len(reports),'noise',noise)
    write(D/'evidence/review/repeat.json',dict(runs=reports,repeat=noise))


if __name__=='__main__':
    main()
