"""Apply the two predeclared gates. Do not read an acquisition score before locking X/SIFT."""
import sys
from pathlib import Path
from scripts.phase12.runtime import read,sha,write,now,revision
from .bench import PAPER,ROOT,TOOLS

HIST=ROOT/'icl/replay_001/dev/scored/diagnose'
LOCK=PAPER/'evidence/locks'


def choose_tool():
    scores={}
    for tool in TOOLS:
        p=HIST/('M90_'+tool)/'native.json'
        r=read(p)
        assert len(r)==len({a['id'] for a in r})==40
        scores[tool]=dict(correct=sum(a['state']=='CORRECT' for a in r),wrong=sum(a['state']=='WRONG' for a in r),
                          strict=sum(a['strict'] for a in r),source_sha256=sha(p))
    a,x=(scores[t] for t in TOOLS)
    use_x=x['correct']>a['correct'] and x['wrong']<=a['wrong']
    out=LOCK/'primary.json'
    if out.exists() or (ROOT/'icl/select_001').exists():
        raise RuntimeError('The primary choice must precede ICL acquisition selection')
    result=dict(time=now(),protocol=sha(PAPER/'protocol.md'),commit=revision()['head'],scene='icl',
                run='replay_001',split='dev',asset='M90',denominator=40,tools=scores,selected='X' if use_x else 'SIFT')
    write(out,result)
    print(result,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['primary']:
        choose_tool()
    else:
        raise SystemExit('Use primary')
