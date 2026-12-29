"""The entire decision worker. Each anonymous row contains just five fits."""
import json
import math
import sys
import time


def choose(five):
    if len(five)!=5:
        raise ValueError('Exactly five current candidates are required')
    solved=[]
    for rank,(ok,n,px) in enumerate(five,1):
        if ok:
            if not isinstance(n,int) or n<12 or not math.isfinite(px) or px<0:
                raise ValueError('Invalid pose support')
            solved.append((-n,px,rank))
    return min(solved)[-1] if solved else 0


if __name__=='__main__':
    answers=[]
    for five in json.load(sys.stdin):
        t=time.perf_counter()
        rank=choose(five)
        answers.append([rank,time.perf_counter()-t])
    json.dump(answers,sys.stdout,allow_nan=False)
