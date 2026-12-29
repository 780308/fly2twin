"""Build anonymized reviewer packets from historical native streams and fixed ranks."""
import argparse
from .source import E, R17, old_batch, prepare
from .commons import read, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    args = parser.parse_args()
    out = R17/'review'/args.run
    (out/'fit_input').mkdir(parents=True, exist_ok=False)
    lock = read(E/'development.json')
    jobs = []
    for batch in ('dev', 'confirm', 'icl'):
        prefix = 'new' if batch == 'confirm' else 'confirm'
        ids = {prefix+str(i)+'_00_h018' for i in range(4)}
        ids.update(k for k in lock['examples'][batch] if k)
        if batch == 'confirm':
            ids.add('new2_01_h018')
        if batch == 'icl':
            ids.update(['confirm1_08_h018', 'confirm3_08_h018'])
        jobs.append((batch, 'AlexNet', 'V11', 'X', sorted(ids)))
    for desc, variant, batch, q in [('AlexNet', 'V11', 'confirm', 'new2_01_h018'),
                                   ('AlexNet', 'V11', 'icl', 'confirm1_08_h018'),
                                   ('NetVLAD', 'V11', 'icl', 'confirm3_08_h018'),
                                   ('NetVLAD', 'V00', 'icl', 'confirm3_08_h018')]:
        for tool in ('X', 'SIFT'):
            if tool == 'SIFT' or desc == 'NetVLAD':
                jobs.append((batch, desc, variant, tool, [q]))
    mapping = []
    for batch, desc, variant, tool, queries in jobs:
        config = old_batch(batch, desc, variant)
        rows = prepare(config, queries, tool, out/'fit_input', lock['parents'][batch], len(mapping))
        for row in rows:
            mapping.append(dict(batch=batch, tag='_'.join([desc, variant, tool]), **row))
        print(batch, desc, variant, tool, len(rows), flush=True)
    save(out/'mapping.json', mapping)

if __name__ == '__main__':
    main()
