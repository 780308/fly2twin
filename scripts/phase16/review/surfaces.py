"""Independent raw input support and TSDF atlas attribution on the locked old G-good/T-bad surface samples."""
from collections import Counter
import cv2
import numpy as np
import open3d as o3d
from .common import K, OLD, R, publish, read, rows, z
from .selection import ICL, Q, SEL, SRC, table


def raw_votes(xyz, source, frame_ids):
    votes={}
    for name in sorted(frame_ids):
        row=source[name]
        pose=np.asarray(row['c2w'])
        cam=(xyz-pose[:3,3])@pose[:3,:3]
        zs=cam[:,2]
        keep=np.flatnonzero((zs>=.5)&(zs<=6))
        uv=cam[keep,:2]*420/zs[keep,None]+[319.5,239.5]
        i=((uv>=[-.5,-.5])&(uv<[639.5,479.5])).all(axis=1)
        keep=keep[i]
        u,v=np.rint(uv[i]).astype(int).T
        raw=cv2.imread(str(SRC/row['depth']),cv2.IMREAD_UNCHANGED)
        d=raw[v,u].astype(float)/5000.
        out=np.zeros(len(xyz),bool)
        out[keep]=(d>=.5)&(d<=6)&(abs(d-zs[keep])<=.05)
        votes[name]=out
    return votes


def main():
    src=rows(SRC/'manifest.json')
    query=rows(ICL/'lists/dev_low.json')
    xyz,rays,keys,depths=[],[],[],[]
    old=OLD.parent/'icl/build_001'
    previous_available=previous_reverse=0
    with np.load(R/'icl/support_002/trace/cohort.npz',allow_pickle=False) as cache:
        for q,cam in query.items():
            gt=z(Q,q)
            refs=[z(old/'observe'/g/'dev',q)[6::12,6::12] for g in ('G36','T36')]
            gt=gt[6::12,6::12]
            valid=(gt>0)&np.isfinite(gt)
            good=[(v>0)&(abs(v-gt)<=.2) for v in refs]
            previous_available+=int(valid.sum())
            previous_reverse+=int((valid&good[1]&~good[0]).sum())
            mask=valid&good[0]&~good[1]
            iy,ix=np.nonzero(mask)
            v,u=iy*12+6,ix*12+6
            pose=np.asarray(cam['c2w'])
            geom=np.c_[u,v,np.ones(len(u))]@np.linalg.inv(K).T@pose[:3,:3].T
            dirs=np.c_[(u.astype('f4')-319.5)/420.,(v.astype('f4')-239.5)/420.,np.ones(len(u),'f4')]@pose[:3,:3].astype('f4').T
            points=pose[:3,3]+geom*gt[mask,None]
            xyz.extend(points)
            rays.extend(np.c_[pose[:3,3].astype('f4')+.05*dirs,dirs])
            keys.extend([q]*len(points))
            depths.extend(gt[mask])
        xyz,rays=np.asarray(xyz),np.asarray(rays,dtype='f4')
        assert previous_available==84632 and previous_reverse==216 and len(xyz)==19643
        assert np.array_equal(cache['query_id'],keys) and np.allclose(cache['xyz'],xyz,atol=1e-12,rtol=0)
        groups=sorted(k[:-8] for k in cache.files if k.endswith('_support') and not k.endswith(('_low_support','_replacement_support')))
        assert len(groups)==7,(len(groups),groups)
        members={}
        locations={}
        for group in groups:
            root=old if group=='G36' else R/'icl/build_001'
            members[group]=list(rows(root/'inputs'/group/'manifest.json'))
            locations[group]=root
        witness=table(SEL/'local_surface_witnesses.csv')
        points=np.stack([np.array([float(r['original_q_'+a]) for a in 'xyz']) for r in witness])
        votes=raw_votes(np.concatenate([xyz,points]),src,set().union(*map(set,members.values())))
        accepted={}
        for group in groups:
            names=members[group]
            valid_count=sum(votes[k].astype('u2') for k in names)
            low_count=sum(votes[k].astype('u2') for k in names if k.endswith('h018'))
            n=len(xyz)
            assert np.array_equal(valid_count[:n],cache[group+'_support'])
            assert np.array_equal(low_count[:n],cache[group+'_low_support'])
            for i,row in enumerate(witness):
                if row['group']==group:
                    assert valid_count[n+i]==int(row['measured_support']) and low_count[n+i]==int(row['measured_support_low'])
            model=locations[group]/'build'/group
            mesh=o3d.io.read_triangle_mesh(str(model/'survey/registered_rgbd_tsdf.ply'))
            scene=o3d.t.geometry.RaycastingScene(nthreads=4)
            scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
            hits=scene.cast_rays(o3d.core.Tensor(rays),nthreads=4)
            ids=hits['primitive_ids'].numpy()
            d=hits['t_hit'].numpy()+.05
            ok=(d>=.05)&(d<=10)&(abs(d-depths)<=.2)
            assert np.array_equal(ok,cache[group+'_q20'])
            with np.load(model/'layout/layout.npz',allow_pickle=False) as layout:
                assert np.array_equal(layout['faces'],np.asarray(mesh.triangles))
                labels=layout['labels'][ids[ok]]
                frame=layout['selected']
            names=np.asarray(names)
            assignments=np.full(len(xyz),'',dtype='U16')
            assignments[np.flatnonzero(ok)[labels>=0]]=names[frame[labels[labels>=0]]]
            assert np.array_equal(assignments,cache[group+'_source'])
            baseline=cache['T36_support']==0
            recovered=baseline & (valid_count[:n]>0)
            accepted[group]=dict(old_zero_with_new_support=int(recovered.sum()),also_q20=int((recovered&ok).sum()),
                                 also_assigned=int((recovered&ok&(assignments!='')).sum()))
        publish('icl_surfaces',dict(previous_valid=previous_available,previous_reverse=previous_reverse,
                   samples=len(xyz),old_zero_support=int((cache['T36_support']==0).sum()),
                   groups=accepted,checked_local_examples=sum(r['group'] in groups for r in witness)))


if __name__=='__main__':
    cv2.setNumThreads(1)
    main()
