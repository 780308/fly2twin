"""Independent feature extraction on unnamed uint8 RGB pairs delivered on stdin."""
import sys

import cv2
import numpy as np


def sift(image_a, image_b, detector):
    keys, desc = [], []
    for im in [image_a, image_b]:
        k, d = detector.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), None)
        keys.append(np.asarray([v.pt for v in k]).reshape(-1,2))
        desc.append(d)
    if any(d is None or len(d)<2 for d in desc):
        return np.empty((0,5))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    candidate = []
    for x, y in [(0,1),(1,0)]:
        pairs = matcher.knnMatch(desc[x], desc[y], k=2)
        candidate.append({u.queryIdx:u.trainIdx for u,v in pairs if u.distance < .75*v.distance})
    valid = [(a,b) for a,b in candidate[0].items() if candidate[1].get(b)==a]
    if not valid:
        return np.empty((0,5))
    a,b=np.asarray(valid).T
    return np.column_stack([keys[0][a],keys[1][b],-np.linalg.norm(desc[0][a]-desc[1][b],axis=-1)])


def main():
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    kind = sys.argv[1]
    rgbs = np.load(sys.stdin.buffer,allow_pickle=False)
    assert not sys.stdin.buffer.read(1) and rgbs.dtype==np.uint8 and rgbs.shape[1:] == (2,480,640,3)
    if kind=='X':
        import torch
        from kornia.feature import LoFTR
        torch.manual_seed(13)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        model=LoFTR(pretrained=None)
        model.load_state_dict(torch.load('/model/indoor.ckpt',map_location='cpu',weights_only=True)['state_dict'])
        model.cuda().eval()
    else:
        detector=cv2.SIFT_create(nfeatures=2048)
    results=[]
    for a,b in rgbs:
        if kind=='X':
            import torch
            pair={name:torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))[None,None].cuda().float()/255
                  for name,im in [('image0',a),('image1',b)]}
            with torch.inference_mode():
                m=model(pair)
                pts=np.column_stack([m[key].cpu().numpy() for key in ['keypoints0','keypoints1','confidence']])
        else:
            pts=sift(a,b,detector)
        results.append(pts)
    np.save(sys.stdout.buffer,np.concatenate(results),allow_pickle=False)
    np.save(sys.stdout.buffer,np.asarray([len(r) for r in results]),allow_pickle=False)


if __name__=='__main__':
    main()
