"""Check a COLMAP-undistorted Truck grid against the original SIMPLE_RADIAL pixel support."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import pycolmap as pc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sfm',type=Path)
    parser.add_argument('prepared',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--width',type=int,default=640)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    raw=next(iter(pc.Reconstruction(args.sfm/'shared').cameras.values()))
    pin=next(iter(pc.Reconstruction(args.sfm/'colmap_undistorted/sparse').cameras.values()))
    if raw.model_name!='SIMPLE_RADIAL' or pin.model_name!='PINHOLE':
        raise ValueError('This check expects a one-to-one SIMPLE_RADIAL/PINHOLE camera pair')
    f,cx,cy,k=raw.params;fx,fy,u0,v0=pin.params
    # Pixel centres in COLMAP are (col + .5, row + .5).
    x,y=np.meshgrid((np.arange(pin.width)+.5-u0)/fx,(np.arange(pin.height)+.5-v0)/fy)
    radial=1+k*(x*x+y*y)
    u,v=f*x*radial+cx,f*y*radial+cy
    physical=(u>=0)&(u<raw.width)&(v>=0)&(v<raw.height)
    support=(u>=.5)&(u<=raw.width-.5)&(v>=.5)&(v<=raw.height-.5)
    cut=np.s_[::19,::17]
    xy1=np.stack((x[cut],y[cut],np.ones_like(x[cut])),axis=-1).reshape(-1,3)
    native_xy=raw.img_from_cam(xy1)
    analytic_error=float(np.abs(native_xy-np.c_[u[cut].ravel(),v[cut].ravel()]).max())
    if analytic_error>1e-9:raise ValueError('Analytic radial distortion disagrees with pycolmap')
    man=json.loads((args.prepared/'manifest.json').read_text())
    edge=np.zeros((pin.height,pin.width),bool);edge[[0,-1],:]=True;edge[:,[0,-1]]=True
    black_counts=[];dark_counts=[];all_black=np.ones(int(edge.sum()),bool);all_dark=all_black.copy()
    for row in man['frames']:
        image=cv2.imread(str((args.prepared/row['path']).resolve()))
        if image is None or image.shape[:2]!=support.shape:raise ValueError(row['frame_id'])
        b=image[edge].max(axis=1)
        black=b==0;dark=b<=3
        black_counts.append(int(black.sum()));dark_counts.append(int(dark.sum()))
        all_black &= black; all_dark &= dark
    h=round(pin.height*args.width/pin.width)
    resized=cv2.resize(support.astype('f4'),(args.width,h),interpolation=cv2.INTER_AREA)>=1-1e-6
    good_centers=cv2.erode(resized.astype('u1'),np.ones((11,11),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    result=dict(raw_model=raw.model_name,raw_size=[raw.width,raw.height],raw_params=raw.params.tolist(),
        undistorted_model=pin.model_name,undistorted_size=[pin.width,pin.height],undistorted_params=pin.params.tolist(),
        raw_colmap_center_xy_min=[float(u.min()),float(v.min())],raw_colmap_center_xy_max=[float(u.max()),float(v.max())],
        raw_colmap_centers_available=[.5,.5,raw.width-.5,raw.height-.5],
        output_pixels=support.size,on_sensor_pixels=int(physical.sum()),full_bilinear_support_pixels=int(support.sum()),
        full_bilinear_support_fraction=float(support.mean()),sampled_pycolmap_projection_max_diff_px=analytic_error,
        scanned_images=len(man['frames']),border_positions_per_image=int(edge.sum()),
        black_border_observations=int(sum(black_counts)),dark_at_most3_border_observations=int(sum(dark_counts)),
        scanned_border_observations=int(edge.sum())*len(man['frames']),persistently_black_border_positions=int(all_black.sum()),
        persistently_dark_at_most3_border_positions=int(all_dark.sum()),evaluation_resolution=[args.width,h],
        eval_valid_area_pixels=int(resized.sum()),eval_total_area_pixels=resized.size,
        valid_ssim_centers=int(good_centers.sum()),ssim_full_canvas_centers=(args.width-10)*(h-10))
    if not support.all():
        cv2.imwrite(str(args.out/'bilinear_support.png'),support.astype('u1')*255)
    (args.out/'undistortion_domain.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
