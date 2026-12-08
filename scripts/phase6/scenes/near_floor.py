"""Audit the lowest 20 cm from original posed rays, keeping XY in 10 cm cells.

Two passes distinguish repeated surface endpoints from observations before a
return. Ray distances are in physical metres; z bins are relative to the fitted
floor. The finite near-floor interval avoids carving a whole building again.
"""
from numba import njit
import numpy as np


@njit
def floor_evidence(origins, endpoints, packets, offset, plane, shape, voxel):
    nx, ny = shape
    z_min = -0.05
    dz = 0.025
    nz = 10
    hits = np.zeros((nx, ny, nz), dtype=np.uint16)
    free = np.zeros_like(hits)
    last = np.full((nx, ny, nz), -1, dtype=np.int32)
    # In original packet order. Distinct-packet evidence is counted once.
    for n in range(len(packets)):
        p = endpoints[n]
        i = int(np.floor((p[0] - offset[0]) / voxel))
        j = int(np.floor((p[1] - offset[1]) / voxel))
        k = int(np.floor((p[2] - p[0]*plane[0] - p[1]*plane[1] - plane[2] - z_min) / dz))
        if 0 <= i < nx and 0 <= j < ny and 0 <= k < nz and last[i,j,k] != packets[n]:
            hits[i,j,k] += 1
            last[i,j,k] = packets[n]
    last[:] = -1
    for n in range(len(packets)):
        origin = origins[n]
        ray = endpoints[n] - origin
        length = np.sqrt(np.sum(ray*ray))
        if length <= 0.55:
            continue
        h = origin[2] - origin[0]*plane[0] - origin[1]*plane[1] - plane[2]
        dh = ray[2] - ray[0]*plane[0] - ray[1]*plane[1]
        t0, t1 = .50 / length, 1. - .05 / length
        if abs(dh) > 1e-12:
            low, high = (z_min-h)/dh, (z_min+nz*dz-h)/dh
            t0, t1 = max(t0,min(low,high)), min(t1,max(low,high))
        elif not z_min <= h < z_min+nz*dz:
            continue
        if t0 >= t1:
            continue
        # Dense finite sampling can miss a grazing free cell. It never turns a
        # cell free without an observed ray. Stop before a confirmed endpoint.
        count = max(1,int(np.ceil((t1-t0)*length/.0125)))
        for m in range(count):
            t = t0 + (m+0.5)*(t1-t0)/count
            i = int(np.floor((origin[0]+t*ray[0]-offset[0])/voxel))
            j = int(np.floor((origin[1]+t*ray[1]-offset[1])/voxel))
            k = int(np.floor((h+t*dh-z_min)/dz))
            if 0 <= i < nx and 0 <= j < ny and 0 <= k < nz:
                if hits[i,j,k] >= 2:
                    break
                if hits[i,j,k] == 0 and last[i,j,k] != packets[n]:
                    free[i,j,k] += 1
                    last[i,j,k] = packets[n]
    return hits, free


def refine(recording, grid):
    packet = recording['packet_index']
    if np.any(np.diff(packet.astype('int64')) < 0):
        raise ValueError('distinct packet counter requires monotone packets')
    shift = grid['T_world_from_level'][:3,3]
    return floor_evidence(recording['origins']+shift, recording['endpoints']+shift, packet,
                          grid['grid_origin_m'], grid['floor_plane'],
                          grid['state_2d'].shape, float(grid['resolution_m']))
