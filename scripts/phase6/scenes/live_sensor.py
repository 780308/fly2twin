"""A short-range, body-mounted ray fan and a local known-space replan in CPU PhysX."""
import csv
import heapq
import json
import math
from pathlib import Path

import carb
import numpy as np


def vec(values):
    return carb.Float3(*(float(x) for x in values))


def rotate(q, v):
    # USD tensor quaternions use xyzw. Apply the full base attitude to sensor rays.
    qv=np.asarray(q[:3]); v=np.asarray(v)
    return v+2*np.cross(qv,np.cross(qv,v)+q[3]*v)


def search(guard, start, goal, reserve=.012):
    spacing=.05
    origin=np.asarray(start)
    target=tuple(np.round((goal-origin)/spacing).astype(int))
    # Bound the online search to the local patch and never expand into unknown cells.
    lo=np.minimum([0,0],target)-18; hi=np.maximum([0,0],target)+18
    def xy(node):
        return origin+spacing*np.array(node)
    def valid(a,b):
        return guard.clearance(a,b)>=guard.margin+reserve
    if not valid(start,start) or not valid(goal,goal): return []
    def heuristic(node): return abs(node[0]-target[0])+abs(node[1]-target[1])
    frontier=[(heuristic((0,0)),0,(0,0))]; best={(0,0):0}; parent={}
    while frontier:
        _,cost,node=heapq.heappop(frontier)
        if cost!=best[node]: continue
        if node==target:
            points=[goal,xy(node)]
            while node!=(0,0):
                node=parent[node];points.append(xy(node))
            points.reverse()
            path=[points[0]]; a=0
            while a<len(points)-1:
                for b in range(len(points)-1,a,-1):
                    if valid(points[a],points[b]):
                        if np.linalg.norm(points[b]-path[-1])>.001:
                            path.append(points[b])
                        a=b
                        break
                else: return []
            return np.asarray(path).tolist()
        for di,dj in [(0,1),(1,0),(-1,0),(0,-1)]:
            nxt=(node[0]+di,node[1]+dj)
            if (nxt[0]<lo[0] or nxt[0]>hi[0] or nxt[1]<lo[1] or nxt[1]>hi[1] or
                cost+1>=best.get(nxt,math.inf) or not valid(xy(node),xy(nxt))):
                continue
            best[nxt]=cost+1;parent[nxt]=node
            heapq.heappush(frontier,(cost+1+heuristic(nxt),cost+1,nxt))
    return []


class Monitor:
    def __init__(self,case,guard,query,output):
        self.guard=guard;self.query=query
        self.cfg=case['sensor_config'];self.goal=np.asarray(case['waypoints_xy_m'][-1])
        self.initial=guard.state.copy()
        self.out=Path(output);self.out.mkdir(parents=True,exist_ok=True)
        self.log=self.out/'scan_rays.csv'
        with self.log.open('w',newline='') as stream:
            csv.writer(stream).writerow(['tick','t_s','beam_deg','range_m','world_x_m','world_y_m','world_z_m','collider','initial_map_state'])
        self.phase='tracking';self.first=None;self.stopped=0;self.n_scans=0
        self.scan_tick=None; self.last_hits=[]
        self.events=[];self.observed=set()
        self.plane=np.asarray(self.cfg['floor_plane_z'])
        self.report()

    def report(self):
        (self.out/'live_events.json').write_text(json.dumps(dict(config=self.cfg,scans=self.n_scans,
            phase=self.phase,events=self.events),indent=2)+'\n')

    def scan(self,state,tick,dt):
        pose=state['pose']
        position=pose[:3]+rotate(pose[3:],self.cfg['translation_from_base_m'])
        rows=[];anomaly=[];self.n_scans+=1
        for angle in np.linspace(-60,60,61):
            r=math.radians(angle)
            direction=rotate(pose[3:], [math.cos(r),math.sin(r),0.])
            hit=self.query.raycast_closest(vec(position),vec(direction),self.cfg['range_m'],True)
            if not hit['hit']:
                rows.append((tick,tick*dt,angle,None,None,None,None,'',None));continue
            p=np.asarray(tuple(hit['position']),dtype=float)
            ij=np.floor((p[:2]-self.guard.origin)/self.guard.cell).astype(int)
            inside=np.all(ij>=0) and np.all(ij<self.guard.shape)
            code=int(self.initial[tuple(ij)]) if inside else -1
            d=float(hit['distance']); collider=str(hit.get('collision',hit.get('rigidBody','')))
            rows.append((tick,tick*dt,angle,d,*p,collider,code))
            h=p[2]-(self.plane[:2]@p[:2]+self.plane[2])
            # Detector uses positions, range and prior known free space. Collider labels are logged only.
            if code==0 and .025<=h<=.20 and .025<d<=self.cfg['alert_range_m']:
                anomaly.append((tuple(int(i) for i in ij),d))
        with self.log.open('a',newline='') as stream: csv.writer(stream).writerows(rows)
        return anomaly

    def sample(self,state,tick,dt):
        """Uniform timestamped acquisitions, including turns, rest and braking."""
        stride=max(1,round(1/(self.cfg['frequency_hz']*dt)))
        if tick%stride==0 and tick!=self.scan_tick:
            self.last_hits=self.scan(state,tick,dt); self.scan_tick=tick
            self.report()
        return self.last_hits if tick==self.scan_tick else []

    def observe(self,state,tick,dt,goal_xy):
        stride=max(1,round(1/(self.cfg['frequency_hz']*dt)))
        if tick%stride==0:
            hits=self.sample(state,tick,dt)
            if self.phase in ('tracking','braking') and len(hits)>=2:
                self.observed.update(ij for ij,_ in hits)
                if self.phase=='tracking':
                    self.phase='braking';self.first=state['pose'][:2].copy()
                    self.events.append(dict(event='first_detection',tick=int(tick),t_s=tick*dt,
                        xy_m=self.first.tolist(),range_m=min(d for _,d in hits),n_beams=len(hits),
                        speed_m_s=float(np.linalg.norm(state['velocity'][:2]))))
                self.report()
        if self.phase=='braking':
            if np.linalg.norm(state['velocity'][:2])<.02:
                self.stopped+=1
            else:
                self.stopped=0
            if self.stopped<math.ceil(.5/dt):
                return {'stop':True}
            # Conservative one-neighbour buffer for unobserved back face and discretized returns.
            # Prior free cells may become blocked. No unknown or occupied cell is cleared.
            added=[]
            for i,j in sorted(self.observed):
                for a in range(max(i-1,0),min(i+2,self.guard.shape[0])):
                    for b in range(max(j-1,0),min(j+2,self.guard.shape[1])):
                        if self.guard.state[a,b]==0:
                            self.guard.state[a,b]=1; added.append([a,b])
            pos=state['pose'][:2].copy()
            path=search(self.guard,pos,self.goal)
            self.events.append(dict(event='stopped_replan',tick=int(tick),t_s=tick*dt,xy_m=pos.tolist(),
                  stop_distance_m=float(np.linalg.norm(pos-self.first)),added_cells=added,
                  measured_hit_cells=[list(p) for p in sorted(self.observed)],waypoints_xy_m=path))
            self.phase='replanned' if path else 'stopped_disconnected';self.report()
            if path: return {'waypoints_xy_m':path}
        if self.phase=='stopped_disconnected': return {'stop':True}
        if tick%stride==0:self.report()
        return None


def make_sensor(case,guard,query,output):
    return Monitor(case,guard,query,output)
