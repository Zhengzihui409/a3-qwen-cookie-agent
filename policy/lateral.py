"""Measure transverse group center from visible top-surface edges, without slot centers as outputs."""
import numpy as np
from dataclasses import replace
from scipy import ndimage
from a3_batch_skills.rgbd import unproject
from a3_batch_skills.rgbd_localization import LocalizationFailure
from a3_batch_skills.visual_goals import floor_visibility,rectangle_samples

def top_edge_center(views,box,spec,goal):
    half=np.asarray(spec['cookie_half_size'])
    width=2*half[0]
    # The existing visible five defines a search association and longitudinal bands.
    local=(goal.source_positions-box.position)@box.rotation
    x_hint=float(np.median(local[:,0]))
    step=.0008
    bins=np.arange(-box.inner_half_size[0],box.inner_half_size[0]+step,step)
    supports=[]
    for camera,frame in enumerate(views.frames):
        points=(unproject(frame)-box.position)@box.rotation
        rgb=frame.rgb.astype(float)
        colored=(np.ptp(rgb,axis=2)>40)&(np.max(rgb,axis=2)>45)
        top=spec['source_floor_top_offset_m']+2*half[2]
        mask=colored & (abs(points[:,:,2]-top)<.002)
        xy=points[mask,:2]
        for slab,y in enumerate(local[:,1]):
            xs=xy[np.abs(xy[:,1]-y)<.70*half[1],0]
            if len(xs)<24:
                continue
            counts=np.histogram(xs,bins)[0]
            supported=ndimage.binary_closing(counts>=2,structure=np.ones(3))
            hits=[]
            for part in ndimage.find_objects(ndimage.label(supported)[0]):
                if part is None:
                    continue
                lo,hi=bins[part[0].start],bins[part[0].stop]
                if hi-lo<.87*width or hi-lo>1.09*width:
                    continue
                members=xs[(xs>=lo)&(xs<hi)]
                if len(members)<24:
                    continue
                edge0,edge1=np.quantile(members,[.01,.99])
                center=(edge0+edge1)/2
                if (abs(center-x_hint)<=.30*width and .90*width<=edge1-edge0<=1.05*width):
                    hits.append((center,edge1-edge0))
            if len(hits)==1:
                x,span=hits[0]
                supports.append(dict(camera=camera,slab=slab,x=float(x),span=float(span)))
    if len({s['slab'] for s in supports})<3:
        return dict(valid=False,reason='insufficient_separate_width_supported_top_faces',supports=supports)
    values=np.array([s['x'] for s in supports])
    if np.ptp(values)>.003:
        return dict(valid=False,reason='lateral_edges_disagree',supports=supports)
    # Each slab gets one vote regardless of the number of views that see it.
    x=float(np.median([np.median([s['x'] for s in supports if s['slab']==i])
                       for i in sorted({s['slab'] for s in supports})]))
    pick=goal.source_positions[[0,-1]].mean(axis=0) + (x-x_hint)*box.rotation[:,0]
    return dict(valid=True,center_m=pick,lateral_correction_m=x-x_hint,supports=supports)

def apply_measurement(packet,scene,spec,goal,measurement):
    if not measurement['valid']:
        raise LocalizationFailure('Transverse cookie edges unresolved: '+measurement['reason'])
    xyz=goal.source_positions+measurement['lateral_correction_m']*goal.source_rotation[:,0]
    local=(xyz-scene.source_box.position)@scene.source_box.rotation
    cx=float(local[:,0].mean())
    lo=np.array([cx-.018,-scene.source_box.inner_half_size[1]+.001])
    hi=np.array([cx+.018,local[:,1].min()-goal.half_size[1]-.0007])
    if hi[1]<=lo[1]:
        raise LocalizationFailure('No measured approach ahead of the edge-corrected group')
    clear=floor_visibility(packet.rgbd,scene.source_box,rectangle_samples(lo,hi),spec['source_floor_top_offset_m'])
    if clear<.9:
        raise LocalizationFailure('Approach to the edge-corrected group is not visibly clear')
    return replace(goal,source_positions=xyz,source_clear_fraction=clear)
