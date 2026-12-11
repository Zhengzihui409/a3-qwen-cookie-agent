"""Localize partially occluded stationary trays from measured rim patches and vertical faces."""
from dataclasses import dataclass, replace
import cv2
import numpy as np
from scipy import ndimage

@dataclass
class Rim:
    center: np.ndarray
    rotation: np.ndarray
    residual: float
    faces: int

def hypotheses(top, half):
    cell = .0015
    origin = top.min(0)
    pixels = np.rint((top-origin)/cell).astype(int)+4
    raster = np.zeros(pixels.max(0)+5, dtype=bool)
    raster[tuple(pixels.T)] = True
    labels, _ = ndimage.label(ndimage.binary_dilation(raster, iterations=3))
    indices = labels[tuple(pixels.T)]
    for idx, count in zip(*np.unique(indices, return_counts=True)):
        if count < 55: continue
        pts = top[indices==idx]
        (_, _), dims, angle = cv2.minAreaRect(pts.astype(np.float32))
        if max(dims)<.025 or max(dims)>2*np.linalg.norm(half)+.003: continue
        for yaw in np.deg2rad([angle,angle+90]):
            c,s=np.cos(yaw),np.sin(yaw)
            rot=np.array([[c,-s],[s,c]])
            xy=pts@rot
            lo,hi=xy.min(0),xy.max(0)
            if np.any(hi-lo>2*half+.002): continue
            for x in (lo[0]+half[0],hi[0]-half[0]):
                for y in (lo[1]+half[1],hi[1]-half[1]):
                    yield np.array([x,y])@rot.T,rot

def lip_offset(points, axis, sign, inner, outer):
    """Locate a single exposed lip only when repeated slices measure its full width."""
    normal=points[:,axis]*sign
    in_band=(normal>inner[axis]-.004)&(normal<outer[axis]+.004)
    tangent=points[:,1-axis]
    in_band &= abs(tangent)<inner[1-axis]-.003
    shifts=[]
    for t in np.arange(-inner[1-axis]+.006,inner[1-axis]-.003,.004):
        strip=normal[in_band&(abs(tangent-t)<.002)]
        if len(strip)<5:continue
        lo,hi=strip.min(),strip.max()
        if abs(hi-lo-(outer[axis]-inner[axis]))>.0017:continue
        shifts.append(sign*(.5*(lo+hi)-.5*(inner[axis]+outer[axis])))
    if len(shifts)<5 or np.quantile(shifts,.9)-np.quantile(shifts,.1)>.0016:return None
    return float(np.median(shifts))

def fit(center, rot, rim_points, vertical, inner, outer):
    # Anchor both translations to actual vertical wall planes. Inner and outer faces
    # are known from the physical tray dimensions. Ignore sparse or point-like votes.
    near=np.linalg.norm(vertical-center,axis=1)<np.linalg.norm(outer)+.004
    walls=(vertical[near]-center)@rot
    rough=(rim_points-center)@rot
    rough=rough[(np.abs(rough)<=outer+.003).all(1)]
    shifts=[]; count=0; worst=0.; measured_lip=set()
    for axis in (0,1):
        candidates=[]
        for sign in (-1,1):
            for extent in (inner[axis],outer[axis]):
                residual=walls[:,axis]-sign*extent
                mask=(np.abs(residual)<.0018)&(np.abs(walls[:,1-axis])<outer[1-axis]-.003)
                if mask.sum()<20: continue
                delta=np.median(residual[mask])
                tight=mask&(np.abs(residual-delta)<.00065)
                # Demand a continuously distributed line, not just two distant specks.
                cells=np.unique(np.floor(walls[tight,1-axis]/.0035)).size
                if cells<6 or tight.sum()<18: continue
                candidates.append((delta,cells))
        if not candidates:
            # A grazing view can expose both outer lips while hiding the wall
            # faces normal to this axis. Require the measured full outer span.
            if len(rough)<100:return None
            lo,hi=rough[:,axis].min(),rough[:,axis].max()
            spans=abs(hi-lo-2*outer[axis])<=.0013 and all(
                len(np.unique(np.floor(rough[abs(rough[:,axis]-edge)<.001,1-axis]/.003)))>=5 for edge in (lo,hi))
            if spans:
                shifts.append(.5*(lo+hi))
                continue
            offsets=[v for sign in (-1,1) if (v:=lip_offset(rough,axis,sign,inner,outer)) is not None]
            if not offsets or np.ptp(offsets)>.0015:return None
            shifts.append(np.mean(offsets));measured_lip.add(axis)
            continue
        offsets=np.array([d for d,_ in candidates])
        if np.ptp(offsets)>.0015:return None
        shifts.append(np.average(offsets,weights=[n for _,n in candidates]))
        count+=len(candidates)
        worst=max(worst,np.ptp(offsets))
    if not count:return None
    center=center+rot@np.asarray(shifts)
    xy=(rim_points-center)@rot
    # A single candidate must explain the measured outer span along both axes.
    local=xy[(np.abs(xy)<=outer+.0025).all(1)]
    if len(local)<100:return None
    edge_errors=np.abs(np.stack([local.min(0)+outer,local.max(0)-outer]))
    residuals=[]
    for axis in (0,1):
        err=edge_errors[:,axis]
        if err.max()>.0026:
            if axis not in measured_lip or err.min()>.0015:return None
            residuals.append(err.min())
        else:residuals.append(err.max())
    # Confirm substantial measured top surfaces in strips on three different sides.
    sides=0
    for axis in (0,1):
        for sign in (-1,1):
            normal=local[:,axis]*sign
            strip=(normal>=inner[axis]+.0007)&(normal<=outer[axis]+.001)&(abs(local[:,1-axis])<outer[1-axis]-.001)
            sides+=np.unique(np.floor(local[strip,1-axis]/.003)).size>=6
    if sides<3:return None
    inside=(abs(local)<inner-.002).all(1)
    if inside.mean()>.045:return None
    return Rim(center,rot,max(worst,max(residuals)),int(count))

def locate(xyz, rgb, source, rim_z, inner, wall):
    inner=np.asarray(inner)
    outer=inner+2*wall
    near=(np.abs(xyz[:,:2]-source[:2])<.9).all(1)
    neutral=(rgb.min(1)>40)&(np.ptp(rgb.astype(np.int16),axis=1)<40)
    ok=near&neutral
    top=xyz[ok&(abs(xyz[:,2]-rim_z)<.00065),:2].astype(float)
    vertical=xyz[ok&(xyz[:,2]>rim_z-.017)&(xyz[:,2]<rim_z-.0015),:2].astype(float)
    if len(top)<100 or len(vertical)<40:return []
    fits=[]
    for center,rot in hypotheses(top,outer):
        if np.linalg.norm(center-source[:2])<.08:continue
        r=fit(center,rot,top,vertical,inner,outer)
        if r is not None:fits.append(r)
    result=[]
    for r in sorted(fits,key=lambda r:r.residual):
        if any(np.linalg.norm(r.center-other.center)<.025 for other in result):continue
        result.append(r)
    return result

def estimates(packet,spec,base):
    from a3_batch_skills.rgbd import unproject
    clouds=[];colors=[]
    rim=base.target_box.rim_z
    for frame in packet.rgbd.frames:
        xyz=unproject(frame)
        mask=(xyz[:,:,2]>rim-.018)&(xyz[:,:,2]<rim+.0007)
        clouds.append(xyz[mask]);colors.append(frame.rgb[mask])
    fits=locate(np.vstack(clouds),np.vstack(colors),base.source_box.position,rim,
                spec["target_inner_half_size"],spec["wall_thickness_m"])
    result=[]
    for f in fits:
        rot=np.eye(3);rot[:2,:2]=f.rotation
        pos=np.r_[f.center,rim-spec["wall_height_m"]]
        result.append(replace(base.target_box,position=pos,rotation=rot,extent_error_m=f.residual))
    return result
