"""Count the carried slabs from airborne RGB-D before computing a placement."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from a3_continuability.batch_vision import CookieEstimate, LocalizationError, colored_cookie_points, _components
from a3_continuability.held_batch_vision import CANONICAL, fit_airborne_cookie


def ridge_clouds(points,count):
    middle=points[np.abs(points[:,0])<.018]
    if len(middle)<50:raise LocalizationError("Airborne top surface occluded")
    step=.0003
    lo,hi=np.quantile(middle[:,1],[.005,.995])
    edges=np.arange(lo-.001,hi+.001+step,step)
    profile=np.full(len(edges)-1,np.nan)
    for i in range(len(profile)):
        z=middle[(middle[:,1]>=edges[i])&(middle[:,1]<edges[i+1]),2]
        if len(z)>=3:profile[i]=np.quantile(z,.85)
    valid=np.isfinite(profile)
    if valid.sum()<max(9,4*count):raise LocalizationError("Insufficient measured ridge coverage")
    smooth=gaussian_filter1d(np.interp(np.arange(len(profile)),np.flatnonzero(valid),profile[valid]),.7)
    peaks,_=find_peaks(smooth,distance=int(.0045/step),prominence=.00065)
    peaks=peaks[valid[peaks]]
    centers=edges[peaks]+step/2
    if len(centers)!=count or np.any(np.diff(centers)>.012):
        raise LocalizationError(f"Requested {count} slabs; observed {len(centers)} ridges")
    bounds=np.r_[-np.inf,(centers[:-1]+centers[1:])/2,np.inf]
    return [points[(points[:,1]>=a)&(points[:,1]<b)] for a,b in zip(bounds,bounds[1:])]


def hue_clouds(points,hsv,half):
    result=[]
    for bright in (False,True):
        p=points[(hsv[:,0]>=19)==bright]
        if not len(p):continue
        _,inv=np.unique(np.floor(p[:,1:]/.0005).astype(int),axis=0,return_inverse=True)
        yz=np.zeros((inv.max()+1,2))
        np.add.at(yz,inv,p[:,1:])
        yz/=np.bincount(inv)[:,None]
        for group in _components(yz,.0018):
            patch=p[np.isin(inv,group)]
            if len(patch)>=25 and np.ptp(patch[:,0])>=half[0]*1.2:
                result.append(patch)
    return result


def fit_batch(frames,pos,rot,pad,half,floor,count,source_rotation=None):
    if not 1<=count<=10:raise ValueError("Expected a batch size between one and ten")
    origin=pos+rot@pad;basis=rot@CANONICAL.T
    points,hsv=colored_cookie_points(frames,lower=np.maximum(origin-[.075,.075,.065],[-np.inf,-np.inf,floor+.035]),
        upper=origin+[.075,.075,.065])
    if len(points)<40:raise LocalizationError("No supported airborne batch")
    def fit(clouds,basis):
        if len(clouds)!=count:raise LocalizationError(f"Expected {count} slabs; observed {len(clouds)}")
        estimates=[]
        for cloud in clouds:
            e=fit_airborne_cookie(cloud,half)
            estimates.append(CookieEstimate(origin+basis@e.position,basis@e.rotation,e.fit_error_m,e.points))
        estimates.sort(key=lambda e:float(e.position@basis[:,1]))
        gaps=np.diff(np.asarray([e.position for e in estimates])@basis[:,1])
        if np.any((gaps<.003)|(gaps>.012)):raise LocalizationError("Airborne group is not contiguous")
        return estimates
    bases=[basis]
    if source_rotation is not None:
        from scipy.spatial.transform import Rotation
        delta=Rotation.from_matrix(basis.T@source_rotation)
        bases.extend((basis@Rotation.from_rotvec(delta.as_rotvec()*.5).as_matrix(),source_rotation))
    last_error=None
    for candidate in bases:
        local=(points-origin)@candidate
        keep=(abs(local[:,0])<.036)&(abs(local[:,1])<.055)&(abs(local[:,2])<.045)
        local=local[keep]
        try:return fit(hue_clouds(local,hsv[keep],half),candidate)
        except LocalizationError:
            try:return fit(ridge_clouds(local,count),candidate)
            except LocalizationError as exc:last_error=exc
    raise last_error


def placement_pose(estimates,tool_position,tool_rotation,box_rotation,center_world):
    if not 1<=len(estimates)<=10:raise LocalizationError("Unsupported held count")
    center=np.mean([e.position for e in estimates],axis=0)
    u,_,vh=np.linalg.svd(np.mean([e.rotation for e in estimates],axis=0))
    mean_rotation=u@np.diag([1,1,np.linalg.det(u@vh)])@vh
    r=np.asarray(box_rotation)@(tool_rotation.T@mean_rotation).T
    return center_world-r@(tool_rotation.T@(center-tool_position)),r
