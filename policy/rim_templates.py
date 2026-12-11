"""Match individually supported box sides in a metric map, including partially occluded boxes."""
import cv2
import numpy as np
from a3_batch_skills.rgbd import unproject
from a3_batch_skills.rgbd_localization import BoxEstimate

def fit_supported_sides(packet,spec,scene):
    half=np.asarray(spec['target_inner_half_size'])+spec['wall_thickness_m']
    cell=.0015
    points=[]
    for frame in packet.rgbd.frames:
        xyz=unproject(frame);rgb=frame.rgb.astype(float)
        mask=(abs(xyz[:,:,2]-scene.target_box.rim_z)<.00075)&(rgb.min(2)>40)&(np.ptp(rgb,axis=2)<40)
        pp=xyz[mask,:2]
        points.append(pp[np.max(abs(pp-scene.source_box.position[:2]),axis=1)<.9])
    cloud=np.vstack(points)
    if len(cloud)<150:return []
    radius=int(np.ceil(np.linalg.norm(half)/cell))+3
    offset=cloud.min(0)-cell*(radius+3)
    xy=np.rint((cloud-offset)/cell).astype(int)
    w,h=xy.max(0)+radius+5
    occupied=np.zeros((h,w),np.uint8);occupied[xy[:,1],xy[:,0]]=1
    dist=cv2.distanceTransform(1-occupied,cv2.DIST_L2,3)
    support=np.maximum(1.-dist/2.2,0.).astype('float32')
    points=[]
    for k in range(4):
        axis=k//2
        v=np.zeros((41,2));v[:,axis]=(2*(k%2)-1)*half[axis]
        v[:,1-axis]=np.linspace(-.92,.92,41)*half[1-axis]
        points.append(v)
    sides=np.array(points)
    hits=[]
    for deg in range(-90,90,3):
        theta=np.deg2rad(deg);c,s=np.cos(theta),np.sin(theta)
        R=np.array([[c,-s],[s,c]])
        rel=np.rint((sides@R.T)/cell).astype(int)
        kernel=np.zeros((2*radius+1,2*radius+1),'float32')
        np.add.at(kernel,(radius+rel[:,:,1],radius+rel[:,:,0]),1./rel.shape[0]/rel.shape[1])
        response=cv2.filter2D(support,-1,kernel,borderType=cv2.BORDER_CONSTANT)
        peak=response==cv2.dilate(response,np.ones((7,7),np.uint8))
        for y,x in zip(*np.where(peak&(response>=.64))):
            if x<radius or y<radius or x+radius>=w or y+radius>=h:continue
            center=np.array([x,y])*cell+offset
            if np.linalg.norm(center-scene.source_box.position[:2])<.08:continue
            confidence=np.mean(dist[y+rel[:,:,1],x+rel[:,:,0]]<=1.9,axis=1)
            if np.sum(confidence>=.66)<3 or confidence.mean()<.72:continue
            hits.append((float(response[y,x]),center,R,int(np.sum(confidence>=.66))))
    fits=[]
    for score,center,R,edges in sorted(hits,key=lambda v:-v[0]):
        if any(np.linalg.norm(center-b.position[:2])<.04 for b in fits):continue
        rot=np.eye(3);rot[:2,:2]=R
        xyz=np.r_[center,scene.target_box.rim_z-spec['wall_height_m']]
        fits.append(BoxEstimate(xyz,rot,np.asarray(spec['target_inner_half_size']),
                                scene.target_box.rim_z,edges,cell))
    return fits
