"""Re-identify a recently measured box by its two perpendicular outer edges in the current image."""
import numpy as np

def confirm(xyz,rgb,center,rot,rim_z,outer):
    delta=xyz[:,:2]-center
    close=(np.abs(delta)<np.linalg.norm(outer)+.014).all(1)
    neutral=(rgb.min(1)>40)&(np.ptp(rgb.astype(np.int16),axis=1)<40)
    xy=delta[close&neutral&(abs(xyz[:,2]-rim_z)<.00065)]@rot
    residuals=[]
    for axis in (0,1):
        evidence=[]
        for sign in (-1,1):
            n=xy[:,axis]*sign
            t=xy[:,1-axis]
            band=(abs(n-outer[axis])<.009)&(abs(t)<outer[1-axis]-.002)
            edge=[]
            for tt in np.arange(-outer[1-axis]+.004,outer[1-axis]-.003,.004):
                v=n[band&(abs(t-tt)<.002)]
                if len(v)>=2:edge.append((tt,v.max()-outer[axis]))
            if len(edge)<6:continue
            edge=np.asarray(edge)
            # Partial occlusion can truncate strips inward. Require spatially
            # separated edge samples and reject any strong outward contradiction.
            if (edge[:,1]>.0012).sum()>1:continue
            good=edge[abs(edge[:,1])<.0012]
            if len(good)<6 or np.ptp(good[:,0])<.024:continue
            # Reject a sloped contour accidentally crossing the predicted line.
            slope,intercept=np.polyfit(good[:,0],good[:,1],1)
            if abs(slope)>.028 or abs(np.median(good[:,1]))>.0008:continue
            evidence.append((len(good),float(np.median(good[:,1]))))
        if not evidence:return None
        residuals.append(max(evidence)[1])
    return residuals

def current_points(packet,rim_z):
    from a3_batch_skills.rgbd import unproject
    cloud=[];colors=[]
    for frame in packet.rgbd.frames:
        xyz=unproject(frame);mask=abs(xyz[:,:,2]-rim_z)<.00065
        cloud.append(xyz[mask]);colors.append(frame.rgb[mask])
    return np.vstack(cloud),np.vstack(colors)
