"""Read distinct source/destination crops and convert the model's clicks to native camera coordinates."""
import cv2
import numpy as np
from visual_targets import project
from a3_batch_skills.rgbd_localization import LocalizationFailure

def read_crops(ask,image,frame,scene,inside,*,whole_image=False):
    tiles=[];boxes=[];h,w=image.shape[:2]
    for name,box in [('PICK',scene.source_box),('PLACE',scene.target_box)]:
        corners=[]
        for x,y in ((-1,-1),(1,-1),(1,1),(-1,1)):
            pt=box.position+box.rotation@np.r_[np.array([x,y])*box.inner_half_size,0.]
            pt[2]=box.rim_z
            corners.append(project(frame,pt))
        lo=np.maximum(np.floor(np.min(corners,axis=0))-12,0).astype(int)
        hi=np.minimum(np.ceil(np.max(corners,axis=0))+13,[w,h]).astype(int)
        if min(hi-lo)<12:raise LocalizationFailure('Active tray outside RGB crop')
        crop=image[lo[1]:hi[1],lo[0]:hi[0]]
        tile=cv2.resize(crop,(256,256))
        tile=cv2.copyMakeBorder(tile,24,0,0,0,cv2.BORDER_CONSTANT,value=(30,30,30))
        cv2.putText(tile,name,(90,18),cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),1,cv2.LINE_AA)
        tiles.append(tile);boxes.append((lo,hi))
    coordinates=('使用整张拼图的唯一坐标系，左上角是 0,0，右下角是 1000,1000。'
                 'pick 的横坐标必须小于 500，place 的横坐标必须大于 500。' if whole_image else
                 '分别用各自图片的归一化像素坐标，左上角 0,0，右下角 1000,1000。')
    prompt=('桌面机械臂。左图 PICK 中选可抓的一组饼干中心，右图 PLACE 中选盒子内部空处。'+
            coordinates+'只输出一个 JSON 对象，必须同时有 pick 和 place 两个键，每个值是两个整数的数组。')
    board=np.hstack(tiles)
    for iteration in range(2):
        reply=ask('tray_pair' if not iteration else 'tray_pair_retry',prompt,board)
        raw={}
        for name,(lo,hi),box in zip(('pick','place'),boxes,(scene.source_box,scene.target_box)):
            try:uv=np.asarray(reply[name],dtype=float)
            except (ValueError,TypeError,KeyError):break
            if uv.shape!=(2,) or not np.isfinite(uv).all() or (uv<0).any() or (uv>1000).any():break
            u=uv[0]/1000
            if whole_image:
                u=u*2-int(name=='place')
                if not 0<=u<=1:break
            local=np.array([u,(uv[1]/1000*280-24)/256])
            if not 0<=local[1]<=1:break
            native=(lo+local*(hi-lo))/np.array([w,h])*1000
            if not inside(native,frame,box):break
            raw[name]=native.tolist()
        if len(raw)==2:return raw
        prompt+=' 两个图都要回答。格式 {"pick":[x1,y1],"place":[x2,y2]}。'
    raise LocalizationFailure('Two-crop visual clicks failed geometry/schema checks')
