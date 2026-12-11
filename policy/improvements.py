"""Associate recent, positive observations with one unmoved box during a contact-free interval."""
import numpy as np
import cv2
from a3_batch_skills.rgbd import unproject
from a3_batch_skills.rgbd_localization import LocalizationFailure,select_visible_five
from a3_batch_skills.visual_goals import VisualBatchGoal,floor_visibility,rectangle_samples
from visual_targets import regions


def cookie_surface_in_slot(packet,box,lo,hi,floor,height):
    # A foreground hand or distant slab can block a ray without occupying this 3-D slot.
    for frame in packet.rgbd.frames:
        points=unproject(frame)[::2,::2]
        local=(points-box.position)@box.rotation
        rgb=frame.rgb[::2,::2].astype(float)
        r,g,b=rgb.transpose(2,0,1)
        inside=((local[:,:,:2]>=lo)&(local[:,:,:2]<=hi)).all(2)
        occupied=inside&(local[:,:,2]>floor+.002)&(local[:,:,2]<floor+height+.008)
        if np.count_nonzero(occupied&(r>70)&(r>1.13*g)&(g>1.25*b))>=4:return True
    return False


def install(live,mode):
    parent=live.ImageLoop
    class RememberedView(parent):
        def choose_pick(self,packet,scene):
            if mode=='improved':
                return super().choose_pick(packet,scene)
            from tray_prompt import read_crops
            ask=self.api.ask
            def choose(stage,prompt,image):
                if stage=='raw_front':
                    frame=packet.rgbd.frames[0]
                    return read_crops(ask,cv2.cvtColor(frame.rgb,cv2.COLOR_RGB2BGR),frame,scene,
                                      live.coarse_in_tray,whole_image=True)
                return ask(stage,prompt,image)
            self.api.ask=choose
            try:return super().choose_pick(packet,scene)
            finally:self.api.ask=ask

        def scene_from(self,packet):
            scene=super().scene_from(packet)
            if scene is not None or mode=='improved' or not self.finished_bins:return scene
            from rim_fit import refine_rims
            import rotated_bins
            try:
                base=self.localizer.observe(packet.rgbd)
                fits=refine_rims(packet,self.spec,base)
                original=rotated_bins.detect_bins
                try:
                    rotated_bins.detect_bins=lambda *unused:fits
                    self.scene=rotated_bins.select_next(packet,self.spec,base,self.localizer,self.finished_bins,self.active_box)
                    return self.scene
                finally:rotated_bins.detect_bins=original
            except LocalizationFailure as exc:
                self.visual_error=str(exc);return None

        def get_goal(self,packet,scene,index,column):
            try:
                return super().get_goal(packet,scene,index,column)
            except LocalizationFailure as exc:
                if str(exc)!='Target region is occupied or not visibly empty' or not self.finished_bins:
                    raise
                original_error=exc
            key=(len(self.completed),index)
            ref=self.clear_views.get(key)
            if ref is None:raise original_error
            ts,pos,rot,fraction=ref
            dst=scene.target_box
            if not (0<=packet.timestamp-ts<=12 and fraction>=.9 and
                    np.linalg.norm(dst.position-pos)<=.0015 and np.linalg.norm(dst.rotation-rot)<=.022):
                raise original_error
            half=np.array(self.spec['cookie_half_size'])
            target=regions(self.spec)[index]
            lo=target[:,:2].min(0)-half[:2]+.001;hi=target[:,:2].max(0)+half[:2]-.001
            if packet.pad_midpoint_world is None or packet.pad_midpoint_world[2]<dst.rim_z+.02:
                raise original_error
            if cookie_surface_in_slot(packet,dst,lo,hi,self.spec['floor_offset_m'],2*half[2]):
                self.clear_views.pop(key,None)
                raise LocalizationFailure('Fresh observed cookie surface occupies this destination')
            src=scene.source_box
            five=select_visible_five(scene,column=column)
            xyz=np.array([o.position for o in five]);local=(xyz-src.position)@src.rotation
            cx=local[:,0].mean()
            lower=[cx-.018,-src.inner_half_size[1]+.001]
            upper=[cx+.018,local[:,1].min()-half[1]-.0007]
            if upper[1]<=lower[1]:raise LocalizationFailure('No five-cookie entry observed')
            entry=floor_visibility(packet.rgbd,src,rectangle_samples(lower,upper),self.spec['source_floor_top_offset_m'])
            if entry<.9:raise LocalizationFailure('No five-cookie end has a visibly clear approach')
            self.emit('stationary_box_certificate',box=len(self.finished_bins)+1,region=index,
                      age_s=packet.timestamp-ts,observed_clear_fraction=fraction,source_fraction=entry)
            return VisualBatchGoal(index,xyz,src.rotation,target,dst.position,dst.rotation,half,packet.timestamp,column,entry,fraction)
    from pick_envelope import add_envelope
    live.ImageLoop=add_envelope(RememberedView)
