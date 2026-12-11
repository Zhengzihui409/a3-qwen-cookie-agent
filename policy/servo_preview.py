"""Evaluate wrist pitch with the deployed joint servo on the calibrated robot model."""
import numpy as np
from scipy.spatial.transform import Rotation
from a3_continuability.held_batch_vision import CANONICAL
from a3_continuability.sensor_batch_loop import EncoderMotion

def preview(motion,state,goal,degrees,opening):
    shadow=EncoderMotion(motion.model,motion.config,np.r_[state[:8],motion.right])
    shadow.last=motion.last.copy()
    shadow.precision=motion.precision
    shadow.reference_q=None if motion.reference_q is None else np.array(motion.reference_q).copy()
    center=goal.source_positions[[0,-1]].mean(0)+.010*goal.source_rotation[:,2]
    rot=goal.source_rotation@Rotation.from_euler("y",degrees,degrees=True).as_matrix()@CANONICAL
    target=center-rot@motion.pad_offset
    state=np.array(state[:8],dtype=float)
    rows=[]
    for height,speed in ((.082,.004),(0.,.0015)):
        point=target+np.array([0.,0.,height])
        reached=False
        for tick in range(220):
            nex,reached=shadow.command(state,point,rot,opening,speed=speed)
            change=np.max(abs(nex[:7]-state[:7]));state=nex
            if reached or (tick>10 and change<2e-6):break
        pos,r=shadow.pose(state)
        drift=(pos+r@motion.pad_offset-(center+[0,0,height]))@goal.source_rotation
        rows.append(dict(stage="approach" if height else "descend",reached=bool(reached),
                         pad_error_mm=(1000*drift).tolist(),ticks=tick+1))
        if not reached:return None,rows
        if not height and not (abs(drift[0])<.002 and abs(drift[1])<.0018 and -.0012<=drift[2]<=.002):
            return None,rows
    return (target,rot),rows

def install(live):
    old=live.ImageLoop
    class CheckedDescent(old):
        def choose_pick(self,packet,scene):
            pending=self.pending is not None
            super().choose_pick(packet,scene)
            if not pending or self.phase!="APPROACH" or len(self.finished_bins)<2 or self.pitch is None:
                return
            baseline=self.pitch[2]
            # Stay inside the controller's existing wrist-pitch range. With a
            # stalled tilted grasp, test the next tilt of the same sign first.
            alternatives=(baseline,12*np.sign(baseline),0,-4,4,-8,8,-12,12)
            for deg in dict.fromkeys(alternatives):
                pose,rows=preview(self.motion,packet.observation["observation.state"],self.goal,float(deg),self.insert)
                self.emit("encoder_descent_preview",degrees=float(deg),trace=rows)
                if pose is None:continue
                self.pitch=(*pose,float(deg));self.pick=pose
                self.move_goal=(pose[0]+[0,0,.082],pose[1])
                self.emit("checked_wrist_pitch",previous_deg=baseline,degrees=float(deg))
                return
            self.fail("No tested wrist pitch reaches the measured grasp using the deployed servo")
    live.ImageLoop=CheckedDescent
