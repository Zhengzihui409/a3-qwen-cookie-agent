"""Check physical pad alignment in slab coordinates if an encoder descent stalls."""
import numpy as np

def add_envelope(parent):
    class GraspEnvelope(parent):
        def act(self,packet,*,fresh=True):
            if self.phase=='DESCEND' and self.age>=95 and fresh and self.goal is not None:
                state=packet.observation['observation.state']
                goal=self.goal
                position,rotation=self.motion.pose(state)
                requested,orientation=self.pick
                center=goal.source_positions[[0,-1]].mean(axis=0)
                ideal=center+goal.source_rotation[:,2]*.010
                error=(packet.pad_midpoint_world-ideal)@goal.source_rotation
                angle=float(np.arccos(np.clip((np.trace(rotation.T@orientation)-1)/2,-1,1)))
                command=self.motion.last[:7]
                tracking=float(np.max(abs(command-state[:7])))
                gap_error=float(abs(state[7]-self.insert))
                stable=self.encoder_settling.count>=8
                # The rim is still the narrow constraint in the jaw-closing direction.
                width_limit=min(.0055,.22*goal.half_size[0])
                permitted=(stable and abs(error[0])<=width_limit and abs(error[1])<=.0018
                           and -.0012<=error[2]<=.002 and angle<=.035 and tracking<=.03 and gap_error<=.035)
                if self.age%10<2 or permitted:
                    self.report.setdefault('descent_feedback',[]).append(dict(step=self.steps,age=self.age,
                        pad_error_mm=(error*1000).tolist(),eef_error_mm=((position-requested)*1000).tolist(),
                        angle_rad=angle,joint_error=tracking,gap_error=gap_error,settled=stable,eligible=permitted))
                if permitted:
                    self.pick=(position.copy(),rotation.copy())
                    self.motion.resync(state,self.insert)
                    self.grip=self.insert
                    self.pinch_stable=0
                    self.transition('PINCH',self.pick)
                    self.emit('aligned_pad_window',pad_errors_mm=(error*1000).tolist())
            return super().act(packet,fresh=fresh)
    return GraspEnvelope
