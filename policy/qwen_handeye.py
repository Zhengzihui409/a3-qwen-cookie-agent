"""Optional V7 active hand-eye startup for the Qwen RGB-D policy."""
import numpy as np


def prepare_with_handeye(suite,live,prepare):
    from a3_batch_skills.rgbd import geometry_spec_from_env
    from a3_continuability.handeye_calibration import HandEyeScan
    from a3_continuability.sensor_batch_loop import EncoderMotion
    from a3_continuability.three_camera_sensor import ThreeCameraRGBD
    from resource_guard import check_worker

    class TableSensor(suite.VisualPolicy):
        def bind_env(self,env):
            self.sensor=ThreeCameraRGBD(env,preserve_native=True,resolution=768,table_height_m=.75)
            self.spec=geometry_spec_from_env(env)
            self.robot_config=env.config
            self.report["camera"]=self.sensor.protocol

    suite.VisualPolicy=TableSensor
    prepare(suite,live)
    class HandEyePolicy(suite.VisualPolicy):
        def reset(self,context):
            super().reset(context)
            self.scan=None
            self.scan_steps=0
            self.scan_ok=False
            self.scan_error=None
            self.right_home=None
            self.scan_events=[]

        @property
        def phase_name(self):
            if self.scan_error:return "CALIBRATION_FAILED"
            return super().phase_name if self.scan_ok else "CALIBRATE"

        @property
        def finished(self):
            return bool(self.scan_error) or super().finished

        def act(self,obs,task=""):
            if self.scan_ok:
                action=super().act(obs,task)
                return np.r_[action[:8],self.right_home]
            check_worker()
            if self.scan is None:
                state=np.asarray(obs["observation.state"])
                self.right_home=state[8:].copy()
                motion=EncoderMotion(self.sensor.calibration.model,self.robot_config,state)
                self.scan=HandEyeScan(motion,self.spec,table_height=self.sensor.table_height_m,
                                      emit=lambda **e:self.scan_events.append(dict(step=self.scan_steps,**e)))
            if self.scan.steps==0 or self.scan.stable>=7:self.sensor.request_recalibration()
            # The normal policy has an encoder-only fast path. The scan requires all three cameras.
            packet=ThreeCameraRGBD.capture(self.sensor,obs)
            action=self.scan.act(packet,self.sensor.nominal_frames[1])
            self.scan_steps+=1
            if self.scan.done:
                try:
                    if self.scan.failure:raise ValueError(self.scan.failure)
                    self.sensor.install_handeye(self.scan)
                    self.scan_ok=True
                except (ValueError,RuntimeError,IndexError) as exc:
                    if self.scan.retry_views(packet):
                        self.scan_events.append(dict(step=self.scan_steps,retry=str(exc)))
                    else:
                        self.scan_error=str(exc)
                self.packet=None
                self.previous=None
            return np.r_[action,self.right_home]
    suite.VisualPolicy=HandEyePolicy
