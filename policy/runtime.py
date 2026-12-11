import urllib.error
from collections import Counter
from run_io import save

def token_usage(calls):
    def has_counts(call):
        u = call.get("usage") or {}
        return all(isinstance(u.get(k),int) for k in ("prompt_tokens","completion_tokens","total_tokens"))
    received = [c["usage"] for c in calls if has_counts(c)]
    def detail(key, subkey):
        values = [(u.get(key) or {}).get(subkey) for u in received]
        return sum(values) if all(isinstance(v,int) for v in values) else None
    return {"calls":len(calls), "metered_calls":len(received), "unmetered_calls":len(calls)-len(received),
            "input":sum(u["prompt_tokens"] for u in received), "output":sum(u["completion_tokens"] for u in received),
            "total_recorded":sum(u["total_tokens"] for u in received), "image":detail("prompt_tokens_details","image_tokens"),
            "reasoning":detail("completion_tokens_details","reasoning_tokens"),
            "api_s":round(sum(c["elapsed_s"] for c in calls),3),
            "stage_calls":dict(Counter(c["stage"] for c in calls))}

class VisualPolicy:
    name = "qwen_flash_rgbd_v7"
    action_mode = "joint_position"

    def __init__(self, client, out, batches):
        self.api, self.out, self.batches = client, out, batches
        self.sensor = self.loop = self.writer = self.packet = None
        self.initial = self.previous = self.api_stop = None
        self.k = 0
        self.report = dict(selections=[], refresh=[], verification=[], executed_goals=[], phases=[])

    def bind_env(self, env):
        from a3_batch_skills.rgbd import geometry_spec_from_env
        from a3_continuability.three_camera_sensor import ThreeCameraRGBD
        self.sensor = ThreeCameraRGBD(env,preserve_native=True,resolution=768)
        self.spec = geometry_spec_from_env(env)
        self.robot_config = env.config
        self.report["camera"] = self.sensor.protocol

    def reset(self, context):
        self.report["task_instruction"] = context.task

    @property
    def phase_name(self):
        return self.loop.phase if self.loop else "INITIAL"

    @property
    def finished(self):
        return self.loop is not None and self.loop.finished

    def act(self, obs, task=""):
        import cv2
        import numpy as np
        from resource_guard import check_worker
        from a3_continuability.sensor_boundary import needs_sensor_refresh
        from a3_continuability.sensor_batch_loop import EncoderMotion
        from live import ImageLoop
        check_worker()
        if self.loop is None:
            self.initial = np.asarray(obs["observation.state"]).copy()
            assert self.initial.shape == (16,)
            motion = EncoderMotion(self.sensor.calibration.model,self.robot_config,self.initial)
            self.loop = ImageLoop(motion,self.spec,self.api,self.report,self.batches,measure_edges=False)
        phase = self.loop.phase
        fresh = needs_sensor_refresh(self.k,self.loop.age,phase,self.previous)
        if fresh:
            self.packet = self.sensor.capture(obs)
        self.packet.validate_age(float(obs["time"]),max_age_s=.11)
        if self.k % 8 == 0:
            image = cv2.resize(cv2.cvtColor(self.packet.rgbd.frames[0].rgb,cv2.COLOR_RGB2BGR),(448,448))
            if self.writer is None:
                self.writer = cv2.VideoWriter(str(self.out/"front.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),12,(448,448))
                if not self.writer.isOpened():
                    raise RuntimeError("Cannot open episode video")
            self.writer.write(image)
        prior_calls = len(self.api.calls)
        try:
            left = self.loop.act(self.packet,fresh=fresh)
        except (TimeoutError,urllib.error.URLError,ValueError,RuntimeError) as exc:
            # The caller must still receive the native score when its decision API stops.
            budget = str(exc) == "pilot API budget exhausted"
            api_error = len(self.api.calls)>prior_calls and self.api.calls[-1].get("error")
            if not budget and not api_error:
                raise
            self.api_stop = ("decision_budget" if budget else "api_transport" if isinstance(exc,(OSError,urllib.error.URLError)) else "api_reply")
            self.loop.fail(f"{self.api_stop}: {type(exc).__name__}")
            left = self.loop.motion.hold(self.loop.opening)
        self.previous, self.k = phase, self.k + 1
        if self.loop.phase != phase:
            self.report["phases"].append({"step":self.k,"phase":self.loop.phase})
        return np.r_[left,self.initial[8:]]

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.sensor is not None:
            self.sensor.close()

def prepare_policy(suite,live):
    import numpy as np
    from revision import enable
    from improvements import install
    from a3_continuability.sensor_boundary import ExecutionPacket
    # Deploy the previously tested rescue build without changing its physics or camera cadence.
    enable(live,'multi')
    install(live,'rescue')
    class Encoder:
        validate_age=ExecutionPacket.validate_age
        def __init__(self,raw,sensor):
            self.timestamp=float(raw['time'])
            self.calibrations,self.pad_midpoint_world,self.jaw_gap_m=sensor.calibration.update(raw['observation.state'])
            q=np.asarray(raw['observation.state'][:8],dtype=np.float32).copy()
            assert np.isfinite(q).all() and np.isfinite(self.jaw_gap_m)
            q.setflags(write=False)
            self.observation={'observation.state':q}
        @property
        def rgbd(self):
            raise RuntimeError('camera requested in an encoder-only phase')
    class Policy(suite.VisualPolicy):
        def bind_env(self,env):
            super().bind_env(env)
            capture=self.sensor.capture
            def capture_or_encode(raw):
                phase=self.loop.phase
                if self.k%8 and phase in ('APPROACH','PRE_CLOSE','DESCEND','PINCH','LIFT','TRANSPORT','PREINSERT','RETREAT'):
                    return Encoder(raw,self.sensor)
                return capture(raw)
            self.sensor.capture=capture_or_encode
        def reset(self,context):
            super().reset(context)
            save(self.out/'started.json',dict(seed=context.seed))
    suite.VisualPolicy=Policy
