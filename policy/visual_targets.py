"""Metric pick goals and release evidence built only from calibrated robot observations."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from a3_batch_skills.planning import target_regions
from a3_batch_skills.rgbd_localization import LocalizationFailure
from a3_batch_skills.visual_goals import make_visual_goal, floor_visibility, rectangle_samples
from a3_continuability.task_completion import FinalVisualSettling

def regions(spec):
    return target_regions(spec['target_slots_local'], spec['floor_offset_m'] + spec['cookie_half_size'][2])

def project(frame, world):
    transform = frame.world_from_optical
    optical = (np.asarray(world) - transform[:3, 3]) @ transform[:3, :3]
    if optical[2] <= .01:
        raise LocalizationFailure('Candidate behind the camera')
    point = frame.intrinsic @ optical
    return point[:2] / point[2] - .5

def centers(goal):
    pick = np.mean(goal.source_positions[[0, -1]], axis=0)
    place = goal.target_position + goal.target_rotation @ goal.target_positions_box.mean(axis=0)
    return pick, place

def proposals(packet, scene, spec, completed=(), source_column='auto', reachable=None, allowed_regions=None, refine=None):
    columns = sorted({obj.column for obj in scene.source_cookies if obj.column is not None})
    if source_column != 'auto':
        columns = [int(source_column)]
    done = {g.index for g in completed}
    goals, reasons = {}, set()
    for i in range(len(regions(spec))):
        if i in done or (allowed_regions is not None and i not in allowed_regions):
            continue
        for col in columns:
            try:
                goal = make_visual_goal(packet.rgbd, scene, spec, i, column=col)
                if refine is not None:
                    goal=refine(goal)
            except LocalizationFailure as exc:
                reasons.add(str(exc))
                continue
            if reachable is not None and not reachable(goal):
                reasons.add('Observed group outside grasp IK tolerance')
                continue
            goals[col, i] = goal
    return goals, sorted(reasons)

def menu_image(packet, goals, rng):
    """Letter-to-goal map depends on this capture. No IDs, poses or scores from the simulator."""
    frame = packet.rgbd.frames[0]
    image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    h, w = image.shape[:2]
    src, dst = {}, {}
    for (col, index), goal in goals.items():
        pick, place = centers(goal)
        src[col] = project(frame, pick)
        dst[index] = project(frame, place)
    alphabet = iter(rng.permutation(list('ABCDEFGHJKLMNPQRSTUVWXYZ')))
    mapping, pixels = {}, {}
    for kind, candidates, color in (('pick', src, (0, 235, 255)), ('place', dst, (255, 230, 30))):
        mapping[kind], pixels[kind] = {}, {}
        for idx, uv in candidates.items():
            u, v = np.rint(uv).astype(int)
            if not (8 <= u < w-25 and 15 <= v < h-5):
                continue
            label = str(next(alphabet))
            mapping[kind][label] = int(idx)
            pixels[kind][label] = uv.tolist()
            cv2.circle(image, (u,v), 5, color, 2, cv2.LINE_AA)
            cv2.rectangle(image,(u+5,v-15),(u+24,v+2),(20,20,20),-1)
            cv2.putText(image,label,(u+6,v),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
    return image, mapping, pixels

def resolve(reply, mapping, goals):
    try:
        key = mapping['pick'][reply['pick']], mapping['place'][reply['place']]
        return goals[key]
    except (TypeError, KeyError) as exc:
        raise LocalizationFailure('Qwen did not identify an offered source and destination') from exc

def release_evidence(packet, scene, spec, expected):
    """All credited pieces must have distinct visible footprints in their requested slots."""
    if not expected:
        raise ValueError('At least one target segment is required')
    unknown = {'state':'unknown', 'reason':'no_current_scene'}
    if scene is None:
        return unknown, None
    if packet.jaw_gap_m is None or packet.jaw_gap_m <= .0347:
        return dict(unknown, reason='jaw_opening_unconfirmed'), None
    box = scene.target_box
    if packet.pad_midpoint_world is None or packet.pad_midpoint_world[2] <= box.rim_z + .02:
        return dict(unknown, reason='withdrawal_unconfirmed'), None
    wanted = np.concatenate([regions(spec)[i] for i in expected])
    measured = np.array([obj.position for obj in scene.target_cookies]).reshape(-1,3)
    local = (measured - box.position) @ box.rotation
    delta = local[:,None,:] - wanted[None,:,:]
    distance = np.linalg.norm(delta[:,:,:2], axis=2)
    valid = (distance <= .007) & (abs(delta[:,:,2]) <= .004)
    rows, cols = linear_sum_assignment(np.where(valid, distance, 1.))
    matched = cols[valid[rows,cols]]
    details = dict(visible=len(local), required=len(wanted), matched=len(matched))
    if len(matched)==len(wanted) and len(local)==len(wanted):
        return dict(details,state='present',reason='distinct_upright_footprints'), measured
    # An undetected or occluded biscuit is not evidence that a slot is empty.
    missing = sorted(set(range(len(wanted))) - set(matched))
    half = np.array(spec['cookie_half_size'])[:2] * .55
    exposed = []
    for i in missing:
        xy = wanted[i,:2]
        coverage = floor_visibility(packet.rgbd, box, rectangle_samples(xy-half,xy+half),
                                    spec['floor_offset_m'])
        if coverage >= .90:
            exposed.append(i)
    if exposed:
        return dict(details,state='absent',reason='exposed_floor_in_expected_footprint',empty=exposed), None
    return dict(details,state='unknown',reason='count_or_visibility_unresolved'), None

class ReleaseWindow:
    """Require fresh stationary observations for a positive or negative decision."""
    def __init__(self):
        self.positive = FinalVisualSettling()
        self.negative = FinalVisualSettling()
        self.negative_slots = None

    def update(self, packet, scene, spec, expected):
        evidence, positions = release_evidence(packet, scene, spec, expected)
        q = packet.observation['observation.state']
        t = packet.timestamp
        ok = self.positive.update(q,t,positions,complete=evidence['state']=='present',jaw_gap=packet.jaw_gap_m)
        slots = tuple(evidence.get('empty',()))
        if slots != self.negative_slots:
            self.negative = FinalVisualSettling()
            self.negative_slots = slots
        # Track the measured tray position and the same persistently empty footprint(s).
        measured_tray = None if scene is None else np.array([scene.target_box.position])
        absent = self.negative.update(q,t,measured_tray,complete=evidence['state']=='absent',jaw_gap=packet.jaw_gap_m)
        return dict(evidence, verdict='pass' if ok else 'fail' if absent else 'unknown',
                    positive_frames=self.positive.frames,negative_frames=self.negative.frames)
