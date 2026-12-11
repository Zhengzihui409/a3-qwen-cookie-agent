"""Run one native cookie benchmark episode with the RGB-D batch controller."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent


def install_controller(task, mode, feedback, output):
    import runtime
    import live
    import batch_decision_policy
    import carry_path
    import controller
    import held_recovery
    import pick_priority
    import qwen_handeye
    import qwen_recovery
    import release_rim
    import servo_preview
    import tray_axes
    import tray_stage_recovery
    import variable_policy

    tray_axes.install()
    qwen_handeye.prepare_with_handeye(runtime, live, runtime.prepare_policy)
    controller.install(live, use_history=True)
    servo_preview.install(live)
    release_rim.install(live)
    carry_path.install(live)
    pick_priority.install(live)
    qwen_recovery.install(live)
    held_recovery.install(live)
    quotas = [5, 5] if task == "two-boxes" else None
    variable_policy.install_variable(live, 10, quotas=quotas)
    if mode == "replay":
        from replay_prefix import replay_selector
        batch_decision_policy.select = replay_selector(ROOT / "examples" / "replay_prefix.json")
    batch_decision_policy.install(live, mode, quotas, output, view_feedback=feedback)
    if task == "two-boxes":
        tray_stage_recovery.install(live)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="two-boxes", help="Native course-v1 task, e.g. two-boxes or 2x10-partial-gaps")
    parser.add_argument("--mode", choices=("rule", "agent", "replay"), default="rule")
    parser.add_argument("--seed", type=int, default=1907426813)
    parser.add_argument("--profile", choices=("basic", "medium", "advanced"), default="basic")
    parser.add_argument("--view-feedback", action="store_true", help="Include per-camera visibility changes in the decision prompt")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this episode")
    parser.add_argument("--sim-root", type=Path, default=ROOT / ".deps" / "a3_dual_arm_sim")
    args = parser.parse_args()
    if args.mode == "replay" and (args.task != "two-boxes" or args.seed != 1365382907 or args.profile != "basic" or args.view_feedback):
        parser.error("Replay is defined only for basic seed 1365382907 without --view-feedback")
    sim = args.sim_root.resolve()
    if not (sim / "src" / "a3_dual_arm_sim").is_dir():
        parser.error("Missing simulator checkout. See README for the pinned revision and installation.")
    if args.output.exists():
        parser.error("Output already exists. Choose a new directory.")
    if args.mode == "agent" and not all(os.environ.get(k, "").strip() for k in ("OPENAI_BASE_URL","OPENAI_API_KEY")):
        parser.error("Agent mode requires OPENAI_BASE_URL and OPENAI_API_KEY")
    sys.path[:0] = [str(ROOT / "policy"), str(ROOT / "sensor"), str(sim / "src")]
    import live
    import runtime
    from fast_api import short_answers
    from resource_guard import check_admission
    from run_io import save
    from a3_dual_arm_sim.paths import resource_root
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
    from a3_dual_arm_sim.workflows.course_benchmark_cli import _source_hashes
    expected = json.loads((ROOT / "simulator.lock.json").read_text(encoding="utf-8"))
    if resource_root().resolve() != sim or _source_hashes() != expected["protocol_sha256"]:
        parser.error("Simulator source differs from simulator.lock.json")
    check_admission()
    args.output.mkdir(parents=True)
    if args.mode == "agent":
        client = live.VisionAPI(args.output, call_limit=48)
        short_answers(client)
    else:
        client = SimpleNamespace(calls=[], call_limit=0)
    install_controller(args.task, args.mode, args.view_feedback, args.output)
    policy = runtime.VisualPolicy(client, args.output, 4)
    policy.requires_cameras = False
    bench = make_cookie_benchmark(args.task, protocol="course-v1", profile=args.profile)
    report = dict(task=args.task, seed=args.seed, profile=args.profile, mode=args.mode,
                  view_feedback=args.view_feedback, simulator=expected["commit"])
    try:
        episode = bench.evaluate(policy, num_episodes=1, seed_start=args.seed, workers=1, verbose=False)
        report["native"] = episode.to_dict()["episodes"][0]
        report["api_stop"] = policy.api_stop
    finally:
        policy.close()
        report["usage"] = runtime.token_usage(client.calls)
        loop = policy.loop
        if loop is not None:
            save(args.output / "events.json", loop.events)
            report["visual_batches_verified"] = len(loop.completed)
            report["controller_failure"] = loop.failure_reason
        save(args.output / "episode.json", report)
    print(json.dumps(dict(score=report["native"]["score"], success=report["native"]["success"],
                          target_counts=report["native"]["scenario_metrics"]["target_counts"],
                          api_calls=len(client.calls), output=str(args.output)), ensure_ascii=False))
    if policy.api_stop:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
