"""Reproduce the two archived Qwen choices only when all input hashes agree."""
import json
from batch_decider import digest, encode, prompt_for, select

def replay_selector(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    def choose(mode, api, state, jpeg, out):
        turn = state["turn"]
        if turn > len(data["turns"]):
            return select("rule", api, state, jpeg, out)
        expected = data["turns"][turn - 1]
        hashes = (digest(encode(state).encode()), digest(jpeg), digest(prompt_for(state).encode()))
        if hashes != tuple(expected[k] for k in ("menu_sha", "image_sha", "prompt_sha")):
            raise RuntimeError(f"Replay diverged at turn {turn}. Use rule or agent mode for a new run.")
        legal = {m["id"] for m in state["transfers"]} | set(state["observe"])
        if expected["choice"] not in legal:
            raise RuntimeError(f"Recorded choice is unavailable at turn {turn}")
        with (out / "batch_decisions.jsonl").open("a", encoding="utf-8") as log:
            log.write(encode(dict(turn=turn, mode="archived", **expected))+"\n")
        return expected["choice"]
    return choose
