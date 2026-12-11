"""Shared batch-decision contract. No simulator or robot-state handles enter either selector."""
import hashlib
import json
from pathlib import Path


def encode(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def rule(state):
    moves=state["transfers"]
    if moves:
        def rank(m):
            col=m["lane_room"];n=m["n"]
            return (not (col==n and m["lane_used"]>0),-n,col-n,m["wide"],
                    -m["free_evidence"],m["travel_mm"],m["id"])
        return min(moves,key=rank)["id"]
    views=state["observe"]
    if not views:return None
    preferred="S" if state["source_unresolved"] else "T"
    last=state["history"][-1].get("choice","") if state["history"] else ""
    return min(views,key=lambda x:(x==last,not x.startswith("O"+preferred),x))


def prompt_for(state):
    # Compact factorization: every source/destination combination listed on a row is legal.
    grouped={}
    for m in state["transfers"]:
        pair=(m["n"],m["src"],m["wide"],m["source_evidence"])
        grouped.setdefault(pair,[]).append([m["dst"],m["lane_room"],m["lane_used"],
                                           m["dest_evidence"],m["travel_mm"]])
    options=[[n,s,w,ev,sorted(ds)] for (n,s,w,ev),ds in sorted(grouped.items())]
    details={k:v for k,v in state.items() if k!="transfers"}
    details["transfer_rows"]=options
    visibility_help=("" if "visibility" not in state else
        "visibility 是用RGB-D与已量到的盒沿比对的结果。camera_rim_pct依次为吻合、前方有更近表面、"
        "视野外、无深度、深度在预测表面之后的百分比；edge_support_pct为四条边跨视角支持率。"
        "visible_floor_pct低可能是饼干占据或被遮挡，不能当成空位。fit_now=false表示盒子只在历史中确认过。"
        "last_observation_effect给出上次物理补看前后的变化，考虑信息增加与失去的视野。")
    return (visibility_help+"你在控制饼干装盒机器人。任务目标是按每盒配额稳定装满，并保护已放好的饼干。"
            "每批由你决定抓多少、从哪一列取、放哪一盒哪一列，或者付出一次移动成本补看。"
            "图中左为正面，右为腕部视图。S是源列，T是目标盒，C是该盒中的目标列。"
            "库存是视觉估计，未见不代表为空。结合历史选择能完成整场任务的动作，兼顾抓放次数、"
            "窄净空、遮挡和后续剩余的空位。没有指定左右顺序。"
            "transfer_rows 每行是 [数量,源列,需大腕角,入口可见率,[可选目的地...]]；"
            "每个目的地是 [盒及列,该列剩余容量,该列已见块数,空位证据,搬运距离毫米]。"
            "搬运返回 {\"choice\":\"M/数量/源列/目的地\"}，例如 M/3/S2/T1C2；"
            "补看从 observe 列表选 ID，例如 {\"choice\":\"OS\"}。只返回一个合法 choice 的 JSON。\n"+encode(details))


def select(mode,api,state,jpeg,out):
    path=Path(out)/"batch_decisions.jsonl"
    baseline=rule(state)
    legal={m["id"] for m in state["transfers"]}|set(state["observe"])
    prompt=prompt_for(state)
    row=dict(i=state["turn"],state=state,menu_sha=digest(encode(state).encode()),
             image_sha=digest(jpeg),prompt_sha=digest(prompt.encode()),rule_choice=baseline,mode=mode)
    try:
        if baseline is None:choice=None
        elif mode=="rule" or len(legal)==1:choice=baseline
        else:
            try:answer=api.ask_jpeg("batch_action",prompt,jpeg)
            except ValueError:answer=None
            choice=answer.get("choice") if isinstance(answer,dict) else None
            if not isinstance(choice,str) or choice not in legal:
                answer=api.ask_jpeg("batch_action_retry",prompt+"\n上一回复不符合菜单，请返回菜单中一个 choice。",jpeg)
                choice=answer.get("choice") if isinstance(answer,dict) else None
                if not isinstance(choice,str) or choice not in legal:raise ValueError("Invalid batch decision")
        row["choice"]=choice
        return choice
    except Exception as exc:
        row["error"]=type(exc).__name__
        raise
    finally:
        with path.open("a",encoding="utf-8") as stream:stream.write(encode(row)+"\n")
