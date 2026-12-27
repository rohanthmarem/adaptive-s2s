import json
from collections import defaultdict
from statistics import fmean

from reasoning_note_archive import OUT, RECORD, encode, require, sha, write
from reasoning_note_data import checksum
from reasoning_note_replay import BUDGETS, FREEZE, LOCK, location, paths

SEALS = {
    "train": "e5dffdfdb1d8dcd992bea8500f56df0cfd4e3b3556451c7ffbe3aa4312612999",
    "val": "3ed2b26e7bf99934a57fc809876a5da87162bf0eaade0cdf7f13efb17c64be98",
    "test": "f7fbb07ddde25b3aba387cf38a646ac4a243459681d30ee073aef8c4bcc556ca",
}


def describe(values):
    s = sorted(values)
    return [len(s), fmean(s), s[len(s)//2], s[round((len(s)-1)*.95)], max(s)]


def run():
    result = {"sha256": SEALS, "freeze": sha(FREEZE), "test_lock": sha(LOCK)}
    for part, expected in SEALS.items():
        file = location(part) / "metrics.json"
        require(sha(file) == expected, "Unsealed metrics")
        raw = json.loads(file.read_bytes())
        full = raw.pop("aggregates")
        selected = {}
        for key, item in full.items():
            view, kind, budget, arm = key.split("/")
            if view=="attributed" and kind=="specific":
                require(item["total_tokens"] <= int(budget), "Budget breach")
                require(abs(sum(item[x] for x in ("quoted_tokens","line_overhead","instructions","query_tokens"))-item["total_tokens"])<1e-6, "Metadata charge")
            elif part != "test" or arm not in ("near", "bm25", "latest", "passage"):
                continue
            selected[key] = {k:round(v,7) if isinstance(v,float) else v for k,v in item.items()}
        result[part] = {**raw,"cells":selected}
    require(result["test"]["prediction_sha256"]==checksum(json.loads(LOCK.read_bytes())["test"]),"Wrong test predictions")
    times = defaultdict(list)
    for source, costs in paths("test"):
        data = json.loads((location("test")/(source.stem+".time")).read_bytes())
        times["raw_tokens"].append(sum(costs["text"]))
        times["indexed_tokens"].append(sum(costs["attributed"]))
        times["input_read_ms"].append(data["read_cpu_ns"]/1e6)
        times["index_ms"].append(data["build"]["attributed"]["index_cpu_ns"]/1e6)
        times["passage_additional_ms"].append(data["build"]["attributed"]["passage_index_cpu_ns"]/1e6)
        for arm,samples in data["samples"].items():
            for i,(_,cpu,wall) in enumerate(samples):
                prefix = f"{arm}/{BUDGETS[i%2]}"
                times[prefix+"/cpu_ms"].append(cpu/1e6)
                times[prefix+"/wall_ms"].append(wall/1e6)
    result["timing_fields"] = ["count","mean","p50","p95","max"]
    result["costs"] = {k:describe(v) for k,v in times.items()}
    result["guard"] = [json.loads(line) for line in (OUT/"runs.jsonl").read_text().splitlines() if json.loads(line)["args"][-1] in ("train","val","test","freeze","meter","--pilot")]
    result["vocabulary"] = json.loads((OUT/"costs/vocabulary.json").read_bytes())
    target = RECORD/"note_results.json"
    write(target,encode(result))
    print(sha(target),target.stat().st_size)
    print(result["test"]["paired"]["bm25/512"])
    for name in ("raw_tokens","indexed_tokens","near/512/cpu_ms","index_ms"):
        print(name,result["costs"][name])
    for name,cell in result["test"]["cells"].items():
        if name.endswith("/near") and "512" in name:
            print(name,cell["items"],*[round(cell.get(k,0),4) for k in ("f1","recall","precision","returned","both_prefer_own","complete","quoted_tokens")])


if __name__ == "__main__":
    run()
