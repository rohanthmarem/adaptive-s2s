import argparse
import fcntl
import json
import os
import resource
import signal
import sys
import time
from datetime import UTC, datetime

from reasoning_floor_guard import pressure, swap, usage
from reasoning_note_archive import OUT, ROOT, require
from reasoning_note_guard import execute, timestamp
from synthesis_focus_slot import MacMemory


def supervise(stage, until):
    require(sys.platform=="darwin" and sys.flags.no_site and ROOT==ROOT.cwd(),"Local Python -S only")
    require(until.tzinfo==UTC and time.time()+7<until.timestamp(),"Approved UTC window required")
    os.setpriority(os.PRIO_PROCESS,0,19)
    memory=MacMemory()
    previous, _=swap()
    peak={"min_gib":memory.available(),"min_swap_mib":float("inf"),"growth_mib":0,"peak_mib":0,"pressure":0,"swapouts":0}
    baseline=memory.stats.remaining[3]
    def check(*_):
        nonlocal previous
        data=usage(os.getpid())
        rss=max(data.resident_bytes,data.physical_bytes,data.peak_physical_bytes,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)/2**20
        used,free=swap()
        peak["min_gib"]=min(peak["min_gib"],memory.available())
        peak["min_swap_mib"]=min(peak["min_swap_mib"],free)
        peak["peak_mib"]=max(peak["peak_mib"],rss)
        peak["pressure"]=max(peak["pressure"],pressure())
        peak["swapouts"]=max(peak["swapouts"],memory.stats.remaining[3]-baseline)
        peak["growth_mib"]=max(peak["growth_mib"],used-previous)
        previous=min(used,previous)
        if peak["min_gib"]<=8.2 or free<720 or peak["growth_mib"] or peak["swapouts"] or rss>=165 or peak["pressure"]!=1 or time.time()>=until.timestamp()-.4:
            raise SystemExit("Guard stop")
    for i in range(21):
        if i:
            time.sleep(.25)
        check()
    peak.update(args=["transfer",stage],start=timestamp(),cap_mib=165,ok=False)
    cpu=time.process_time()
    start=time.monotonic()
    try:
        signal.signal(signal.SIGALRM,check)
        signal.setitimer(signal.ITIMER_REAL,.03,.03)
        if stage=="tests":
            execute("tests")
        else:
            from reasoning_note_transfer import execute as audit
            audit(stage)
        check()
        peak["ok"]=True
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        peak.update(cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-start,end=timestamp())
        with (OUT/"runs.jsonl").open("a") as log:
            print(json.dumps(peak),file=log)
        print(json.dumps(peak),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("tests","seal","duplicates","alignment","parity","export"))
    parser.add_argument("--until",required=True,type=datetime.fromisoformat)
    options=parser.parse_args()
    with (OUT/"guard.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        supervise(options.stage, options.until)
