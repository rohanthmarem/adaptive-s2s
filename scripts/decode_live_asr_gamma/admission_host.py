import errno,hashlib,json,os,re,resource,shutil,signal,subprocess,sys
from contextlib import suppress
from datetime import UTC,datetime
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from decode_live_asr_encoder_cache import guard
from decode_live_asr_encoder_cache.continuation import StatusGuard,RESERVE
from guard_spoken_reasoning import THREAD_LIMITS
stage=sys.argv[1]
tests=stage=="tests"
now=lambda:datetime.now(UTC)
utc=lambda t:datetime.fromisoformat("2026-12-28T"+t+"+00:00")
start,end=(utc("16:25:00"),utc("16:26:15")) if tests else (utc("16:26:30"),utc("16:34:00"))
entry=utc("16:27:00")
if stage not in ("tests","host") or not start<=now()<end or not sys.flags.no_site or not sys.dont_write_bytecode or os.getpriority(os.PRIO_PROCESS,0)!=19:
    raise SystemExit("invalid external slot or interpreter")
root=Path("experiments/decode/live_asr/gamma/admission")
plan=root/"protocol.json"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
expected="9ac3bd943602fc093c3b464284a7596bddc985aacb45acd24eb90518e68f9bde"
def freeze(name, data):
    with (root/(name if name=="census.slot.json" else "capacity."+name)).open("x") as f:
        json.dump(data,f,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")
if sha(plan)!=expected:
    raise SystemExit("registration_changed")
spec=json.loads(plan.read_bytes())
if not tests:
    previous=json.loads((root/"capacity.tests.json").read_bytes())
    if previous.get("passed") is not True or previous.get("protocol")!=expected or previous.get("commit")!="d3bf8179":
        raise SystemExit("missing_sealed_test_success")
receipt={"stage":stage,"commit":"d3bf8179","protocol":expected,"started":now().isoformat(),"authorized":[start.isoformat(),end.isoformat()],"command":"colab-pool status --json","guarded":True}
freeze(stage+".attempt.json",receipt)
limits={"combined_mib":2016,"free_inactive_gib":[9.2,7.1],"file_backed_gib":[4.9,4],"free_swap_mib":800,"stable_s":10}
env=dict(os.environ)|dict.fromkeys(THREAD_LIMITS,"1")|{"PYTHONDONTWRITEBYTECODE":"1"}
def capture(command, checker, read_only):
    childenv=dict(env)
    if read_only:
        childenv.pop("PYTHONPATH",None)
    checker.check()
    began=monotonic()
    proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True,env=childenv)
    try:
        while True:
            try:
                output,errors=proc.communicate(timeout=0.04)
                break
            except subprocess.TimeoutExpired:
                if read_only:
                    checker.measure_group(proc)
                else:
                    guard.Guard.measure_group(checker,proc)
                checker.check()
                if read_only and monotonic()-began>=15:
                    raise SystemExit("status_timeout")
    finally:
        if proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid,signal.SIGKILL)
            proc.wait(timeout=2)
        key="actual_status" if read_only else "tests"
        receipt[key+"_exit"]=proc.returncode
        receipt[key+"_wall_s"]=monotonic()-began
    checker.check()
    return proc.returncode,output,errors
class Watch(StatusGuard):
    def status(self):
        self.fallback={"eperm":0,"ps_calls":0,"group_rss_peak_bytes":0,"peak_members":0,"reaped":0,"ps_reserve_bytes":RESERVE,"child_high_water_bytes":0}
        self.record["status_monitor"]=self.fallback
        base=guard.usage
        def read(pid):
            try:
                return base(pid)
            except PermissionError as exc:
                receipt["read_only_errno"]=exc.errno
                if exc.errno==errno.EACCES:
                    raise PermissionError(errno.EPERM,"Status measurement") from exc
                raise
        with patch.object(guard,"usage",read):
            rc,out,_=capture(["colab-pool","status","--json"],self,True)
        if rc:
            raise SystemExit("colab_pool_status_failed")
        data=json.loads(out)
        h=data["host"]
        receipt["remote"]=[{"state":a["status"],"assignments":a["active_assignments"],"hardware":[s["hardware"] for s in a["sessions"]]} for a in data["accounts"]]
        receipt["reported_available_gib"]=h["ram_available_gb"]
        if len(receipt["remote"])!=2 or h["ram_available_gb"]<9.2:
            raise SystemExit("incomplete_status_or_insufficient_memory")
        controllers={7751:(7750,".venv/bin/python -u -m scripts.run_v6_contrast representation --launch")}
        live=set()
        seen=subprocess.run(["/bin/ps","-ww","-p","7751","-o","pid=,ppid=,pcpu=,command="],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=2)
        if seen.returncode not in (0,1):
            raise SystemExit("controller_probe")
        for line in seen.stdout.splitlines():
            pid,ppid,pcpu,cmd=line.split(None,3)
            if controllers.get(int(pid))!=(int(ppid),cmd.strip()) or float(pcpu)!=0.0:
                raise SystemExit("controller_mismatch_or_active")
            live.add(int(pid))
        if live:
            task=subprocess.run(["/bin/ps","-ww","-p","7843","-o","ppid=,command="],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=2)
            if task.returncode or not task.stdout.strip().startswith("7751 /Users/rohanth/.local/share/uv/tools/google-colab-cli/bin/python /Users/rohanth/.local/bin/colab-pool run --account auto --gpu T4 "):
                raise SystemExit("controller_child_changed")
        receipt["idle_verified_controllers"]=len(live)
        categories=[]
        for item in h["active_compute_procs"]:
            if item["pid"] in {os.getpid(),os.getppid()}:
                continue
            command=item["command"].lower()
            if item["pid"] in live and item["command"].strip()==controllers[item["pid"]][1] and item["cpu_pct"]==0.0:
                category="remote_controller"
            elif re.search(r"llama-server|llama-cli|ollama|vllm|mlx_lm|mlx\.|whisper|ffmpeg|torchrun|diffusers|comfy|pytest|train[_/.]|eval[_/.]|decode_live_asr|[ /]scripts[./]",command):
                category="local_workload"
            else:
                category="other"
            categories.append({"category":category,"rss_mib":item["rss_mb"],"cpu_pct":item["cpu_pct"]})
        receipt["local"]=categories
        print("read-only status",receipt["remote"],"local",categories,"available",h["ram_available_gb"],flush=True)
        if any(item["category"]=="local_workload" for item in categories):
            raise SystemExit("local_workload")
try:
    if sha(root/"tests.json")!="f42ffaa5ce9ceb879f7dc732f87b8838a3d4beb0cccb72e8ce3bbc382dbb51af" or sha(root/"tests.attempt.json")!="94bb79cb1b0c352e1d62d6213eef36109026fc394cf28d47efb24d1a0c54ce17":
        raise SystemExit("prior_refusal_changed")
    registration=root/"capacity.authorization.json"
    records=json.loads(registration.read_bytes())
    receipt["capacity_authorization"]=sha(registration)
    if any(sha(p)!=s for p,s in records["pins"].items()):
        raise SystemExit("changed_approved_registration")
    mon=Watch(limits,end,receipt)
    mon.check()
    if not all(sha(name)==value for name,value in spec["source_sha256"].items()) or sha(shutil.which("colab-pool"))!=spec["local_status_sha256"]:
        raise SystemExit("pinned_source_changed")
    mon.preflight()
    if tests:
        command=spec["commands"]["tests"].split(" -m ",1)[1].split(" </dev/null")[0].split()
        before=os.times()
        rc,out,err=capture([sys.executable,"-B","-S","-m",*command],mon,False)
        after=os.times()
        receipt["test_cpu_s"]=after.children_user+after.children_system-before.children_user-before.children_system
        receipt["test_command"]=spec["commands"]["tests"]
        m=re.search(r"Ran (\d+) tests? in ",err)
        receipt["tests_run"]=int(m[1]) if m else 0
        receipt["failure_names"]=re.findall(r"^(?:FAIL|ERROR): ([A-Za-z0-9_.]+)",err,re.M)
        print("tests",receipt["tests_run"],"exit",rc,"failures",receipt["failure_names"],flush=True)
        if rc or not m or not err.rstrip().endswith("OK") or receipt["tests_run"]==0:
            raise SystemExit("tests_failed")
    else:
        mon.live=False
        if now()<entry:
            with subprocess.Popen(["vm_stat","-c","36","1"],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,text=True) as events:
                try:
                    for line in events.stdout:
                        if line.lstrip()[:1].isdigit():
                            mon.check()
                            if now()>=entry:
                                break
                finally:
                    if events.poll() is None:
                        events.terminate()
        if not entry<=now()<end:
            raise SystemExit("inner_slot")
    mon.check()
    receipt["passed"]=True
except BaseException as exc:
    receipt["passed"]=False
    receipt["blocker"]=str(exc) if isinstance(exc,SystemExit) else type(exc).__name__
    raise
finally:
    receipt["ended"]=now().isoformat()
    freeze(stage+".json",receipt)
    print("external guard",stage,{k:receipt.get(k) for k in ("passed","ended","blocker","max_pressure","min_free_inactive_gib","min_file_backed_gib","min_free_swap_mib","combined_peak_bytes","growth_mib","initial_swapouts","swapouts","stable_s")},flush=True)
if not tests:
    freeze("census.slot.json",{"stage":"census","capacity_authorization":sha(registration),"protocol":expected,"host_clear":True,"approved_utc":[entry.isoformat(),end.isoformat()],"external_status_sha256":sha(root/"capacity.host.json"),"synthetic_tests_sha256":sha(root/"capacity.tests.json")})
    shellenv=dict(os.environ)
    shellenv["HF_HOME"]=str(Path.home()/".cache/huggingface")
    shellenv["HOME"]=str(Path.cwd()/"out/decode/isolated_asr_home_55b601ea")
    print("native census launch",now().isoformat(),flush=True)
    os.execve(sys.executable,[sys.executable,"-B","-u","-m","decode_live_asr_gamma.admission_capacity","census"],shellenv)
