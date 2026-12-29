from __future__ import annotations

import hashlib
from pathlib import Path

from decode_kernels.analysis import valid
from decode_prefill.__main__ import Watch as Base


def sleeping(identity, listing):
    shell = identity["shell"]
    parent = identity["parent"]
    child = identity["child"]
    client = identity["client"]
    chain = [shell, parent, child, client]
    valid(len(set(chain)) == 4 and all(type(pid) is int and pid > 1 for pid in chain), "controller_ids")
    found = {}
    for row in listing.splitlines():
        pid, ppid, group, cpu, state, command = row.split(None, 5)
        valid(hashlib.sha256(command.strip().encode()).hexdigest() == identity["command_sha256"].get(pid),
              "controller_command_pin")
        pid = int(pid)
        valid(pid in chain and pid not in found and int(group) == shell
              and float(cpu) == 0 and state[0] in "IS", "controller_active_or_foreign")
        if pid == shell:
            valid(int(ppid) == identity["shell_parent"] and Path(command.split()[0]).name.lstrip("-") == "zsh",
                  "controller_shell")
        else:
            valid(int(ppid) == chain[chain.index(pid) - 1], "controller_parent")
        if pid == parent:
            valid(command.strip() == identity["command"], "controller_command")
        if pid in (child, client):
            prefix = identity["child_prefix" if pid == child else "client_prefix"].split()
            session_flag = "--session" if pid == child else "-s"
            args = command.split()
            valid(args[:len(prefix)] == prefix and args.count(session_flag) == 1
                  and args[args.index(session_flag) + 1] == identity["session"], "controller_session")
        found[pid] = command.strip()
    valid(not found or set(found) == set(chain), "partial_chain")
    return found


class Watch(Base):
    def verify_remote(self, stage):
        identity, = self.identities
        pids = ",".join(str(identity[k]) for k in ("shell", "parent", "child", "client"))
        output, errors = self.capture(stage, ["/bin/ps", "-ww", "-p", pids, "-o",
                                               "pid=,ppid=,pgid=,pcpu=,state=,command="], 3)
        valid(not errors.strip(), "controller_diagnostics")
        verified = sleeping(identity, output)
        self.record[stage + "_chain"] = sorted(verified)
        self.record[stage + "_verified"] = self.record[stage + "_clients"] = int(bool(verified))
        return verified
