PROFILES = {"L4": "bfloat16", "T4": "float16"}


def profile(requested):
    if requested not in PROFILES:
        raise ValueError("Unregistered Qwen accelerator")
    return {"requested": requested, "compute": PROFILES[requested]}


def check(hardware, name, bf16):
    requested = hardware.get("requested")
    if hardware != profile(requested) or requested not in name.split():
        raise ValueError("Qwen accelerator or computation changed")
    if hardware["compute"] == "bfloat16" and not bf16:
        raise ValueError("Unavailable bfloat16 computation")
    return hardware["compute"]


def matched(record):
    hardware = record["hardware"]
    check(hardware, record["device"], True)
    return hardware["requested"]
