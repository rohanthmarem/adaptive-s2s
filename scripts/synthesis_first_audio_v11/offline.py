from __future__ import annotations

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


@contextmanager
def text_modules():
    import inkling_duplex
    import scripts

    imports = {
        name: ModuleType(name)
        for name in (
            "numpy", "soundfile", "scripts.run_v6_reply", "scripts.v6_prosem",
            "scripts.v6_reply_data", "scripts.v6_reply_corpus",
            "inkling_duplex.delivery_tokens", "inkling_duplex.qwen_audio_bridge",
        )
    }
    imports["torch"] = SimpleNamespace(inference_mode=lambda: lambda function: function)
    imports["scripts.v6_reply_corpus"].PLAN = {}
    tokens = imports["inkling_duplex.delivery_tokens"]
    tokens.DELIVERIES = ("neutral", "happy", "sad", "frustrated", "sarcastic")
    tokens.SLOTS = 8
    bridge = imports["inkling_duplex.qwen_audio_bridge"]
    bridge.QWEN35_AUDIO_START_ID = 248070
    bridge.QWEN35_AUDIO_PAD_ID = 248076
    bridge.QWEN35_AUDIO_END_ID = 248071
    with patch.dict(vars(scripts)), patch.dict(vars(inkling_duplex)), patch.dict(sys.modules, imports):
        from inkling_duplex.apple_generation import greedy_ids
        from inkling_duplex.spoken_history import Exchange, HeardHistory
        from scripts.v6_reply import decode

        yield SimpleNamespace(
            greedy=greedy_ids, exchange=Exchange, history=HeardHistory, decode=decode
        )
