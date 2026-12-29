from inkling_duplex.tick_overlap import TickOverlap


def run_dialogue(args, record, agent, output, shared):
    if (
        args.mode != "call" or args.asr != "stream" or args.replay
        or shared is None or shared is not agent.source
        or args.control != agent.control or args.control not in ("audio", "mix")
    ):
        raise ValueError("Expected a live streaming tone session")
    if args.mic and (args.audit or agent.audit or output is not None or args.out is not None):
        raise ValueError("Microphone mode permits only unrecorded live calls")
    if bool(args.file) == bool(args.mic):
        raise ValueError("Choose exactly one speech source")

    from inkling_duplex.live import MicSource, wake_on_audio
    from scripts import v6_audio_call as call
    from scripts import v6_live as live
    from scripts.v6_dialogue_asr import warmed
    from scripts.v6_dialogue_call import dialogue_voice

    settings = live.Settings(
        speculate=False, end_silence_s=record["profiles"]["batch"]["end_silence_s"]
    )
    source = live.FileSource(args.file, tail_s=12) if args.file else MicSource()
    with TickOverlap(agent) as replies:
        voice = dialogue_voice(live.KokoroOnnxVoice, replies.invalidate, voice="af_heart", speed=1.0)
        with warmed(args.fallback) as recognizer:
            voice.warm()
            parts = live.LiveComponents(
                recognizer, live.SileroStream(), live.StaticTurnEnd(), voice, None, audio_reply=replies
            )
            handoff = {"audio_handoff": wake_on_audio} if args.mic else {}
            with call.calls.open_source(source):
                inputs = call.alignment(live, call.streams(args, record), replies.source)
                adapter = replies.source.checked(inputs["streaming_asr"])
                summary = live.converse(
                    source, settings, "", output, parts, streaming_asr=adapter, **handoff
                )
    return summary | {"tick_overlap": replies.source.counts, "requests": replies.measurements}
