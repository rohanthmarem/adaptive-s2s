def contrasts(scale, distillation, depth=None):
    comparisons = distillation["comparisons"]
    guided, resume = comparisons["primary"]
    second, base = comparisons["secondary"]
    if (second != guided or base != distillation["reference"]
            or set(distillation["continuation"]["runs"]) != {guided, resume}
            or len({guided, resume, base}) != 3):
        raise ValueError("Missing the matched continuation control")
    pairs = {child: (child, parent) for child, parent in scale["parents"].items()}
    guided, resume, base = (name + "_pretrained" for name in (guided, resume, base))
    pairs[resume] = (resume, base)
    pairs[guided] = (guided, resume)
    pairs["guided_vs_initial"] = (guided, base)
    if depth is not None:
        more, same = depth["runs"]["primary"]
        if (depth["runs"]["reference"] != depth["parent"]
                or set(depth["variants"]) != {more, same} or not depth["variants"][more]["insert_after"]
                or depth["variants"][same]["insert_after"]):
            raise ValueError("Missing the matched depth control")
        larger, continued, parent = (key + "_pretrained" for key in (more, same, depth["parent"]))
        pairs[larger] = (larger, continued)
        pairs[continued] = (continued, parent)
        pairs[more + "_vs_initial"] = (larger, parent)
    return pairs
