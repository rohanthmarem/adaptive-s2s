def contrasts(scale, distillation):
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
    return pairs
