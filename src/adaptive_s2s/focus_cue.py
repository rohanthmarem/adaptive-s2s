from numbers import Integral


def peak(codes):
    best, second, index = 0, 0, None
    for i, code in enumerate(codes):
        if not isinstance(code, Integral) or isinstance(code, bool) or not 0 <= code <= 255:
            raise ValueError("Expected byte-sized word codes")
        if code > best:
            index, best, second = i, int(code), best
        elif code > second:
            second = int(code)
    return None if not second else (index, best - second)
