"""Cost estimates for a single grouped weight frame consumed in parallel."""
import math


def _number(value, *, positive):
    if type(value) not in (float, int):
        return None
    try:
        bounded = math.isfinite(value)
    except OverflowError:
        return None
    if not bounded or value < 0 or (positive and value == 0):
        return None
    return value


def inputs(offers, step, window):
    """Only finite, internally consistent observations can authorize compression."""
    safe = []
    valid = True
    for supplied in offers:
        source = supplied if isinstance(supplied, dict) else {}
        rate = _number(source.get("rate"), positive=True)
        latest = _number(source.get("latest_rate"), positive=True)
        elapsed = _number(source.get("sample_s"), positive=True)
        decode = _number(source.get("decode_s"), positive=False)
        phase = source.get("sample_phase")
        count = source.get("sample_bytes")
        phase = phase if type(phase) is int and 0 <= phase <= step else None
        count = count if type(count) is int and 0 < count <= 2**63-1 else None
        previous = source.get("predecessor")
        safe.append(dict(available=source.get("available") is True,
                         predecessor=previous if isinstance(previous, str) else None,
                         rate=rate, latest_rate=latest, decode_s=decode,
                         sample_bytes=count, sample_phase=phase, sample_s=elapsed))
        valid = valid and (None not in (rate, latest, elapsed, decode, phase, count)
                           and 0 < step-phase <= window and rate >= latest
                           and math.isclose(count / elapsed, latest, rel_tol=1e-9))
    return safe, valid


def prediction(size, saved, encode_s, offers, margin, decoder_rate):
    if saved <= 0 or saved > size or not math.isfinite(encode_s) or encode_s < 0:
        return None
    charged = size - saved  # compressed payload plus the unchanged 256-byte allowance
    rates = [o["rate"] for o in offers]
    budgets = [max(o["decode_s"], size / decoder_rate) for o in offers]
    raw = [size/r for r in rates]
    delta = [encode_s + charged/r + d for r, d in zip(rates, budgets)]
    guarded = [margin*(encode_s+d) + charged/r for r, d in zip(rates, budgets)]
    if not all(math.isfinite(t) for t in (*raw, *delta, *guarded)):
        return None
    ri = max(range(len(raw)), key=raw.__getitem__)
    di = max(range(len(delta)), key=delta.__getitem__)
    gi = max(range(len(guarded)), key=guarded.__getitem__)
    return dict(raw_bytes=size, charged_delta_bytes=charged, encode_s=encode_s, rates_Bps=rates,
                decode_budgets_s=budgets, raw_by_host_s=raw, delta_by_host_s=delta,
                guarded_delta_by_host_s=guarded, raw_host=ri, delta_host=di, guarded_delta_host=gi,
                raw_s=raw[ri], delta_s=delta[di], guarded_delta_s=guarded[gi],
                margin=margin, wins=guarded[gi]<raw[ri])


def choose(link, step, data, offers, frame, evidence, *, margin, decoder_rate, cooldown, clock, errors):
    def evaluate(saved, encode_s, source):
        result = prediction(len(data), saved, encode_s, offers, margin, decoder_rate)
        evidence[source] = result
        return result is not None and result["wins"]

    if link._previous_cost is not None and not evaluate(*link._previous_cost, "previous"):
        link._retry_at = step + cooldown
        link._previous_cost = None
        return "previous_cost", data, 0.

    started = clock()
    try:
        header, blob = link._compress(data)
    except errors:
        elapsed = clock()-started
        reason = "encoder_fallback"
    else:
        elapsed = clock()-started
        saved = len(data)-len(blob)-256
        if evaluate(saved, elapsed, "current"):
            frame.update(header)
            link._previous_cost = saved, elapsed
            return "saved_time", blob, elapsed
        reason = "insufficient_saving"
    link._retry_at = step + cooldown
    link._previous_cost = None
    return reason, data, elapsed
