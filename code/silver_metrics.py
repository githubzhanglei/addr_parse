"""Sliding character windows; no data access."""
def windows(text, size=100, stride=50):
    if len(text) <= size:
        return [(0, text)]
    out, start = [], 0
    while True:
        out.append((start, text[start:start + size]))
        if start + size >= len(text):
            return out
        start += stride
