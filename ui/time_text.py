"""Time label formatting used by the startup shell and player."""

def clock_text(ms):
    seconds = max(0, int(ms) // 1000)
    minutes, s = divmod(seconds, 60)
    return f'{minutes // 60}:{minutes % 60:02d}:{s:02d}' if minutes >= 60 else f'{minutes}:{s:02d}'
