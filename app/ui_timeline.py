"""Fixed waveform and scrollable speaker tracks for the session timeline."""
from collections import defaultdict
from functools import lru_cache
from itertools import groupby

from app import ui_theme as theme
from app.models import RATE
from app.tracking import UNKNOWN_SPEAKER


def caption_time(sample: int, *, clock: bool = False) -> str:
    minutes, seconds = divmod(sample // RATE, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}" if hours or clock else f"{minutes:02}:{seconds:02}"


def speaker_color(speaker: str) -> int:
    return (ord(speaker) - ord("A")) % len(theme.PALETTE) if speaker != UNKNOWN_SPEAKER else 0


class AudioPeaks:
    """Keep a bounded waveform with speaker activity in the same time buckets."""

    def __init__(self):
        self.samples_per_peak = RATE // 10
        self.values: list[float] = []
        self.speakers: list[int] = []
        self.end = 0

    def reserve(self, sample: int) -> None:
        self.end = max(self.end, sample + 1)
        while sample // self.samples_per_peak >= 1200:
            levels = zip(self.values[::2], self.values[1::2] + [0.0])
            masks = zip(self.speakers[::2], self.speakers[1::2] + [0])
            self.values = [max(left, right) for left, right in levels]
            self.speakers = [left | right for left, right in masks]
            self.samples_per_peak *= 2
        missing = sample // self.samples_per_peak + 1 - len(self.values)
        self.values.extend([0.0] * missing)
        self.speakers.extend([0] * missing)

    def update(self, sample: int, peak: float) -> None:
        self.reserve(sample)
        index = sample // self.samples_per_peak
        self.values[index] = max(self.values[index], peak)

    def activity(self, start: int, end: int, speakers: tuple[str, ...]) -> None:
        if end <= start:
            return
        mask = sum(1 << (26 if speaker == UNKNOWN_SPEAKER else ord(speaker) - ord("A")) for speaker in set(speakers))
        self.reserve(end - 1)
        for index in range(start // self.samples_per_peak, (end - 1) // self.samples_per_peak + 1):
            self.speakers[index] |= mask

    def speaker_intervals(self):
        start = 0
        for mask, buckets in groupby(self.speakers):
            end = start + sum(1 for _ in buckets) * self.samples_per_peak
            for index in range(mask.bit_length()):
                if mask & (1 << index):
                    speaker = UNKNOWN_SPEAKER if index == 26 else chr(ord("A") + index)
                    yield speaker, start, min(end, self.end)
            start = end


@lru_cache(maxsize=256)
def waveform_color(mask: int) -> str:
    colors = [theme.PALETTE[index % len(theme.PALETTE)][0] for index in range(26) if mask & (1 << index)]
    if not colors:
        return "#66839e"
    if len(colors) == 1:
        return colors[0]
    rgb = [round(sum(int(color[channel:channel + 2], 16) for color in colors) / len(colors))
           for channel in (1, 3, 5)]
    return "#{:02x}{:02x}{:02x}".format(*(round(value * 0.85 + 255 * 0.15) for value in rgb))


def draw_timeline(waveform, canvas, transcript, elapsed: int, peaks: AudioPeaks) -> None:
    waveform.delete("all")
    canvas.delete("all")
    width = min(waveform.winfo_width(), canvas.winfo_width())
    if width < 240:
        return
    end = max(elapsed, peaks.end, 1)
    left, right = 184, width - 22
    track_width = right - left
    for step in range(5):
        x = left + track_width * step / 4
        anchor = "w" if step == 0 else "e" if step == 4 else "center"
        waveform.create_text(x, 12, text=caption_time(end * step // 4), anchor=anchor,
                             fill=theme.MUTED, font=(theme.FONT, 9))
    waveform.create_line(left, 38, right, 38, fill=theme.BORDER)
    for index, peak in enumerate(peaks.values):
        if peak > 0:
            x = left + track_width * min(1, index * peaks.samples_per_peak / end)
            height = 12 * min(1, peak ** 0.5)
            waveform.create_line(x, 38 - height, x, 38 + height, fill=waveform_color(peaks.speakers[index]))

    tracks = defaultdict(list)
    for speaker, start, stop in peaks.speaker_intervals():
        start_x = left + int(track_width * start / end)
        end_x = min(right, max(start_x + 2, left + round(track_width * stop / end)))
        segments = tracks[speaker]
        if segments and start_x <= segments[-1][1] + 1:
            segments[-1] = (segments[-1][0], max(segments[-1][1], end_x))
        else:
            segments.append((start_x, end_x))
    speakers = sorted(tracks.keys() | transcript.speaker_seconds.keys())
    for row, speaker in enumerate(speakers):
        y = 8 + row * 22
        color, _ = theme.PALETTE[speaker_color(speaker)]
        label = f"화자 {transcript.speaker_label(speaker)}"
        total = transcript.speaker_seconds.get(speaker, 0)
        canvas.create_text(10, y + 5, text=(label[:11] + "…") if len(label) > 12 else label,
                           anchor="w", fill=color, font=(theme.FONT, 9, "bold"))
        canvas.create_text(left - 10, y + 5, text=caption_time(round(total * RATE)), anchor="e",
                           fill=theme.MUTED, font=(theme.FONT, 9))
        canvas.create_rectangle(left, y, right, y + 10, fill=theme.CONTROL, width=0)
        for start_x, end_x in tracks.get(speaker, ()):
            canvas.create_rectangle(start_x, y, end_x, y + 10, fill=color, width=0)
    canvas.configure(scrollregion=(0, 0, width, 9 + 22 * len(speakers)))
