#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from datetime import timedelta
from pathlib import Path
from typing import Any, List, Optional, Tuple
import srt
from loguru import logger


def detect_sermon_window(
    items_all,
    min_minutes: float = 10.0,
    bin_sec: float = 60.0,
    min_words_per_bin: int = 45,
    max_gap_bins: int = 1,
) -> Optional[Tuple[float, float]]:
    """Detect the main continuous sermon speech block in a full-service transcript.

    Uses per-minute word density to separate continuous preaching from worship
    songs, silence gaps, and short announcements. Returns (start_sec, end_sec)
    aligned to subtitle boundaries, or None if no qualifying block is found.
    """
    if not items_all:
        return None

    total_end = float(items_all[-1][0].end.total_seconds())
    if total_end <= 0:
        return None

    num_bins = int(total_end // bin_sec) + 1
    word_counts = [0] * num_bins
    for it, txt in items_all:
        mid = (it.start.total_seconds() + it.end.total_seconds()) / 2.0
        b = min(num_bins - 1, max(0, int(mid // bin_sec)))
        word_counts[b] += len(str(txt).split())

    active = [count >= min_words_per_bin for count in word_counts]

    # Bridge brief pauses (e.g., scripture lookup or prayer) up to max_gap_bins.
    bridged = list(active)
    i = 0
    while i < num_bins:
        if not bridged[i]:
            j = i
            while j < num_bins and not bridged[j]:
                j += 1
            if i > 0 and j < num_bins and (j - i) <= max_gap_bins:
                for k in range(i, j):
                    bridged[k] = True
            i = j
        else:
            i += 1

    best_span: Optional[Tuple[int, int]] = None
    best_len = 0
    start_idx: Optional[int] = None
    for idx, is_speech in enumerate(bridged):
        if is_speech and start_idx is None:
            start_idx = idx
        elif not is_speech and start_idx is not None:
            length = idx - start_idx
            if length > best_len:
                best_len = length
                best_span = (start_idx, idx)
            start_idx = None
    if start_idx is not None:
        length = num_bins - start_idx
        if length > best_len:
            best_len = length
            best_span = (start_idx, num_bins)

    if best_span is None:
        return None

    raw_start = best_span[0] * bin_sec
    raw_end = min(total_end, best_span[1] * bin_sec)
    if (raw_end - raw_start) < (min_minutes * 60.0):
        return None

    # Snap to actual subtitle boundaries inside the detected block.
    matching = [
        it
        for it, _txt in items_all
        if it.end.total_seconds() > raw_start and it.start.total_seconds() < raw_end
    ]
    if not matching:
        return None
    return (
        float(matching[0].start.total_seconds()),
        float(matching[-1].end.total_seconds()),
    )


def chunk_transcript_lines(
    lines: List[str], max_chars: int, overlap_chars: int = 0
) -> List[str]:
    """Split transcript lines into chunks without cutting mid-line or mid-timestamp.

    When overlap_chars > 0, trailing lines from the previous chunk are carried
    over so narrative arcs straddling chunk boundaries stay intact.
    """
    clean_lines = [line for line in lines if line]
    if not clean_lines:
        return []
    if max_chars <= 0:
        return ["\n".join(clean_lines)]

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for line in clean_lines:
        line_len = len(line) + (1 if current else 0)
        if current and (current_len + line_len) > max_chars:
            chunks.append("\n".join(current))
            if overlap_chars > 0:
                overlap: List[str] = []
                overlap_len = 0
                # Carry over trailing lines up to overlap_chars, keeping strictly
                # fewer than all lines so chunking always makes forward progress.
                for prev_line in reversed(current[1:]):
                    add_len = len(prev_line) + (1 if overlap else 0)
                    if overlap and (overlap_len + add_len) > overlap_chars:
                        break
                    if (overlap_len + add_len) + len(line) + 1 > max_chars:
                        break
                    overlap.append(prev_line)
                    overlap_len += add_len
                overlap.reverse()
                current = overlap
                current_len = overlap_len
            else:
                current = []
                current_len = 0

        current.append(line)
        current_len += len(line) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append("\n".join(current))
    return chunks


def filter_sermon_items(items, start_sec: float, end_sec: float):
    """Keep only subtitles overlapping the requested sermon window.

    Subtitles are clipped to the window so the exported SRT is valid and
    contains only the processed sermon section.
    """
    filtered = []
    for it, txt in items:
        s = max(it.start.total_seconds(), start_sec)
        e = min(it.end.total_seconds(), end_sec)
        if e > s:
            filtered.append(
                (
                    srt.Subtitle(
                        index=len(filtered) + 1,
                        start=timedelta(seconds=s),
                        end=timedelta(seconds=e),
                        content=txt,
                    ),
                    txt,
                )
            )
    return filtered


class SubtitleProcessor:
    """
    Klasse für die Verarbeitung von Transkriptionsdaten und die Generierung von Untertiteln.
    """

    def __init__(self):
        pass

    def fmt_ass_time(self, seconds: float) -> str:
        total_cs = int(round(max(0.0, float(seconds)) * 100))
        h, rem = divmod(total_cs, 360_000)
        m, rem = divmod(rem, 6_000)
        s, cs = divmod(rem, 100)
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    def snap_start_to_json_word(
        self, json_path: Path, approximate_start: float, window: float = 0.5
    ) -> float:
        if not json_path or not json_path.exists():
            return approximate_start
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            candidates = []
            for seg in data.get("segments", []):
                if seg["end"] < (approximate_start - window):
                    continue
                if seg["start"] > (approximate_start + window):
                    break
                for w in seg.get("words", []):
                    diff = abs(w["start"] - approximate_start)
                    if diff <= window:
                        candidates.append((diff, w["start"]))

            if candidates:
                candidates.sort(key=lambda x: x[0])
                best_diff, best_start = candidates[0]
                if best_diff < 0.3:
                    adjusted_start = max(0, best_start - 0.05)
                    logger.info(
                        f"   [Timing Fix] Snap: {approximate_start:.2f}s -> {adjusted_start:.2f}s"
                    )
                    return adjusted_start
                else:
                    logger.info(
                        f"   [Timing] Snap abgelehnt (Diff {best_diff:.2f}s zu groß). Nutze SRT-Zeit: {approximate_start:.2f}s"
                    )

        except Exception as e:
            logger.warning(f"Warnung beim Time-Snapping: {e}")

        return approximate_start

    def generate_karaoke_ass(
        self,
        json_path: Path,
        start_abs: float,
        duration: float,
        out_ass: Path,
        margin_v: int = 440,
        margin_l: int = 120,
        margin_r: int = 160,
        font_name: str = "Montserrat",
        font_size: int = 68,
        max_words: int = 4,
        max_chars: int = 34,
        pause_split_sec: float = 0.7,
    ):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        events = []
        COL_YELLOW = "&H0000FFFF&"
        COL_WHITE = "&H00FFFFFF&"

        header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 1
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},&H0000FFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,{margin_l},{margin_r},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

        clip_end_abs = start_abs + duration
        all_words = []
        for seg in data.get("segments", []):
            seg_words = [
                w
                for w in seg.get("words", [])
                if w.get("start") is not None and w.get("end") is not None
            ]
            if seg_words:
                for w in seg_words:
                    if w["end"] > start_abs and w["start"] < clip_end_abs:
                        w_clean = w.copy()
                        if w_clean["start"] < start_abs:
                            w_clean["start"] = start_abs
                        if w_clean["end"] > clip_end_abs:
                            w_clean["end"] = clip_end_abs
                        all_words.append(w_clean)
            else:
                # Fallback für Segmente ohne WhisperX-Wort-Alignment (z. B. Zahlen/Fremdwörter)
                seg_start = seg.get("start")
                seg_end = seg.get("end")
                seg_text = str(seg.get("text", "")).strip()
                if (
                    seg_start is not None
                    and seg_end is not None
                    and seg_text
                    and float(seg_end) > start_abs
                    and float(seg_start) < clip_end_abs
                ):
                    tokens = seg_text.split()
                    s0 = max(float(seg_start), start_abs)
                    e0 = min(float(seg_end), clip_end_abs)
                    if tokens and e0 > s0:
                        weights = [max(1, len(t)) for t in tokens]
                        total_w = float(sum(weights))
                        acc = s0
                        for k, tok in enumerate(tokens):
                            tok_end = (
                                e0
                                if k == len(tokens) - 1
                                else min(e0, s0 + (e0 - s0) * (sum(weights[: k + 1]) / total_w))
                            )
                            all_words.append({"word": tok, "start": acc, "end": max(acc, tok_end)})
                            acc = tok_end

        if not all_words:
            logger.warning("   -> Warnung: Keine Wörter im Zeitraum gefunden.")
            return

        chunks = []
        current_chunk = []
        current_chars = 0

        for i, w in enumerate(all_words):
            word_text = w["word"].strip()
            if not word_text:
                continue

            # Sprechpause >= pause_split_sec trennt Chunks, damit kein Wort in der Stille einfriert
            if current_chunk and (w["start"] - current_chunk[-1]["end"]) >= pause_split_sec:
                chunks.append(current_chunk)
                current_chunk = []
                current_chars = 0

            projected_chars = current_chars + len(word_text) + (1 if current_chunk else 0)
            if current_chunk and (len(current_chunk) >= max_words or projected_chars > max_chars):
                chunks.append(current_chunk)
                current_chunk = []
                current_chars = 0

            current_chunk.append(w)
            current_chars += len(word_text) + (1 if len(current_chunk) > 1 else 0)
            is_punctuation = word_text.endswith((".", "!", "?", ",", ":"))

            if (
                len(current_chunk) >= max_words
                or (is_punctuation and len(current_chunk) >= 2)
                or i == len(all_words) - 1
            ):
                chunks.append(current_chunk)
                current_chunk = []
                current_chars = 0

        if current_chunk:
            chunks.append(current_chunk)

        event_count = 0

        for current_idx, chunk in enumerate(chunks):
            if not chunk:
                continue

            chunk_end_abs = chunk[-1]["end"]
            chunk_end_rel = min(duration, max(0.0, chunk_end_abs - start_abs))

            if current_idx < len(chunks) - 1:
                next_start_abs = chunks[current_idx + 1][0]["start"]
                next_start_rel = min(duration, max(0.0, next_start_abs - start_abs))
                if 0.0 <= (next_start_rel - chunk_end_rel) < pause_split_sec:
                    chunk_end_rel = next_start_rel

            for i, w in enumerate(chunk):
                w_start_rel = max(0.0, w["start"] - start_abs)
                w_end_rel = min(duration, max(w_start_rel, w["end"] - start_abs))
                if i < len(chunk) - 1:
                    next_w_start = min(duration, max(0.0, chunk[i + 1]["start"] - start_abs))
                    hl_end_rel = min(next_w_start, w_end_rel + 0.35)
                else:
                    hl_end_rel = min(chunk_end_rel, w_end_rel + 0.35)

                line_str = ""
                for j, other_w in enumerate(chunk):
                    txt = self._escape_ass_text(other_w["word"].strip())
                    if j == i:
                        line_str += f"{{\\c{COL_YELLOW}}}{txt} "
                    else:
                        line_str += f"{{\\c{COL_WHITE}}}{txt} "

                event_start = w_start_rel
                if hl_end_rel <= event_start:
                    hl_end_rel = min(duration, event_start + 0.1)
                if hl_end_rel <= event_start:
                    continue

                events.append(
                    f"Dialogue: 0,{self.fmt_ass_time(event_start)},{self.fmt_ass_time(hl_end_rel)},Default,,0,0,0,,{line_str.strip()}"
                )
                event_count += 1

        with open(out_ass, "w", encoding="utf-8") as f:
            f.write(header + "\n".join(events))
        logger.info(f"   -> {event_count} Karaoke-Events erstellt (Präzisions-Modus).")

    @staticmethod
    def _escape_ass_text(text: str) -> str:
        return (
            text.replace("\\", r"\\")
            .replace("{", r"\{")
            .replace("}", r"\}")
        )

    def write_clipped_srt(
        self, srt_path: Path, start_abs: float, duration: float, out_srt: Path
    ) -> Optional[Path]:
        """Write a clip-relative SRT file rebased to 00:00:00 for FFmpeg -ss input seeking."""
        if not srt_path or not srt_path.exists():
            return None
        clip_end_abs = start_abs + duration
        rebased: List[srt.Subtitle] = []
        for sub in self.load_srt_file(srt_path):
            s_sec = sub.start.total_seconds()
            e_sec = sub.end.total_seconds()
            if e_sec <= start_abs or s_sec >= clip_end_abs:
                continue
            rel_start = max(0.0, s_sec - start_abs)
            rel_end = min(duration, e_sec - start_abs)
            if rel_end <= rel_start:
                continue
            rebased.append(
                srt.Subtitle(
                    index=len(rebased) + 1,
                    start=timedelta(seconds=rel_start),
                    end=timedelta(seconds=rel_end),
                    content=sub.content,
                )
            )
        if not rebased:
            return None
        out_srt.write_text(srt.compose(rebased), encoding="utf-8")
        return out_srt

    def load_srt_file(self, srt_path: Path) -> List[srt.Subtitle]:
        return list(srt.parse(srt_path.read_text(encoding="utf-8")))

    def find_smart_end(
        self, srt_items: List[srt.Subtitle], start_sec: float, min_dur: float = 18.0, max_dur: float = 60.0
    ) -> float:
        """Findet das nächste logische Satzende im SRT für einen Smart Cut."""
        import re
        end_sec = start_sec + 20.0 # Fallback
        for it in srt_items:
            s_end = it.end.total_seconds()
            if s_end > start_sec + min_dur:
                if re.search(r"[.!?]", it.content):
                    return s_end
            if s_end > start_sec + max_dur:
                return s_end
        return end_sec

    def load_words_from_json(self, json_path: Path) -> List[dict]:
        """Extract the flat word list from a WhisperX JSON file."""
        if not json_path or not json_path.exists():
            return []
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"Warnung beim Laden der Wortliste: {e}")
            return []

        words = []
        for seg in data.get("segments", []):
            words.extend(seg.get("words", []))
        if not words:
            words = data.get("words", [])
        words = [
            w for w in words
            if w.get("start") is not None and w.get("end") is not None
        ]
        words.sort(key=lambda w: float(w["start"]))
        return words

    def find_prosodic_smart_end(
        self,
        words: list[dict],
        start_sec: float,
        min_dur: float = 18.0,
        max_dur: float = 55.0,
        min_pause_sec: float = 0.35,
        ideal_dur: Optional[float] = None,
    ) -> float:
        """Find a sentence boundary using punctuation, pauses, and target clip length."""
        if not words:
            return start_sec + max_dur

        target_center = (
            float(ideal_dur)
            if ideal_dur is not None
            else (min_dur + max_dur) / 2.0
        )
        forbidden_next = {"aber", "doch", "allerdings", "denn", "weil", "obwohl", "sondern", "und"}
        best_end = None
        best_score = -1.0

        for i, w in enumerate(words):
            w_end = w.get("end", 0.0)
            dur = w_end - start_sec
            if dur < min_dur:
                continue
            if dur > max_dur:
                break

            text = w.get("word", "").strip()
            if not text.endswith((".", "!", "?")):
                continue

            next_word = words[i + 1] if i + 1 < len(words) else None
            pause = (next_word["start"] - w_end) if next_word and "start" in next_word else 1.0
            next_clean = next_word.get("word", "").strip().lower().strip(",.!?") if next_word else ""

            if next_clean in forbidden_next:
                continue

            # Prefer longer pauses and target clip lengths around target_center
            pause_score = min(pause / min_pause_sec, 3.0)
            length_penalty = abs(dur - target_center) * 0.04
            score = pause_score - length_penalty

            if pause >= min_pause_sec and score > best_score:
                best_score = score
                best_end = w_end

        if best_end is not None:
            return min(best_end + 0.25, start_sec + max_dur)

        # Secondary fallback: last sentence-ending word inside [min_dur, max_dur] even with shorter pause
        last_punct_end = None
        for w in words:
            w_end = w.get("end", 0.0)
            dur = w_end - start_sec
            if dur < min_dur:
                continue
            if dur > max_dur:
                break
            if str(w.get("word", "")).strip().endswith((".", "!", "?")):
                last_punct_end = w_end
        if last_punct_end is not None:
            return min(last_punct_end + 0.20, start_sec + max_dur)

        return min(start_sec + max_dur, words[-1].get("end", start_sec + max_dur))

    def snap_end_to_speech_pause(
        self,
        words: List[dict],
        chosen_end: float,
        start_sec: float,
        min_duration: float,
        max_duration: float,
        tolerance: float = 2.5,
        min_pause_sec: float = 0.35,
    ) -> float:
        """Snap a chosen clip end to a nearby word end followed by a real speech pause."""
        if not words:
            return chosen_end

        words = sorted(words, key=lambda w: float(w.get("start", 0.0) or 0.0))
        effective_min = start_sec + min_duration
        effective_max = start_sec + max_duration
        search_min = max(effective_min, chosen_end - tolerance)
        search_max = min(effective_max, chosen_end + tolerance)

        candidates = []
        for i, w in enumerate(words):
            try:
                w_end = float(w["end"])
            except (KeyError, TypeError, ValueError):
                continue

            if w_end < search_min or w_end > search_max:
                continue

            next_word = words[i + 1] if i + 1 < len(words) else None
            if next_word is not None:
                try:
                    next_start = float(next_word["start"])
                except (KeyError, TypeError, ValueError):
                    next_start = w_end
                pause = next_start - w_end
            else:
                pause = 1.0

            if pause < min_pause_sec:
                continue

            word_text = str(w.get("word", "")).strip()
            has_punctuation = word_text.endswith((".", "!", "?"))
            distance = abs(w_end - chosen_end)

            # Prefer punctuation, longer pauses, and closeness to the chosen end.
            score = (
                (1.0 if has_punctuation else 0.0)
                + min(pause, 1.0)
                - distance * 0.1
            )
            candidates.append((score, w_end))

        if not candidates:
            return chosen_end

        candidates.sort(key=lambda item: item[0], reverse=True)
        return min(candidates[0][1] + 0.15, effective_max)

    def snap_start_to_sentence_begin(
        self,
        words: List[dict],
        approx_start_sec: float,
        search_window: float = 3.0,
        min_pause: float = 0.30,
    ) -> float:
        """Snap a chosen clip start to a nearby clean sentence beginning."""
        if not words:
            return approx_start_sec

        words = sorted(words, key=lambda w: float(w.get("start", 0.0) or 0.0))
        search_min = max(0.0, approx_start_sec - search_window)
        search_max = approx_start_sec + search_window

        candidates = []
        for i, w in enumerate(words):
            try:
                w_start = float(w["start"])
            except (KeyError, TypeError, ValueError):
                continue

            if w_start < search_min or w_start > search_max:
                continue

            current_text = str(w.get("word", "")).strip()
            if not current_text:
                continue

            current_clean = current_text.strip(",.!?").lower()
            starts_upper = current_text[0].isupper()
            not_conjunction = current_clean not in {
                "und",
                "aber",
                "denn",
                "weil",
                "oder",
            }

            if i == 0:
                pause = 1.0
                has_punctuation = False
                is_first = True
            else:
                prev = words[i - 1]
                try:
                    prev_end = float(prev["end"])
                except (KeyError, TypeError, ValueError):
                    prev_end = w_start

                pause = w_start - prev_end
                if pause < min_pause:
                    continue

                prev_text = str(prev.get("word", "")).strip()
                has_punctuation = prev_text.endswith((".", "!", "?"))
                is_first = False

            distance = abs(w_start - approx_start_sec)
            score = (
                (3.0 if has_punctuation else 0.0)
                + (2.0 if starts_upper and not_conjunction else 0.0)
                + min(pause, 1.0)
                - distance * 0.3
                + (1.0 if is_first else 0.0)
            )
            candidates.append((score, w_start))

        if not candidates:
            return approx_start_sec

        candidates.sort(key=lambda item: item[0], reverse=True)
        best_start = candidates[0][1]
        return max(0.0, best_start - 0.10)

    def trim_leading_fillers(
        self,
        words: List[dict],
        start_sec: float,
        max_shift_sec: float = 2.5,
    ) -> float:
        """Advance clip start past spoken German filler words (e.g. 'Und', 'Ähm', 'Also')."""
        if not words:
            return start_sec

        fillers = {
            "und",
            "aber",
            "denn",
            "also",
            "äh",
            "ähm",
            "ehm",
            "ja",
            "so",
            "nun",
            "okay",
            "ok",
            "genau",
            "halt",
        }
        sorted_words = sorted(words, key=lambda w: float(w.get("start", 0.0) or 0.0))
        limit = start_sec + max_shift_sec

        skipped_any = False
        for w in sorted_words:
            try:
                w_start = float(w["start"])
                w_end = float(w["end"])
            except (KeyError, TypeError, ValueError):
                continue

            if w_end <= start_sec:
                continue
            if w_start > limit:
                break

            clean_word = str(w.get("word", "")).strip().strip(",.;:!?\"'»«()").lower()
            if not clean_word:
                continue

            if clean_word in fillers:
                skipped_any = True
                continue

            if skipped_any:
                return max(start_sec, w_start - 0.05)
            return start_sec

        return start_sec

    def correct_clip_words(
        self,
        words: List[dict],
        llm: Any,
        glossary: Optional[List[str]] = None,
    ) -> List[dict]:
        """Run a 1:1 token-count-locked LLM spell check for biblical/theological terms.

        Preserves every word timestamp intact; returns the original list unchanged
        if the LLM fails or changes the token count.
        """
        if not words or llm is None:
            return words

        originals = [str(w.get("word", "")).strip() for w in words]
        glossary_hint = (
            f"Bekannte Begriffe/Namen: {', '.join(glossary)}\n"
            if glossary
            else ""
        )
        sys_p = (
            "Du bist Lektor für deutsche Predigt-Untertitel. "
            "Korrigiere ausschließlich offensichtliche Transkriptionsfehler bei "
            "biblischen Namen, Bibelbüchern und Eigennamen. "
            "Antworte strikt als JSON-Objekt {\"words\": [...]} mit EXAKT derselben Wortanzahl."
        )
        user_p = (
            f"{glossary_hint}"
            f"Korrigiere diese {len(originals)} Wörter (EXAKT {len(originals)} Einträge zurückgeben):\n"
            f"{json.dumps({'words': originals}, ensure_ascii=False)}"
        )

        try:
            raw = llm.chat_json(sys_p, user_p, temp=0.0)
            if not raw:
                return words
            parsed = json.loads(raw)
            corrected = parsed.get("words") if isinstance(parsed, dict) else parsed
            if not isinstance(corrected, list) or len(corrected) != len(words):
                logger.warning(
                    "Spell-Correction verworfen: Wortanzahl stimmt nicht exakt überein."
                )
                return words
            updated = []
            for w, new_text in zip(words, corrected):
                item = w.copy()
                cleaned = str(new_text).strip()
                item["word"] = cleaned if cleaned else w.get("word", "")
                updated.append(item)
            return updated
        except Exception as exc:
            logger.warning(f"Spell-Correction übersprungen: {exc}")
            return words

    @staticmethod
    def apply_word_replacements(
        words: List[dict],
        replacements: List[Any],
    ) -> List[dict]:
        """Apply token-indexed replacements ({start_idx, end_idx, replacement}) while
        preserving monotonic word timestamps for 1:1, merge, and split edits.
        """
        if not words or not replacements:
            return [w.copy() for w in words]

        n = len(words)
        normalized_ops = []
        for rep in replacements:
            if isinstance(rep, dict):
                s_idx = rep.get("start_idx")
                e_idx = rep.get("end_idx")
                text = rep.get("replacement", "")
            else:
                s_idx = getattr(rep, "start_idx", None)
                e_idx = getattr(rep, "end_idx", None)
                text = getattr(rep, "replacement", "")
            try:
                s_idx = int(s_idx)
                e_idx = int(e_idx)
            except (TypeError, ValueError):
                continue
            new_tokens = str(text or "").strip().split()
            if not new_tokens or s_idx < 0 or e_idx < s_idx or e_idx >= n:
                logger.warning(
                    f"Ungültige Spelling-Ersetzung ignoriert: start_idx={s_idx}, end_idx={e_idx}, text={text!r}"
                )
                continue
            normalized_ops.append((s_idx, e_idx, new_tokens))

        if not normalized_ops:
            return [w.copy() for w in words]

        normalized_ops.sort(key=lambda op: (op[0], op[1]))
        non_overlapping = []
        last_end = -1
        for s_idx, e_idx, new_tokens in normalized_ops:
            if s_idx <= last_end:
                logger.warning(
                    f"Überlappende Spelling-Ersetzung ignoriert: [{s_idx}..{e_idx}]"
                )
                continue
            non_overlapping.append((s_idx, e_idx, new_tokens))
            last_end = e_idx

        result: List[dict] = []
        cursor = 0
        for s_idx, e_idx, new_tokens in non_overlapping:
            while cursor < s_idx:
                result.append(words[cursor].copy())
                cursor += 1

            span_words = words[s_idx : e_idx + 1]
            t_start = float(span_words[0]["start"])
            t_end = float(span_words[-1]["end"])
            if t_end < t_start:
                t_end = t_start
            base_meta = {
                k: v for k, v in span_words[0].items() if k not in ("word", "start", "end")
            }

            if len(new_tokens) == 1:
                # 1:1 or Merge (e.g. "Philippa" + "Brief" -> "Philipperbrief")
                item = dict(base_meta)
                item["word"] = new_tokens[0]
                item["start"] = t_start
                item["end"] = t_end
                result.append(item)
            else:
                # Split or M:N -> proportional distribution by character length
                weights = [max(1, len(tok)) for tok in new_tokens]
                total_w = float(sum(weights))
                total_dur = max(0.0, t_end - t_start)
                acc = t_start
                for k, (tok, w_len) in enumerate(zip(new_tokens, weights)):
                    tok_start = acc
                    if k == len(new_tokens) - 1:
                        tok_end = t_end
                    else:
                        tok_end = round(t_start + total_dur * (sum(weights[: k + 1]) / total_w), 4)
                        tok_end = max(tok_start, min(t_end, tok_end))
                    item = dict(base_meta)
                    item["word"] = tok
                    item["start"] = tok_start
                    item["end"] = tok_end
                    result.append(item)
                    acc = tok_end

            cursor = e_idx + 1

        while cursor < n:
            result.append(words[cursor].copy())
            cursor += 1

        # Strict monotonicity & validity invariant check
        prev_start = -1.0
        for item in result:
            s_val = float(item.get("start", -1.0))
            e_val = float(item.get("end", -1.0))
            if s_val < 0.0 or e_val < s_val or s_val + 1e-6 < prev_start:
                logger.warning("Spelling-Re-Alignment verletzte Timestamp-Monotonie; nutze Original.")
                return [w.copy() for w in words]
            prev_start = s_val

        return result

    def correct_words_structured(
        self,
        words: List[dict],
        llm: Any,
        *,
        summary: str = "",
    ) -> List[dict]:
        """Run structured token-indexed ASR spell correction via WordReplacementList."""
        if not words or llm is None:
            return [w.copy() for w in words]

        from core.prompts import SPELLING_SYSTEM_PROMPT, SPELLING_USER_PROMPT
        from core.schemas import WordReplacementList, invoke_structured_json

        indexed_tokens = [
            {"i": idx, "w": str(w.get("word", "")).strip()}
            for idx, w in enumerate(words)
        ]
        user_p = SPELLING_USER_PROMPT.format(
            summary=(summary.strip() or "(kein Kontext)"),
            tokens_json=json.dumps(indexed_tokens, ensure_ascii=False),
        )
        try:
            res = invoke_structured_json(
                llm,
                SPELLING_SYSTEM_PROMPT,
                user_p,
                WordReplacementList,
                temp=0.0,
                max_tokens=2048,
                step_name="spelling",
            )
            if not res or not res.replacements:
                return [w.copy() for w in words]
            return self.apply_word_replacements(words, res.replacements)
        except Exception as exc:
            logger.warning(f"Strukturierte Spell-Correction übersprungen: {exc}")
            return [w.copy() for w in words]

    def correct_clip_windows_in_json(
        self,
        original_json_path: Path,
        clip_windows: List[Tuple[float, float]],
        llm: Any,
        out_json_path: Path,
        *,
        summary: str = "",
        pad_sec: float = 1.0,
    ) -> Tuple[List[dict], Optional[Path]]:
        """Correct WhisperX words inside the finalized clip windows and save a
        non-destructive copy to ``out_json_path`` for Karaoke ASS rendering.
        """
        all_words = self.load_words_from_json(original_json_path)
        if not all_words or not clip_windows or llm is None:
            return all_words, None

        updated_words = list(all_words)
        any_changed = False
        # Process clip windows in reverse order so slice index replacements stay valid
        sorted_windows = sorted(clip_windows, key=lambda w: w[0], reverse=True)
        for win_start, win_end in sorted_windows:
            lo = max(0.0, float(win_start) - pad_sec)
            hi = float(win_end) + pad_sec
            idxs = [
                idx
                for idx, w in enumerate(updated_words)
                if float(w.get("end", 0.0)) > lo and float(w.get("start", 0.0)) < hi
            ]
            if not idxs:
                continue
            first_i, last_i = idxs[0], idxs[-1]
            slice_words = updated_words[first_i : last_i + 1]
            fixed_slice = self.correct_words_structured(
                slice_words, llm, summary=summary
            )
            if fixed_slice != slice_words:
                updated_words[first_i : last_i + 1] = fixed_slice
                any_changed = True

        if not any_changed:
            return updated_words, None

        # Group corrected words into clean WhisperX-compatible segments
        segments = []
        current_seg: List[dict] = []
        for w in updated_words:
            current_seg.append(w)
            txt = str(w.get("word", "")).strip()
            if txt.endswith((".", "!", "?")) or len(current_seg) >= 20:
                segments.append(
                    {
                        "start": float(current_seg[0]["start"]),
                        "end": float(current_seg[-1]["end"]),
                        "text": " ".join(str(x.get("word", "")).strip() for x in current_seg),
                        "words": current_seg,
                    }
                )
                current_seg = []
        if current_seg:
            segments.append(
                {
                    "start": float(current_seg[0]["start"]),
                    "end": float(current_seg[-1]["end"]),
                    "text": " ".join(str(x.get("word", "")).strip() for x in current_seg),
                    "words": current_seg,
                }
            )

        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(
            json.dumps({"segments": segments}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return updated_words, out_json_path
