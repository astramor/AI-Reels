import json
import shutil
import subprocess
from pathlib import Path

import pytest

from domains.transcription.processor import SubtitleProcessor
from domains.video.renderer import FFmpegRenderer


def test_karaoke_ass_uses_platform_safe_zones_and_splits_on_pauses(tmp_path):
    whisper_json = tmp_path / "words.json"
    whisper_json.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "words": [
                            {"word": "Erster", "start": 10.0, "end": 10.4},
                            {"word": "Satz", "start": 10.5, "end": 10.9},
                            # 1.5s Sprechpause -> muss Chunk trennen und darf nicht einfrieren
                            {"word": "Nach", "start": 12.4, "end": 12.7},
                            {"word": "Pause.", "start": 12.8, "end": 13.2},
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_ass = tmp_path / "karaoke.ass"
    SubtitleProcessor().generate_karaoke_ass(
        whisper_json, start_abs=10.0, duration=5.0, out_ass=out_ass
    )
    content = out_ass.read_text(encoding="utf-8")

    # Safe-Zone-Margins (MarginL=120, MarginR=160, MarginV=440) und Montserrat 68px
    assert "Style: Default,Montserrat,68," in content
    assert ",120,160,440,1" in content

    dialogues = [line for line in content.splitlines() if line.startswith("Dialogue:")]
    # "Satz" darf nicht bis 2.40s (Anfang von "Nach") eingefroren bleiben
    satz_lines = [line for line in dialogues if r"{\c&H0000FFFF&}Satz" in line]
    assert len(satz_lines) == 1
    end_str = satz_lines[0].split(",")[2]
    # Ende muss <= 1.25s sein (0.9 + 0.35), deutlich vor 2.40s
    assert end_str <= "0:00:01.30"


def test_karaoke_ass_synthesizes_words_for_unaligned_segments(tmp_path):
    whisper_json = tmp_path / "unaligned.json"
    whisper_json.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start": 1.0,
                        "end": 3.0,
                        "text": "Sonntag 10:00 Uhr live",
                        "words": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_ass = tmp_path / "fallback.ass"
    SubtitleProcessor().generate_karaoke_ass(
        whisper_json, start_abs=0.0, duration=4.0, out_ass=out_ass
    )
    assert out_ass.exists()
    content = out_ass.read_text(encoding="utf-8")
    assert "Sonntag" in content
    assert "10:00" in content
    assert "live" in content


def test_fmt_ass_time_handles_centisecond_rollover():
    proc = SubtitleProcessor()
    assert proc.fmt_ass_time(59.996) == "0:01:00.00"
    assert proc.fmt_ass_time(3599.996) == "1:00:00.00"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg nicht installiert")
def test_ffmpeg_real_render_with_ass_and_special_char_drawtext(tmp_path):
    """Echter FFmpeg-Lavfi-Integrationstest: ASS + drawtext mit %, ', Komma, Doppelpunkt, Semikolon."""
    src_video = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1.2:size=640x360:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_video),
        ],
        check=True,
    )

    words_json = tmp_path / "words.json"
    words_json.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "words": [
                            {"word": "100%", "start": 0.1, "end": 0.5},
                            {"word": "Vertrauen!", "start": 0.55, "end": 1.0},
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    ass_path = tmp_path / "subs.ass"
    SubtitleProcessor().generate_karaoke_ass(
        words_json, start_abs=0.0, duration=1.0, out_ass=ass_path
    )

    out_mp4 = tmp_path / "reel_out.mp4"
    renderer = FFmpegRenderer()
    cmd = renderer.build_ffmpeg_cmd(
        input_video=src_video,
        start_ts=0.0,
        duration=1.0,
        out_file=out_mp4,
        ass_file=ass_path,
        overlay_title="100% Mut: 'Körper schwindet,\nGeist; bleibt stark!'",
        video_codec="libx264",
        target_w=360,
        target_h=640,
        loudnorm=False,
        blur_bg=False,
    )
    renderer.run_ffmpeg(cmd)
    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 1000


def test_escape_drawtext_preserves_real_newlines_and_centers_multiline_titles(tmp_path):
    escaped = FFmpegRenderer.escape_drawtext("Gewöhn dich nicht an\r\nDunkelheit!")
    assert escaped == "Gewöhn dich nicht an\nDunkelheit!"
    assert "\\n" not in escaped

    renderer = FFmpegRenderer()
    cmd = renderer.build_ffmpeg_cmd(
        input_video=tmp_path / "in.mp4",
        start_ts=0.0,
        duration=5.0,
        out_file=tmp_path / "out.mp4",
        overlay_title="Gewöhn dich nicht an\nDunkelheit!",
        loudnorm=False,
        blur_bg=False,
    )
    joined = " ".join(cmd)
    assert "drawtext=text='Gewöhn dich nicht an\nDunkelheit!'" in joined
    assert "text_align=C" in joined


def test_shot_preserving_interpolation_and_keyframe_reduction_keep_hard_cuts():
    from domains.vision.tracker import FaceTracker

    tracker = FaceTracker()
    raw_track = [
        (0.0, 300.0, 540.0),
        (0.5, 302.0, 540.0),
        (1.0, 304.0, 540.0),
        (1.5, 303.0, 540.0),
        # Harter Kameraschnitt bei t=2.0s von x=303 auf x=1500
        (2.0, 1500.0, 540.0),
        (2.5, 1504.0, 540.0),
        (3.0, 1502.0, 540.0),
        (3.5, 1498.0, 540.0),
    ]
    smoothed = tracker.smooth_track(raw_track, smooth_sec=1.0, cut_jump_px=280.0)
    interp = tracker.interpolate_track_to_fps(smoothed, target_fps=5.0, cut_jump_px=280.0)
    reduced = tracker.reduce_keyframes(interp, max_keys=8, cut_jump_px=280.0)

    for seq in (interp, reduced):
        pre_cut = [p for p in seq if p[0] < 2.0]
        post_cut = [p for p in seq if p[0] >= 2.0]
        assert pre_cut and post_cut
        # Kein Verschmieren über die Mitte (~900 px)
        assert pre_cut[-1][1] < 350.0
        assert post_cut[0][1] > 1450.0
        assert (post_cut[0][0] - pre_cut[-1][0]) <= 0.02


def test_audio_denoise_toggle_and_pass1_dual_mono_parity(tmp_path):
    from unittest.mock import patch
    from core.commands import CommandResult

    renderer = FFmpegRenderer()
    chain_no_denoise = renderer.build_audio_filter_chain(denoise=False)
    assert "afftdn" not in chain_no_denoise
    assert "highpass=f=80" in chain_no_denoise

    captured_cmd = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        return CommandResult(cmd, 0, "", "")

    with patch("domains.video.renderer.run_command", side_effect=fake_run):
        renderer.measure_clip_loudness(tmp_path / "in.mp4", 0.0, 5.0, denoise=False)

    af_arg = captured_cmd[captured_cmd.index("-af") + 1]
    assert "dual_mono=true" in af_arg
    assert "afftdn" not in af_arg


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg nicht installiert")
def test_ffmpeg_real_two_pass_loudnorm_and_music_ducking(tmp_path):
    src_video = tmp_path / "voice.mp4"
    music_wav = tmp_path / "music.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x180:rate=25",
            "-f", "lavfi", "-i", "sine=frequency=300:duration=1.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(src_video),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "sine=frequency=220:duration=1.5",
            str(music_wav),
        ],
        check=True,
    )

    renderer = FFmpegRenderer()
    measured = renderer.measure_clip_loudness(src_video, 0.0, 1.0)
    assert measured is not None
    assert "input_i" in measured

    out_mp4 = tmp_path / "loudnorm_ducked.mp4"
    cmd = renderer.build_ffmpeg_cmd(
        input_video=src_video,
        start_ts=0.0,
        duration=1.0,
        out_file=out_mp4,
        video_codec="libx264",
        target_w=180,
        target_h=320,
        loudnorm=True,
        music_file=music_wav,
        music_volume=0.08,
        measured_loudness=measured,
    )
    renderer.run_ffmpeg(cmd)
    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 1000
