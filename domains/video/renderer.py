# domains/video/renderer.py

import json
import math
import os
import re
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from loguru import logger

# Import der zentralen Settings
from core.config import settings
from core.time_utils import seconds_to_hms_ms
from core.commands import run_command

# EBU R128 broadcast-style speech chain. Applied to both the music and
# no-music branches so every rendered clip targets -14 LUFS.
EBU_R128_AUDIO_FILTER_CHAIN = (
    "highpass=f=80,"
    "afftdn=nf=-25,"
    "acompressor=threshold=-18dB:ratio=3:attack=15:release=150:makeup=2,"
    "loudnorm=I=-14:TP=-1.0:LRA=9:print_format=summary"
)


class RenderError(Exception):
    """Basis-Exception für Rendering-Fehler."""
    pass


class FFmpegError(RenderError):
    """Spezifischer Fehler bei der Ausführung von FFmpeg."""
    pass


@dataclass
class RenderJob:
    """Hält alle Informationen für einen einzelnen Render-Job."""
    input_video: Path
    start_ts: float
    duration: float
    out_file: Path
    job_id: str = "unknown"
    kwargs: Dict[str, Any] = field(default_factory=dict)
    retries: int = 0
    max_retries: int = 2
    skip_existing: bool = False


# Globaler Semaphore zur Steuerung der GPU-Last
gpu_semaphore = threading.Semaphore(settings.max_parallel_renders)
active_renders = 0
render_lock = threading.Lock()


def render_clip(job: RenderJob) -> Path:
    """
    Rendert einen einzelnen Clip atomar über eine temporäre .part.mp4-Datei.
    Nutzt den globalen Semaphore zur Parallelitätsbegrenzung.
    """
    global active_renders
    if job.skip_existing and job.out_file.exists() and job.out_file.stat().st_size > 0:
        logger.info(f"⏭️ [Job {job.job_id}] Clip existiert bereits, überspringe: {job.out_file.name}")
        return job.out_file

    renderer = FFmpegRenderer()
    tmp_out = job.out_file.with_name(f".{job.out_file.name}.part.mp4")

    with gpu_semaphore:
        with render_lock:
            active_renders += 1
            logger.debug(f"GPU Job gestartet. Aktive Jobs: {active_renders}/{settings.max_parallel_renders}")

        start_time = time.time()
        logger.info(f"🚀 [Job {job.job_id}] Starte Rendering: {job.out_file.name}")

        try:
            job.out_file.parent.mkdir(parents=True, exist_ok=True)
            render_kwargs = dict(job.kwargs)
            if (
                render_kwargs.get("loudnorm", True)
                and "measured_loudness" not in render_kwargs
                and job.input_video.exists()
            ):
                measured = renderer.measure_clip_loudness(
                    job.input_video, job.start_ts, job.duration
                )
                if measured:
                    render_kwargs["measured_loudness"] = measured

            cmd = renderer.build_ffmpeg_cmd(
                input_video=job.input_video,
                start_ts=job.start_ts,
                duration=job.duration,
                out_file=tmp_out,
                **render_kwargs
            )

            try:
                renderer.run_ffmpeg(cmd)
            except Exception as nvenc_err:
                requested_codec = str(render_kwargs.get("video_codec", ""))
                if "nvenc" not in requested_codec.lower():
                    raise
                if tmp_out.exists():
                    try:
                        tmp_out.unlink()
                    except OSError:
                        pass
                logger.warning(
                    f"⚠️ [Job {job.job_id}] NVENC-Encoding ({requested_codec}) fehlgeschlagen "
                    f"– wechsle automatisch auf CPU-Encoding (libx264): {nvenc_err}"
                )
                render_kwargs["video_codec"] = "libx264"
                job.kwargs["video_codec"] = "libx264"
                cmd = renderer.build_ffmpeg_cmd(
                    input_video=job.input_video,
                    start_ts=job.start_ts,
                    duration=job.duration,
                    out_file=tmp_out,
                    **render_kwargs
                )
                renderer.run_ffmpeg(cmd)

            # Validierung: Existiert die temporäre Datei und ist sie nicht leer?
            if not tmp_out.exists():
                raise FFmpegError(f"Output-Datei wurde nicht erstellt: {job.out_file}")
            if tmp_out.stat().st_size == 0:
                raise FFmpegError(f"Output-Datei ist leer: {job.out_file}")

            os.replace(tmp_out, job.out_file)

            duration = time.time() - start_time
            logger.success(f"✅ [Job {job.job_id}] Fertig in {duration:.2f}s: {job.out_file.name}")
            return job.out_file

        except Exception as e:
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass
            logger.error(f"❌ [Job {job.job_id}] Rendering fehlgeschlagen: {e}")
            raise FFmpegError(str(e)) from e
        finally:
            with render_lock:
                active_renders -= 1
                logger.debug(f"GPU Job beendet. Verbleibende Jobs: {active_renders}")


def render_with_retry(job: RenderJob) -> Path:
    """Führt einen Render-Job mit optionalen Retries aus."""
    attempts = 0
    max_attempts = job.max_retries + 1
    
    while attempts < max_attempts:
        try:
            return render_clip(job)
        except FFmpegError as e:
            attempts += 1
            if attempts < max_attempts:
                wait_sec = 2 ** attempts # Exponential backoff
                logger.warning(f"⚠️ [Job {job.job_id}] Fehler beim {attempts}. Versuch. Retry in {wait_sec}s... ({e})")
                time.sleep(wait_sec)
            else:
                logger.error(f"💀 [Job {job.job_id}] Alle Versuche fehlgeschlagen.")
                raise


def run_batch_render(jobs: List[RenderJob], max_parallel: Optional[int] = None) -> List[Path]:
    """
    Orchestriert das parallele Rendering einer Liste von Jobs.
    """
    if not jobs:
        logger.warning("Keine Render-Jobs übergeben.")
        return []

    parallel = max_parallel or settings.max_parallel_renders
    # Update global semaphore if needed (though usually it should match settings)
    global gpu_semaphore
    if parallel != settings.max_parallel_renders:
        gpu_semaphore = threading.Semaphore(parallel)
    
    logger.info(f"📂 Starte Batch-Rendering für {len(jobs)} Clips (Parallelität: {parallel})")
    
    results = []
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        future_to_job = {executor.submit(render_with_retry, job): job for job in jobs}
        
        for future in as_completed(future_to_job):
            job = future_to_job[future]
            try:
                path = future.result()
                results.append(path)
            except Exception as e:
                logger.error(f"❌ Batch-Job {job.job_id} endgültig fehlgeschlagen: {e}")
                # Wir sammeln die Fehler hier nicht, sondern lassen die Pipeline ggf. weiterlaufen
                # außer es wird anders gewünscht.
    
    logger.info(f"🏁 Batch-Rendering abgeschlossen. {len(results)}/{len(jobs)} erfolgreich.")
    return results


class FFmpegRenderer:
    @staticmethod
    def build_audio_filter_chain(
        measured_loudness: Optional[Dict[str, str]] = None,
        *,
        denoise: Optional[bool] = None,
    ) -> str:
        """Build EBU R128 speech filter chain; uses linear two-pass when measured stats are available."""
        use_denoise = settings.audio_denoise if denoise is None else bool(denoise)
        prefix = (
            "highpass=f=80,"
            + ("afftdn=nf=-25," if use_denoise else "")
            + "acompressor=threshold=-18dB:ratio=3:attack=15:release=150:makeup=2,"
        )
        if measured_loudness:
            required = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
            try:
                vals = {k: float(measured_loudness[k]) for k in required}
                if all(math.isfinite(v) for v in vals.values()):
                    return (
                        f"{prefix}"
                        f"loudnorm=I=-14:TP=-1.0:LRA=9:"
                        f"measured_I={vals['input_i']:.2f}:"
                        f"measured_TP={vals['input_tp']:.2f}:"
                        f"measured_LRA={vals['input_lra']:.2f}:"
                        f"measured_thresh={vals['input_thresh']:.2f}:"
                        f"offset={vals['target_offset']:.2f}:"
                        "linear=true:dual_mono=true:print_format=summary"
                    )
            except (KeyError, TypeError, ValueError):
                pass
        if use_denoise:
            return EBU_R128_AUDIO_FILTER_CHAIN
        return f"{prefix}loudnorm=I=-14:TP=-1.0:LRA=9:print_format=summary"

    def measure_clip_loudness(
        self,
        input_video: Path,
        start_ts: float,
        duration: float,
        *,
        denoise: Optional[bool] = None,
    ) -> Optional[Dict[str, str]]:
        """Run FFmpeg loudnorm pass 1 (null output) with dual_mono=true matching pass 2."""
        use_denoise = settings.audio_denoise if denoise is None else bool(denoise)
        measure_chain = (
            "highpass=f=80,"
            + ("afftdn=nf=-25," if use_denoise else "")
            + "acompressor=threshold=-18dB:ratio=3:attack=15:release=150:makeup=2,"
            + "loudnorm=I=-14:TP=-1.0:LRA=9:dual_mono=true:print_format=json"
        )
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "info",
            "-ss",
            self.seconds_to_hms(start_ts),
            "-i",
            str(input_video),
            "-t",
            f"{duration:.3f}",
            "-vn",
            "-af",
            measure_chain,
            "-f",
            "null",
            "-",
        ]
        try:
            res = run_command(cmd, check=False, capture_output=True, timeout=60.0)
            match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, flags=re.DOTALL)
            if not match:
                return None
            return json.loads(match.group(0))
        except Exception as exc:
            logger.debug(f"Two-pass loudnorm measurement skipped: {exc}")
            return None

    @staticmethod
    def seconds_to_hms(t: float) -> str:
        return seconds_to_hms_ms(t)

    @staticmethod
    def escape_drawtext(txt: str) -> str:
        # Keep real '\n' line breaks intact: inside FFmpeg drawtext=text='...',
        # an escaped '\\n' is unescaped to a literal 'n' instead of a line break.
        normalized = txt.strip().replace("\r\n", "\n").replace("\r", "\n")
        return (
            normalized.replace("\\", "\\\\")
            .replace("'", "\u2019")
            .replace(":", "\\:")
            .replace("%", "\\%")
            .replace(",", "\\,")
            .replace(";", "\\;")
            .replace("[", "\\[")
            .replace("]", "\\]")
        )

    @staticmethod
    def escape_filter_path(path: Path) -> str:
        return (
            path.as_posix()
            .replace("\\", "/")
            .replace(":", "\\:")
            .replace("'", "'\\''")
            .replace(",", "\\,")
            .replace(";", "\\;")
            .replace("[", "\\[")
            .replace("]", "\\]")
        )

    def _apply_safe_margin(
        self,
        sw: int,
        sh: int,
        tw: int,
        th: int,
        cx: float,
        cy: float,
        mx: int = 180,
        my: int = 140,
    ) -> Tuple[int, int]:
        min_cx = mx + tw // 2
        max_cx = sw - (mx + tw // 2)
        min_cy = my + th // 2
        max_cy = sh - (my + th // 2)
        cx = int(max(min_cx, min(cx, max_cx)))
        cy = int(max(min_cy, min(cy, max_cy)))
        x = max(0, min(cx - tw // 2, max(0, sw - tw)))
        y = max(0, min(cy - th // 2, max(0, sh - th)))
        return x, y

    def blur_bg_filter(self, target_w: int, target_h: int) -> str:
        blur_w = max(64, (target_w // 4) // 2 * 2)
        blur_h = max(64, (target_h // 4) // 2 * 2)
        return (
            f"split[bg][fg];"
            f"[bg]scale={blur_w}:{blur_h}:force_original_aspect_ratio=increase,"
            f"crop={blur_w}:{blur_h},gblur=sigma=5:steps=2,"
            f"scale={target_w}:{target_h}:flags=bilinear[bg_blur];"
            f"[fg]scale={target_w}:-1:flags=lanczos[fg_scaled];"
            f"[bg_blur][fg_scaled]overlay=(W-w)/2:(H-h)/2:format=auto,format=yuv420p"
        )

    def cover_scale_crop_filter(self, target_w: int, target_h: int) -> str:
        scale = f"scale='if(gt(a,{target_w}/{target_h}),-1,{target_w})':'if(gt(a,{target_w}/{target_h}),{target_h},-1)':flags=lanczos"
        crop = f"crop={target_w}:{target_h}"
        return f"{scale},{crop},format=yuv420p"

    def cover_scale_crop_filter_with_center(
        self,
        src_w: int,
        src_h: int,
        target_w: int,
        target_h: int,
        center_x: float,
        center_y: float,
    ) -> str:
        s = max(target_w / src_w, target_h / src_h)
        sw = int(round(src_w * s)) // 2 * 2
        sh = int(round(src_h * s)) // 2 * 2
        scx = center_x * s
        scy = center_y * s
        x = int(round(scx - target_w / 2))
        y = int(round(scy - target_h / 2))
        x = max(0, min(x, max(0, sw - target_w)))
        y = max(0, min(y, max(0, sh - target_h)))
        return f"scale={sw}:{sh}:flags=lanczos,crop={target_w}:{target_h}:{x}:{y},format=yuv420p"

    def cover_scale_crop_filter_with_track(
        self,
        src_w: int,
        src_h: int,
        target_w: int,
        target_h: int,
        track: List[Tuple[float, float, float]],
    ) -> str:
        """
        Generiert einen FFmpeg-Filter für dynamisches Tracking (Crop).
        Optimiert durch Keyframe-Limiter und effiziente Interpolation.
        """
        if not track:
            return self.cover_scale_crop_filter(target_w, target_h)

        s = max(target_w / src_w, target_h / src_h)
        sw = int(round(src_w * s)) // 2 * 2
        sh = int(round(src_h * s)) // 2 * 2

        # 1. Keyframes massiv anheben
        # Dank der balancierten Baum-Interpolation unten verträgt FFmpeg auch riesige Filter-Strings.
        # Wir erlauben bis zu 900 Punkte (reicht für 30 Sekunden bei 30 FPS butterweich).
        max_keys = 900
        if len(track) > max_keys:
            step = len(track) / (max_keys - 1)
            indices = [int(i * step) for i in range(max_keys - 1)] + [len(track) - 1]
            track = [track[i] for i in indices]

        def lerp_ffmpeg(keys: List[Tuple[float, int]]) -> str:
            if not keys:
                return "0"
            if len(keys) == 1:
                return str(keys[0][1])

            segments = [(keys[i], keys[i + 1]) for i in range(len(keys) - 1)]

            def build_segment_tree(
                seg_list: List[Tuple[Tuple[float, int], Tuple[float, int]]]
            ) -> str:
                if len(seg_list) == 1:
                    (t0, v0), (t1, v1) = seg_list[0]
                    if v0 == v1 or abs(t1 - t0) < 1e-3:
                        return str(v0)
                    dt = round(t1 - t0, 4)
                    return f"({v0}+({v1 - v0})*clip((t-{t0})/{dt},0,1))"
                mid = len(seg_list) // 2
                t_split = seg_list[mid][0][0]
                left_expr = build_segment_tree(seg_list[:mid])
                right_expr = build_segment_tree(seg_list[mid:])
                return f"if(lt(t,{t_split}),{left_expr},{right_expr})"

            t_first, v_first = keys[0]
            t_last, v_last = keys[-1]
            tree_expr = build_segment_tree(segments)
            return f"if(lte(t,{t_first}),{v_first},if(gte(t,{t_last}),{v_last},{tree_expr}))"

        key_x, key_y = [], []
        max_x = max(0, sw - target_w)
        max_y = max(0, sh - target_h)
        for t, cx, cy in track:
            scx = cx * s
            scy = cy * s
            x = max(0, min(int(round(scx - target_w / 2)), max_x))
            y = max(0, min(int(round(scy - target_h / 2)), max_y))
            key_x.append((round(t, 3), x))
            key_y.append((round(t, 3), y))

        x_expr = lerp_ffmpeg(key_x)
        y_expr = lerp_ffmpeg(key_y)
        
        # Clamp-Sicherung
        x_clamped = f"max(min({x_expr},{max(0, sw - target_w)}),0)"
        y_clamped = f"max(min({y_expr},{max(0, sh - target_h)}),0)"
        
        return f"scale={sw}:{sh}:flags=lanczos,crop={target_w}:{target_h}:x='{x_clamped}':y='{y_clamped}',format=yuv420p"

    def build_ffmpeg_cmd(
        self,
        input_video: Path,
        start_ts: float,
        duration: float,
        out_file: Path,
        *,
        ass_file: Optional[Path] = None,
        subtitles: Optional[Path] = None,
        overlay_title: Optional[str] = None,
        reencode: bool = True,
        video_codec: str = "libx264",
        audio_codec: str = "aac",
        target_w: Optional[int] = None,
        target_h: Optional[int] = None,
        cover_filter_override: Optional[str] = None,
        loudnorm: bool = True,
        fade_in: bool = False,
        fade_in_sec: float = 0.5,
        fade_out: bool = False,
        fade_sec: float = 1.5,
        overlay_margin_top: int = 140,
        overlay_fontsize: int = 40,
        color_grading: bool = False,
        music_file: Optional[Path] = None,
        music_volume: float = 0.15,
        blur_bg: bool = False,
        measured_loudness: Optional[Dict[str, str]] = None,
    ) -> List[str]:

        # --- Settings aus der config.py beziehen ---
        crf = settings.ffmpeg_crf
        preset = settings.ffmpeg_preset
        audio_bitrate = settings.ffmpeg_audio_bitrate
        ducking_threshold = settings.ffmpeg_ducking_threshold
        ducking_ratio = settings.ffmpeg_ducking_ratio
        ducking_attack = settings.ffmpeg_ducking_attack
        ducking_release = settings.ffmpeg_ducking_release

        # HIER: -y hinzugefügt, um Überschreiben zu erzwingen
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "info"]

        # 1. INPUTS
        cmd += ["-ss", self.seconds_to_hms(start_ts)]
        cmd += ["-i", str(input_video)]

        if music_file:
            cmd += ["-stream_loop", "-1", "-i", str(music_file)]

        cmd += ["-t", f"{duration:.3f}"]

        # --- VIDEO FILTER CHAIN ---
        v_filters = []

        if target_w and target_h:
            if blur_bg:
                v_filters.append(self.blur_bg_filter(target_w, target_h))
            elif cover_filter_override:
                v_filters.append(cover_filter_override)
                v_filters.append("unsharp=3:3:0.5:3:3:0.0")
            else:
                v_filters.append(self.cover_scale_crop_filter(target_w, target_h))
                v_filters.append("unsharp=3:3:0.5:3:3:0.0")

        if color_grading:
            v_filters.append("eq=saturation=1.3:contrast=1.1:brightness=-0.02")

        if ass_file and ass_file.exists():
            ass_path = self.escape_filter_path(ass_file)
            v_filters.append(f"ass='{ass_path}'")
        elif subtitles:
            default_style = (
                f"Fontname=Arial,Fontsize={settings.subtitle_fontsize},"
                "PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,"
                "BorderStyle=1,Outline=1.2,Shadow=0,MarginV=70,Alignment=2,Bold=1"
            )
            fs = (settings.subtitle_style or default_style).replace("'", r"\'")
            sub_path = self.escape_filter_path(subtitles)
            v_filters.append(
                f"subtitles='{sub_path}':charenc=UTF-8:force_style='{fs}'"
            )

        if overlay_title:
            txt = self.escape_drawtext(overlay_title)
            enable_expr = (
                f"enable='gte(t,{fade_in_sec})'"
                if (fade_in and fade_in_sec > 0)
                else ""
            )
            draw_cmd = (
                f"drawtext=text='{txt}':expansion=none:font='Montserrat':fontcolor=white:"
                f"fontsize={overlay_fontsize}:line_spacing=12:text_align=C:borderw=4:bordercolor=black:"
                f"box=1:boxcolor=black@0.55:boxborderw=18:"
                f"shadowx=2:shadowy=2:shadowcolor=black@0.6:"
                f"x=(w-text_w)/2:y={overlay_margin_top}"
            )
            if enable_expr:
                draw_cmd += f":{enable_expr}"
            v_filters.append(draw_cmd)

        if fade_in and fade_in_sec > 0:
            v_filters.append(f"fade=t=in:st=0:d={fade_in_sec}")
        if fade_out and duration is not None:
            st = max(0, duration - fade_sec)
            v_filters.append(f"fade=t=out:st={st:.3f}:d={fade_sec:.3f}")

        # --- AUDIO FILTER CHAIN (EBU R128 / broadcast, two-pass linear when measured) ---
        audio_chain = self.build_audio_filter_chain(measured_loudness)
        af_filters = [audio_chain] if loudnorm else []

        if music_file:
            # Voice + Music mixing logic
            if loudnorm:
                voice_chain = f"[0:a]{audio_chain}[voice_norm];"
            else:
                voice_chain = "[0:a]anull[voice_norm];"

            music_chain = (
                f"[1:a]volume={music_volume},"
                "equalizer=f=1500:t=q:w=1.5:g=-4[music_eq];"
                f"[music_eq][voice_norm]sidechaincompress="
                f"threshold={ducking_threshold}:ratio={ducking_ratio}:"
                f"attack={ducking_attack}:release={ducking_release}:makeup=1.0[music_ducked];"
            )

            limiter_db = getattr(settings, "audio_limiter_db", -1.5)
            mix_chain = (
                "[voice_norm][music_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[summed];"
                f"[summed]alimiter=limit={limiter_db:.1f}dB:level=disabled:asc=1[a_pre_fade]"
            )
            
            a_fades = []
            if fade_in and fade_in_sec > 0:
                a_fades.append(f"afade=t=in:st=0:d={fade_in_sec}")
            if fade_out:
                st = max(0, duration - fade_sec)
                a_fades.append(f"afade=t=out:st={st:.3f}:d={fade_sec:.3f}")

            fade_chain = ""
            if a_fades:
                fade_chain = ";" + "[a_pre_fade]" + ",".join(a_fades) + "[a_out]"
            else:
                fade_chain = ";[a_pre_fade]aformat=sample_fmts=fltp[a_out]"
            
            # Combine video and audio in filter_complex
            v_chain = "[0:v]"
            if v_filters:
                v_chain += ",".join(v_filters)
            v_chain += "[v_out];"

            full_complex = v_chain + voice_chain + music_chain + mix_chain + fade_chain
            cmd += ["-filter_complex", full_complex, "-map", "[v_out]", "-map", "[a_out]"]
        else:
            # No music, simplified chains
            if fade_in and fade_in_sec > 0:
                af_filters.append(f"afade=t=in:st=0:d={fade_in_sec}")
            if fade_out and duration is not None:
                st = max(0, duration - fade_sec)
                af_filters.append(f"afade=t=out:st={st:.3f}:d={fade_sec:.3f}")

            if v_filters:
                cmd += ["-vf", ",".join(v_filters)]
            if af_filters:
                cmd += ["-af", ",".join(af_filters)]

        cmd += ["-fps_mode", "cfr", "-c:v", video_codec]
        if "nvenc" in video_codec:
            cmd += [
                "-rc", "vbr",
                "-cq", str(crf),
                "-preset", "p7",
                "-tune", "hq",
                "-rc-lookahead", "20",
                "-spatial-aq", "1",
                "-temporal-aq", "1",
                "-aq-strength", "8",
                "-pix_fmt", "yuv420p",
            ]
        else:
            cmd += ["-crf", str(crf), "-preset", preset, "-pix_fmt", "yuv420p"]

        cmd += [
            "-c:a",
            audio_codec,
            "-b:a",
            audio_bitrate,
            "-movflags",
            "+faststart",
            str(out_file),
        ]
        return cmd

    def run_ffmpeg(self, cmd: List[str]) -> None:
        logger.info(f"Starte FFmpeg...")
        try:
            run_command(cmd)
            logger.success("Rendering erfolgreich beendet.")
        except Exception as e:
            logger.error(f"FFmpeg failed: {e}")
            raise RuntimeError(f"ffmpeg failed: {e}") from e
