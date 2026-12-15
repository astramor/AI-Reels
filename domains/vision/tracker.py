#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple
from loguru import logger


class FaceTracker:
    """
    Klasse für präzises Face- und Pose-Tracking in Videos.
    Optimiert für Kameraschnitte und cinematic Follow-Me Effekte.
    """

    def __init__(self):
        self.face_detector_model_path = "models/face_detector.task"
        self.face_model_path = "models/face_landmarker.task"
        self.pose_model_path = "models/pose_landmarker.task"
        self._check_models()

    def _resolve_model_path(self, relative_path: str) -> Optional[Path]:
        for candidate in (
            Path(relative_path),
            Path(__file__).resolve().parents[2] / relative_path,
        ):
            if candidate.exists() and candidate.stat().st_size > 0:
                return candidate
        return None

    def _check_models(self):
        detector_path = self._resolve_model_path(self.face_detector_model_path)
        landmarker_path = self._resolve_model_path(self.face_model_path)
        pose_path = self._resolve_model_path(self.pose_model_path)

        if detector_path is None and landmarker_path is not None:
            logger.warning(
                f"{self.face_detector_model_path} fehlt oder ist leer (0 Bytes) "
                "– nutze FaceLandmarker-Fallback (langsamer bei Totalen)."
            )
        if (detector_path is None and landmarker_path is None) or pose_path is None:
            logger.warning(
                "Mediapipe Task-Modelle fehlen oder sind leer in models/. Tracking wird ggf. eingeschränkt."
            )

    def _median(self, lst: List[float]) -> Optional[float]:
        if not lst:
            return None
        s = sorted(lst)
        n = len(s)
        mid = n // 2
        return (s[mid - 1] + s[mid]) / 2 if n % 2 == 0 else s[mid]

    @staticmethod
    def _mouth_aspect_ratio(face_lms) -> float:
        """Compute normalized Mouth Aspect Ratio (MAR) from FaceLandmarker landmarks."""
        if not face_lms or len(face_lms) <= 308:
            return 0.0
        upper = face_lms[13]
        lower = face_lms[14]
        left = face_lms[78]
        right = face_lms[308]
        horiz = ((right.x - left.x) ** 2 + (right.y - left.y) ** 2) ** 0.5
        if horiz <= 1e-6:
            return 0.0
        vert = ((lower.x - upper.x) ** 2 + (lower.y - upper.y) ** 2) ** 0.5
        return max(0.0, min(1.0, vert / horiz))

    def _detect_camera_cut(self, prev_frame, curr_frame, threshold: float = 30.0) -> bool:
        """
        Einfache Kameraschnitt-Erkennung über Histogramm-Differenz.
        """
        if prev_frame is None or curr_frame is None:
            return False
        import cv2
        hist1 = cv2.calcHist([prev_frame], [0], None, [256], [0, 256])
        hist2 = cv2.calcHist([curr_frame], [0], None, [256], [0, 256])
        diff = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        return diff < 0.7  # Wenn Korrelation < 70%, ist es wahrscheinlich ein Schnitt

    def compute_face_centers(
        self,
        video_path: Path,
        start_s: float,
        end_s: float,
        sample_fps: float = 10.0,
        min_conf: float = 0.4,
        cancel_token: Optional[Any] = None,
        on_progress: Optional[Callable[[float], None]] = None,
    ) -> List[Tuple[float, float, float]]:
        """
        Berechnet Gesichtszentren mit der MediaPipe Tasks API (FaceDetector oder FaceLandmarker).
        Nutzt sequentielles cap.grab() und VFR-sichere Millisekunden-Zeitstempel.
        """
        detector_model = self._resolve_model_path(self.face_detector_model_path)
        landmarker_model = self._resolve_model_path(self.face_model_path)
        if detector_model is None and landmarker_model is None:
            logger.warning(
                "Kein gültiges MediaPipe Face-Modell (face_detector.task / face_landmarker.task) gefunden."
            )
            return []

        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            logger.warning(f"MediaPipe/OpenCV Import fehlgeschlagen: {exc}")
            return []

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if W <= 0 or H <= 0:
                return []

            step = max(1, int(round(fps / max(0.5, sample_fps))))
            scale = min(1.0, 640.0 / float(W))
            det_w = max(64, int(round(W * scale)))
            det_h = max(64, int(round(H * scale)))

            use_detector = detector_model is not None
            if use_detector:
                options = vision.FaceDetectorOptions(
                    base_options=python.BaseOptions(
                        model_asset_path=str(detector_model)
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    min_detection_confidence=min_conf,
                )
                task_ctx = vision.FaceDetector.create_from_options(options)
            else:
                options = vision.FaceLandmarkerOptions(
                    base_options=python.BaseOptions(
                        model_asset_path=str(landmarker_model)
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=3,
                    min_face_detection_confidence=min_conf,
                    min_face_presence_confidence=min_conf,
                )
                task_ctx = vision.FaceLandmarker.create_from_options(options)

            out: List[Tuple[float, float, float]] = []
            prev_gray = None
            last_cx, last_cy = W / 2.0, H / 2.0
            last_ts_ms = -1
            any_detected = False

            if start_s > 0.0:
                cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)

            with task_ctx as task:
                frame_idx = 0
                span_dur = max(0.001, end_s - start_s)
                while True:
                    if cancel_token is not None:
                        cancel_token.raise_if_cancelled("face_tracking")
                    if frame_idx % step != 0:
                        if not cap.grab():
                            break
                        frame_idx += 1
                        continue

                    ok, frame = cap.read()
                    if not ok:
                        break

                    pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                    t_abs = (
                        pos_msec / 1000.0
                        if pos_msec > 0
                        else (start_s + frame_idx / fps)
                    )
                    if t_abs > end_s:
                        break
                    t_rel = max(0.0, t_abs - start_s)

                    small = (
                        cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
                        if scale < 1.0
                        else frame
                    )
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    is_cut = self._detect_camera_cut(prev_gray, gray)
                    prev_gray = gray

                    ts_ms = max(last_ts_ms + 1, int(round(t_abs * 1000.0)))
                    last_ts_ms = ts_ms
                    mp_img = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB),
                    )
                    res = task.detect_for_video(mp_img, ts_ms)

                    best_score = -1.0
                    best_center = None
                    if use_detector and res.detections:
                        for detection in res.detections:
                            bbox = detection.bounding_box
                            cx = (bbox.origin_x + bbox.width / 2.0) / scale
                            cy = (bbox.origin_y + bbox.height / 2.0) / scale
                            area = (bbox.width * bbox.height) / float(det_w * det_h)
                            dist_to_last = (
                                (cx - last_cx) ** 2 + (cy - last_cy) ** 2
                            ) ** 0.5
                            score = area / (1.0 + dist_to_last / W)
                            if score > best_score:
                                best_score = score
                                best_center = (cx, cy)
                    elif (not use_detector) and res.face_landmarks:
                        for face_lms in res.face_landmarks:
                            xs = [lm.x for lm in face_lms]
                            ys = [lm.y for lm in face_lms]
                            min_x, max_x = min(xs), max(xs)
                            min_y, max_y = min(ys), max(ys)
                            cx = ((min_x + max_x) / 2.0) * W
                            cy = ((min_y + max_y) / 2.0) * H
                            area = max(0.0, (max_x - min_x) * (max_y - min_y))
                            dist_to_last = (
                                (cx - last_cx) ** 2 + (cy - last_cy) ** 2
                            ) ** 0.5
                            mar = self._mouth_aspect_ratio(face_lms)
                            score = (area * (1.0 + 3.0 * mar)) / (1.0 + dist_to_last / W)
                            if score > best_score:
                                best_score = score
                                best_center = (cx, cy)

                    if best_center is not None:
                        last_cx, last_cy = best_center
                        any_detected = True
                    elif is_cut:
                        last_cx, last_cy = W / 2.0, H / 2.0

                    out.append((t_rel, last_cx, last_cy))
                    if on_progress is not None:
                        on_progress(min(100.0, (t_rel / span_dur) * 100.0))
                    frame_idx += 1

            return out if any_detected else []
        finally:
            cap.release()

    def compute_pose_head_centers(
        self,
        video_path: Path,
        start_s: float,
        end_s: float,
        sample_fps: float = 12.0,
        cancel_token: Optional[Any] = None,
    ) -> List[Tuple[float, float, float]]:
        pose_model = self._resolve_model_path(self.pose_model_path)
        if pose_model is None:
            logger.warning(f"PoseLandmarker-Modell nicht gefunden: {self.pose_model_path}")
            return []

        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            logger.warning(f"MediaPipe/OpenCV Import fehlgeschlagen: {exc}")
            return []

        base_options = python.BaseOptions(model_asset_path=str(pose_model))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if W <= 0 or H <= 0:
                return []

            step = max(1, int(round(fps / max(0.5, sample_fps))))
            scale = min(1.0, 640.0 / float(W))
            det_w = max(64, int(round(W * scale)))
            det_h = max(64, int(round(H * scale)))

            out: List[Tuple[float, float, float]] = []
            last_ts_ms = -1
            if start_s > 0.0:
                cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)

            with vision.PoseLandmarker.create_from_options(options) as landmarker:
                frame_idx = 0
                while True:
                    if cancel_token is not None:
                        cancel_token.raise_if_cancelled("pose_tracking")
                    if frame_idx % step != 0:
                        if not cap.grab():
                            break
                        frame_idx += 1
                        continue

                    ok, frame = cap.read()
                    if not ok:
                        break

                    pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                    t_abs = (
                        pos_msec / 1000.0
                        if pos_msec > 0
                        else (start_s + frame_idx / fps)
                    )
                    if t_abs > end_s:
                        break

                    small = (
                        cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
                        if scale < 1.0
                        else frame
                    )
                    ts_ms = max(last_ts_ms + 1, int(round(t_abs * 1000.0)))
                    last_ts_ms = ts_ms
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB),
                    )
                    res = landmarker.detect_for_video(mp_image, ts_ms)
                    if res.pose_landmarks:
                        lm = res.pose_landmarks[0]
                        idxs_head = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
                        pts = [
                            (lm[i].x * W, lm[i].y * H)
                            for i in idxs_head
                            if lm[i].presence > 0.5
                        ]
                        if pts:
                            out.append(
                                (
                                    max(0.0, t_abs - start_s),
                                    sum(p[0] for p in pts) / len(pts),
                                    sum(p[1] for p in pts) / len(pts),
                                )
                            )
                    frame_idx += 1
            return out
        finally:
            cap.release()

    def robust_start_center(
        self,
        video_path: Path,
        clip_abs_start: float,
        rng: float = 1.0,
        steps: int = 3,
        grid: float = 0.4,
        face_sample: float = 8.0,
        face_min_conf: float = 0.5,
        use_pose: bool = True,
        debug_dir: Optional[Path] = None,
    ) -> Optional[Tuple[float, float]]:
        half = max(0.5, rng / 2.0)
        win_start = max(0.0, clip_abs_start - half)
        win_end = clip_abs_start + half
        
        # Nutzt jetzt intern die korrigierte compute_face_centers (FaceDetection)
        faces = self.compute_face_centers(
            video_path, win_start, win_end, sample_fps=face_sample, min_conf=face_min_conf
        )
        
        if not faces and use_pose:
            faces = self.compute_pose_head_centers(
                video_path, win_start, win_end, sample_fps=face_sample
            )
            
        if not faces:
            return None
            
        cx = self._median([p[1] for p in faces])
        cy = self._median([p[2] for p in faces])
        return (cx, cy)

    def apply_dead_zone(self, track: List[Tuple[float, float, float]], dead_zone_px: float) -> List[Tuple[float, float, float]]:
        if not track:
            return []
        cx, cy = track[0][1], track[0][2]
        new_track = []
        for t, x, y in track:
            dx, dy = x - cx, y - cy
            dist = (dx**2 + dy**2)**0.5
            if dist > dead_zone_px:
                ratio = (dist - dead_zone_px) / dist
                cx += dx * ratio
                cy += dy * ratio
            new_track.append((t, cx, cy))
        return new_track

    @staticmethod
    def _split_shots(
        track: List[Tuple[float, float, float]], cut_jump_px: float = 280.0
    ) -> List[List[Tuple[float, float, float]]]:
        if not track:
            return []
        shots: List[List[Tuple[float, float, float]]] = [[track[0]]]
        for pt in track[1:]:
            prev = shots[-1][-1]
            jump = ((pt[1] - prev[1]) ** 2 + (pt[2] - prev[2]) ** 2) ** 0.5
            if cut_jump_px > 0 and jump >= cut_jump_px:
                shots.append([pt])
            else:
                shots[-1].append(pt)
        return shots

    def _smooth_single_shot(
        self,
        shot: List[Tuple[float, float, float]],
        window_length: int,
        polyorder: int,
        deadzone_px: float,
        smooth_sec: Optional[float] = None,
    ) -> List[Tuple[float, float, float]]:
        if not shot:
            return []

        times_raw = [p[0] for p in shot]
        dts = [b - a for a, b in zip(times_raw, times_raw[1:]) if b > a]
        dt = self._median(dts) if dts else 0.1
        dt = max(0.01, float(dt or 0.1))

        effective_window = window_length
        if smooth_sec is not None and smooth_sec > 0:
            win = max(polyorder + 2, int(round(smooth_sec / dt)))
            if win % 2 == 0:
                win += 1
            effective_window = win

        try:
            import numpy as np
            from scipy.signal import savgol_filter

            times = np.array(times_raw)
            xs = np.array([p[1] for p in shot])
            ys = np.array([p[2] for p in shot])

            if len(shot) >= effective_window:
                xs = savgol_filter(xs, effective_window, polyorder)
                ys = savgol_filter(ys, effective_window, polyorder)
            elif len(shot) > polyorder + 1:
                w = len(shot) if len(shot) % 2 != 0 else len(shot) - 1
                if w > polyorder:
                    xs = savgol_filter(xs, w, polyorder)
                    ys = savgol_filter(ys, w, polyorder)
        except ImportError:
            times = times_raw
            xs = [p[1] for p in shot]
            ys = [p[2] for p in shot]

        smoothed_shot = []
        if len(xs) > 0:
            cam_x, cam_y = xs[0], ys[0]
            if smooth_sec is not None and smooth_sec > 0:
                smoothing_factor = max(0.03, min(0.85, 1.0 - math.exp(-dt / max(0.05, smooth_sec))))
            else:
                smoothing_factor = 0.03

            for i in range(len(xs)):
                t = times[i]
                target_x, target_y = xs[i], ys[i]

                dx = target_x - cam_x
                dy = target_y - cam_y
                dist = (dx**2 + dy**2) ** 0.5

                if dist > deadzone_px:
                    pull_x = target_x - (dx / dist) * deadzone_px
                    pull_y = target_y - (dy / dist) * deadzone_px
                    cam_x += (pull_x - cam_x) * smoothing_factor
                    cam_y += (pull_y - cam_y) * smoothing_factor

                smoothed_shot.append((float(t), float(cam_x), float(cam_y)))

        return smoothed_shot

    def smooth_track(
        self,
        track: List[Tuple[float, float, float]],
        window_length: int = 51,
        polyorder: int = 2,
        deadzone_px: float = 80.0,
        cut_jump_px: float = 280.0,
        smooth_sec: Optional[float] = None,
    ) -> List[Tuple[float, float, float]]:
        """
        Beruhigt Tracking-Daten pro Kameraschnitt (Shot-aware Savitzky-Golay +
        FPS-normiertes Lazy Follow), sodass harte Kameraschnitte nicht verschmiert werden.
        """
        if not track:
            return []

        shots = self._split_shots(track, cut_jump_px=cut_jump_px)

        smoothed_track: List[Tuple[float, float, float]] = []
        for shot_idx, shot in enumerate(shots):
            smoothed_shot = self._smooth_single_shot(
                shot, window_length, polyorder, deadzone_px, smooth_sec=smooth_sec
            )
            if not smoothed_shot:
                continue
            if shot_idx > 0 and smoothed_track:
                prev_t, prev_x, prev_y = smoothed_track[-1]
                cut_t = smoothed_shot[0][0]
                if cut_t - prev_t > 0.02:
                    smoothed_track.append((round(cut_t - 0.01, 3), prev_x, prev_y))
            smoothed_track.extend(smoothed_shot)

        return smoothed_track

    def interpolate_track_to_fps(
        self,
        track: List[Tuple[float, float, float]],
        target_fps: float = 30.0,
        cut_jump_px: float = 280.0,
    ) -> List[Tuple[float, float, float]]:
        """
        Interpoliert Tracking-Punkte pro Kameraschnitt (Shot) auf eine feste Framerate,
        sodass harte Schnitte als 10ms-Stufe erhalten bleiben statt verschmiert zu werden.
        """
        if not track or len(track) < 2:
            return track

        import numpy as np

        shots = self._split_shots(track, cut_jump_px=cut_jump_px)
        interpolated: List[Tuple[float, float, float]] = []
        for shot_idx, shot in enumerate(shots):
            if len(shot) == 1:
                shot_pts = list(shot)
            else:
                times = [p[0] for p in shot]
                xs = [p[1] for p in shot]
                ys = [p[2] for p in shot]
                start_t, end_t = times[0], times[-1]
                if end_t <= start_t:
                    shot_pts = list(shot)
                else:
                    num_frames = max(2, int((end_t - start_t) * target_fps) + 1)
                    new_times = np.linspace(start_t, end_t, num_frames)
                    new_xs = np.interp(new_times, times, xs)
                    new_ys = np.interp(new_times, times, ys)
                    shot_pts = [
                        (float(t), float(x), float(y))
                        for t, x, y in zip(new_times, new_xs, new_ys)
                    ]
            if shot_idx > 0 and interpolated and shot_pts:
                prev_t, prev_x, prev_y = interpolated[-1]
                cut_t = shot_pts[0][0]
                if cut_t - prev_t > 0.02:
                    interpolated.append((round(cut_t - 0.01, 3), prev_x, prev_y))
            interpolated.extend(shot_pts)

        return interpolated

    def reduce_keyframes(
        self,
        track: List[Tuple[float, float, float]],
        max_keys: int = 40,
        cut_jump_px: float = 280.0,
    ) -> List[Tuple[float, float, float]]:
        """Reduziert die Keyframe-Dichte pro Shot unter Erhalt aller Schnitt-Grenzen."""
        if not track or max_keys <= 0:
            return track
        if max_keys == 1:
            return [track[0]]
        if len(track) <= max_keys:
            return track

        shots = self._split_shots(track, cut_jump_px=cut_jump_px)
        if len(shots) == 1:
            return [
                track[round(i * (len(track) - 1) / (max_keys - 1))]
                for i in range(max_keys)
            ]

        total_pts = sum(len(s) for s in shots)
        reduced: List[Tuple[float, float, float]] = []
        for shot_idx, shot in enumerate(shots):
            if len(shot) <= 2:
                shot_reduced = list(shot)
            else:
                quota = max(2, round(max_keys * (len(shot) / total_pts)))
                if len(shot) <= quota:
                    shot_reduced = list(shot)
                else:
                    shot_reduced = [
                        shot[round(i * (len(shot) - 1) / (quota - 1))]
                        for i in range(quota)
                    ]
            if shot_idx > 0 and reduced and shot_reduced:
                prev_t, prev_x, prev_y = reduced[-1]
                cut_t = shot_reduced[0][0]
                if cut_t - prev_t > 0.02:
                    reduced.append((round(cut_t - 0.01, 3), prev_x, prev_y))
            reduced.extend(shot_reduced)

        return reduced
