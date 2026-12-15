"""Kamerabewegung: Start/Fortschritt/Abfrage."""
import calib
import motion as motion_mod
import numpy as np
from flask import abort, jsonify, request

from core import app, matches
from auth import can_manage, require
from persist import _MOTION_PROGRESS, _load_motion, _nearest_frame, _start_motion, cancel_motion, match_overlay, save_match_meta
from views_match import frame_png
import markers as markers_mod

@app.route("/match/<mid>/motion", methods=["POST"])
def match_motion(mid):
    """Kamerabewegungs-Ausgleich im Hintergrund starten (CPU). Fortschritt per
    /motion_progress abfragen."""
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_manage(m))
    ov = request.form.get("overlay") or (request.get_json(silent=True) or {}).get("overlay")
    if ov in motion_mod.OVERLAYS and ov != m.get("overlay"):
        m["overlay"] = ov
        save_match_meta(m)
    _start_motion(mid)
    return jsonify(ok=True, running=True)


@app.route("/match/<mid>/motion_cancel", methods=["POST"])
def match_motion_cancel(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))
    return jsonify(ok=True, cancelled=cancel_motion(mid))


def _float_arg(name, default=0.0):
    try:
        return float(request.args.get(name, default))
    except (TypeError, ValueError):
        return default


@app.route("/match/<mid>/frame_to_ref")
def match_frame_to_ref(mid):
    """Kalibrierung über mehrere Standbilder: Abbildung Bild(t) -> Referenzbild(ref_t) per
    Direktvergleich. Damit lassen sich in einem geschwenkten Bild gesetzte Punkte ins
    Referenzbild umrechnen — auch wenn die Kamera nie das ganze Feld zeigt."""
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_manage(m))
    ov = request.args.get("overlay")
    try:
        matrix, n, _ = motion_mod.direct_at(m["video"], _float_arg("ref_t"), _float_arg("t"),
                                            overlay=ov if ov in motion_mod.OVERLAYS else match_overlay(m))
    except ValueError as exc:
        return jsonify(error=str(exc)), 422
    except (ArithmeticError, np.linalg.LinAlgError, motion_mod.cv2.error):
        return jsonify(error="Direktvergleich nicht berechenbar."), 422
    return jsonify(ok=True, M=np.asarray(matrix, float).tolist(), inliers=n)


@app.route("/match/<mid>/markers")
def match_markers(mid):
    """Erkannte Pylonen/Bodenmarker im Standbild (Einrastpunkte für die Kalibrierung)."""
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_manage(m))
    img = motion_mod.cv2.imread(str(frame_png(m, max(0.0, _float_arg("t")))))
    if img is None:
        return jsonify(error="Standbild nicht lesbar."), 422
    return jsonify(ok=True, markers=markers_mod.detect(img), width=img.shape[1], height=img.shape[0])


@app.route("/match/<mid>/calib_suggest", methods=["POST"])
def match_calib_suggest(mid):
    """Aus den schon gesetzten Punkten (mind. 4, im aktuellen Standbild) die Lage der noch
    offenen Referenzpunkte schätzen und auf erkannte Marker legen."""
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_manage(m))
    d = request.get_json(silent=True) or {}
    ip, pp, wanted = d.get("image_points") or [], d.get("pitch_points") or [], d.get("open") or {}
    if len(ip) < 4 or len(ip) != len(pp):
        return jsonify(error="Erst mindestens 4 Punkte in diesem Bild setzen."), 400
    try:
        H = calib.homography(pp, ip)
        img = motion_mod.cv2.imread(str(frame_png(m, max(0.0, float(d.get("t") or 0)))))
        if img is None:
            raise ValueError("Standbild nicht lesbar.")
        found = markers_mod.detect(img)
        # schon belegte Marker nicht noch einmal vergeben
        free = [k for k in found if all(abs(k["x"] - p[0]) + abs(k["y"] - p[1]) > 6 for p in ip)]
        res = markers_mod.suggest(free, H, {str(k): v for k, v in wanted.items()}, img.shape[1])
    except Exception as exc:
        return jsonify(error=str(exc)), 422
    return jsonify(ok=True, suggest=res, markers=len(found))


@app.route("/match/<mid>/motion_progress")
def match_motion_progress(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))
    p = _MOTION_PROGRESS.get(mid)
    if not p:
        if m.get("motion"):
            return jsonify(state="done", info=m["motion"], done=1, total=1)
        return jsonify(state="idle")
    return jsonify(**p)


@app.route("/match/<mid>/motion_at")
def match_motion_at(mid):
    """M_t (Frame t -> Referenzframe) für einen Zeitpunkt/Frame — für den
    Kalibrierungs-Picker, damit das Feldmodell beim Schwenk 'mitgezogen' wird."""
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_manage(m))
    if request.args.get("direct") == "1":
        cal = m.get("calibration") or {}
        if not cal.get("H_img2pitch") or cal.get("ref_t") is None:
            return jsonify(error="Zuerst das Feld kalibrieren."), 400
        try:
            t = float(request.args.get("t", "0"))
            ov = request.args.get("overlay")
            matrix, n, f = motion_mod.direct_at(m["video"], float(cal["ref_t"]), t,
                                                overlay=ov if ov in motion_mod.OVERLAYS else match_overlay(m))
            overlay = calib.pitch2img_at(cal["H_img2pitch"], matrix)
            if not np.isfinite(overlay).all():
                raise ValueError("Ungültige Feldprojektion.")
        except ValueError as exc:
            return jsonify(error=str(exc)), 422
        except (ArithmeticError, np.linalg.LinAlgError, motion_mod.cv2.error):
            return jsonify(error="Direktvergleich nicht berechenbar."), 422
        return jsonify(ok=True, f=f, ref_t=cal["ref_t"], H=overlay.tolist(), inliers=n, direct=True)
    data = _load_motion(m)
    if not data:
        return jsonify(error="Noch kein Kamera-Ausgleich berechnet."), 404
    f = request.args.get("f")
    if f is not None:
        f = int(float(f))
    else:
        t = float(request.args.get("t", "0"))
        f = int(round(t * data.get("fps", 25.0)))
    k = _nearest_frame(data, f)
    matrix = data["frames"][str(k)]
    if request.args.get("pitch") != "1":
        return jsonify(ok=True, f=k, M=matrix)
    # Gleiche Verankerung wie in Aktionen, Heatmaps und Laufleistung.
    cal = m.get("calibration") or {}
    if not cal.get("H_img2pitch") or cal.get("ref_t") is None:
        return jsonify(error="Zuerst das Feld kalibrieren."), 400
    fps = data.get("fps") or m.get("fps") or 25
    ref = round(cal["ref_t"] * fps)
    key = _nearest_frame(data, ref)
    quality = data.get("quality") or {}
    for target, actual in ((ref, key), (f, k)):
        if abs(actual-target) > max(2, 0.25*fps) or quality.get(str(actual), 1) <= 0:
            return jsonify(error="Kein verlässlicher Kamera-Ausgleich für dieses Bild oder das Referenzbild."), 422
    try:
        H0 = calib.anchor_img2pitch(cal["H_img2pitch"], data["frames"][str(key)])
        overlay = calib.pitch2img_at(H0, matrix)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return jsonify(error="Feldprojektion nicht berechenbar."), 422
    if not np.isfinite(overlay).all():
        return jsonify(error="Ungültige Feldprojektion."), 422
    return jsonify(ok=True, f=k, ref_t=cal["ref_t"], H=overlay.tolist())
