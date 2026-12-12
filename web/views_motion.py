"""Kamerabewegung: Start/Fortschritt/Abfrage."""
from flask import abort, jsonify, request

from core import app, matches
from auth import can_manage, require
from persist import _MOTION_PROGRESS, _load_motion, _nearest_frame, _start_motion

@app.route("/match/<mid>/motion", methods=["POST"])
def match_motion(mid):
    """Kamerabewegungs-Ausgleich im Hintergrund starten (CPU). Fortschritt per
    /motion_progress abfragen."""
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_manage(m))
    _start_motion(mid)
    return jsonify(ok=True, running=True)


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
    return jsonify(ok=True, f=k, M=data["frames"][str(k)])
