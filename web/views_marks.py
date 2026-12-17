"""Markierungen eines Spiels: Übersicht aller Marker (außerhalb der Analyse) und Themen — mehrere
Marker zu wenigen Punkten für den Analyseabend zusammenfassen.

Die Roh-Marker bleiben je Nutzer in m["user_highlights"]. Ein Thema (m["topics"]) verweist auf
Marker über (Nutzer, Zeit, Art); ein Marker gehört höchstens zu einem Thema."""
import time
import uuid

from flask import abort, jsonify, redirect, render_template, request, url_for

from auth import audit, can_analyze, can_manage, can_view, cur, require
from core import app, matches
from persist import save_match_meta
from views_match import goal_team

MAX_TOPICS = 40


def _key(user, t, typ):
    return (str(user), round(float(t), 2), str(typ))


def can_see_all_marks(m):
    """Alle Marker des Spiels sehen: Trainer/Analyst/Manager/Admin mit Zugriff oder der Besitzer."""
    return can_view(m) and (can_analyze() or cur() == m.get("owner"))


def all_marks(m):
    """Alle Marker aller Nutzer, zeitlich sortiert."""
    out = []
    for u, lst in (m.get("user_highlights") or {}).items():
        for h in lst or []:
            out.append({"user": u, "t": round(float(h.get("t", 0)), 2), "type": h.get("type", ""),
                        "note": h.get("note", ""), "team": goal_team(m, h.get("t", 0), h.get("type", ""))})
    out.sort(key=lambda h: (h["t"], h["user"]))
    return out


def prune_topics(m):
    """Verweise auf gelöschte Marker entfernen; leere Themen bleiben (Titel/Notiz sind Arbeit).
    True, wenn sich etwas geändert hat."""
    have = {_key(h["user"], h["t"], h["type"]) for h in all_marks(m)}
    changed = False
    for tp in m.get("topics") or []:
        keep = [it for it in tp.get("items") or [] if _key(it["user"], it["t"], it["type"]) in have]
        if len(keep) != len(tp.get("items") or []):
            tp["items"] = keep
            changed = True
    return changed


def topic_index(m):
    """(Nutzer, Zeit, Art) -> Thema."""
    return {_key(it["user"], it["t"], it["type"]): tp
            for tp in m.get("topics") or [] for it in tp.get("items") or []}


def _match_for_edit(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))
    return m


def _wanted_items(m):
    """Marker aus der Anfrage, nur solche, die es im Spiel wirklich gibt."""
    d = request.get_json(silent=True) or {}
    have = {_key(h["user"], h["t"], h["type"]) for h in all_marks(m)}
    items = []
    for it in d.get("items") or []:
        try:
            k = _key(it["user"], it["t"], it["type"])
        except (KeyError, TypeError, ValueError):
            continue
        if k in have and k not in [_key(x["user"], x["t"], x["type"]) for x in items]:
            items.append({"user": k[0], "t": k[1], "type": k[2]})
    return d, items


def _take_out(m, items, except_tid=None):
    """Marker aus allen anderen Themen lösen (ein Marker, ein Thema)."""
    ks = {_key(it["user"], it["t"], it["type"]) for it in items}
    for tp in m.get("topics") or []:
        if tp["id"] != except_tid:
            tp["items"] = [it for it in tp.get("items") or [] if _key(it["user"], it["t"], it["type"]) not in ks]


def _topic(m, tid):
    tp = next((t for t in m.get("topics") or [] if t["id"] == tid), None)
    if not tp:
        abort(404)
    return tp


@app.route("/match/<mid>/markierungen")
def match_markierungen(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_see_all_marks(m))
    if prune_topics(m):
        save_match_meta(m)
    idx = topic_index(m)
    marks = all_marks(m)
    for h in marks:
        tp = idx.get(_key(h["user"], h["t"], h["type"]))
        h["topic"] = tp["id"] if tp else ""
    topics = []
    for tp in m.get("topics") or []:
        its = sorted(tp.get("items") or [], key=lambda it: it["t"])
        topics.append({"id": tp["id"], "title": tp.get("title", ""), "note": tp.get("note", ""), "by": tp.get("by", ""),
                       "n": len(its), "first": its[0]["t"] if its else None,
                       "types": sorted({it["type"] for it in its}), "users": sorted({it["user"] for it in its})})
    return render_template("marks.html", m=m, marks=marks, topics=topics, can_edit=can_manage(m),
                           types=sorted({h["type"] for h in marks}), users=sorted({h["user"] for h in marks}, key=str.lower),
                           n_free=sum(1 for h in marks if not h["topic"]))


@app.route("/match/<mid>/topics/create", methods=["POST"])
def topic_create(mid):
    m = _match_for_edit(mid)
    d, items = _wanted_items(m)
    title = (d.get("title") or "").strip()[:80]
    if not title or not items:
        return jsonify(error="Titel und mindestens ein Marker nötig."), 400
    if not isinstance(m.get("topics"), list):
        m["topics"] = []
    topics = m["topics"]
    if len(topics) >= MAX_TOPICS:
        return jsonify(error=f"Höchstens {MAX_TOPICS} Themen je Spiel."), 400
    _take_out(m, items)
    tp = {"id": uuid.uuid4().hex[:8], "title": title, "note": (d.get("note") or "").strip()[:300],
          "by": cur(), "created": time.time(), "items": items}
    topics.append(tp)
    save_match_meta(m)
    audit("topic_create", mid, f"{title} ({len(items)} Marker)")
    return jsonify(ok=True, id=tp["id"])


@app.route("/match/<mid>/topics/<tid>/update", methods=["POST"])
def topic_update(mid, tid):
    """Titel/Notiz ändern, Marker hinzufügen (add) oder herausnehmen (remove), Reihenfolge (pos)."""
    m = _match_for_edit(mid)
    tp = _topic(m, tid)
    d, items = _wanted_items(m)
    if "title" in d and (d.get("title") or "").strip():
        tp["title"] = d["title"].strip()[:80]
    if "note" in d:
        tp["note"] = (d.get("note") or "").strip()[:300]
    if d.get("op") == "add" and items:
        _take_out(m, items, except_tid=tid)
        have = {_key(it["user"], it["t"], it["type"]) for it in tp["items"]}
        tp["items"] += [it for it in items if _key(it["user"], it["t"], it["type"]) not in have]
    elif d.get("op") == "remove" and items:
        ks = {_key(it["user"], it["t"], it["type"]) for it in items}
        tp["items"] = [it for it in tp["items"] if _key(it["user"], it["t"], it["type"]) not in ks]
    if d.get("move") in ("up", "down"):
        ts = m["topics"]
        i = ts.index(tp)
        j = i - 1 if d["move"] == "up" else i + 1
        if 0 <= j < len(ts):
            ts[i], ts[j] = ts[j], ts[i]
    save_match_meta(m)
    return jsonify(ok=True)


@app.route("/match/<mid>/topics/<tid>/delete", methods=["POST"])
def topic_delete(mid, tid):
    """Thema auflösen — die Marker selbst bleiben."""
    m = _match_for_edit(mid)
    tp = _topic(m, tid)
    m["topics"].remove(tp)
    save_match_meta(m)
    audit("topic_delete", mid, tp.get("title", ""))
    if request.is_json:
        return jsonify(ok=True)
    return redirect(url_for("match_markierungen", mid=mid))


@app.route("/match/<mid>/topics/auto", methods=["POST"])
def topic_auto(mid):
    """Freie Marker automatisch bündeln: je Art ein Thema (vorhandenes Thema gleichen Titels
    wird ergänzt). Danach von Hand umbenennen/umsortieren."""
    m = _match_for_edit(mid)
    idx = topic_index(m)
    free = [h for h in all_marks(m) if _key(h["user"], h["t"], h["type"]) not in idx]
    if not isinstance(m.get("topics"), list):
        m["topics"] = []
    topics = m["topics"]
    made = 0
    for typ in sorted({h["type"] for h in free}):
        items = [{"user": h["user"], "t": h["t"], "type": h["type"]} for h in free if h["type"] == typ]
        tp = next((t for t in topics if t.get("title") == typ), None)
        if tp:
            tp["items"] += items
        elif len(topics) < MAX_TOPICS:
            topics.append({"id": uuid.uuid4().hex[:8], "title": typ, "note": "", "by": cur(),
                           "created": time.time(), "items": items})
            made += 1
    save_match_meta(m)
    audit("topic_auto", mid, f"{made} Themen aus {len(free)} freien Markern")
    return jsonify(ok=True, created=made, grouped=len(free))
