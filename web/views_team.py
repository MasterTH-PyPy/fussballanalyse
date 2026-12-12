"""Mannschaften (Gruppen) verwalten."""
import uuid

from flask import abort, jsonify, redirect, render_template, request, url_for

from core import app, matches
from auth import (can_analyze, coaches_in_verein, cur, group_can_manage, has_role, is_admin, load_groups, load_vereine, my_groups, players_in_verein, require, save_groups, verein_of)
from persist import match_analyses, save_match_meta

# ── Gruppen (= Mannschaften): Spieler UND Trainer sind Mitglieder der Gruppe ──
@app.route("/team")
def team():
    require(can_analyze())
    vereine = load_vereine()

    def vlabel(vid):
        return (vereine.get(vid) or {}).get("name", "—")

    groups = []
    for gid, grp in sorted(my_groups().items(),
                           key=lambda kv: (vlabel(kv[1].get("verein")), (kv[1].get("name") or "").lower())):
        vid = grp.get("verein")
        groups.append({
            "gid": gid, "name": grp.get("name", ""), "verein": vid, "verein_name": vlabel(vid),
            "players": grp.get("players") or [], "trainers": grp.get("trainers") or [],
            "vplayers": players_in_verein(vid), "vtrainers": coaches_in_verein(vid),
            "can_manage": group_can_manage(grp)})
    if is_admin():
        create_vereine = [{"vid": vid, "name": v.get("name")} for vid, v in vereine.items()]
    else:
        vv = verein_of(cur())
        create_vereine = [{"vid": vv, "name": vlabel(vv)}] if vv else []
    return render_template("team.html", me=cur(), admin=is_admin(),
                           groups=groups, create_vereine=create_vereine)


@app.route("/group/new", methods=["POST"])
def group_new():
    require(can_analyze())
    name = request.form.get("name", "").strip()[:80]
    vid = request.form.get("verein", "") if is_admin() else verein_of(cur())
    if name and vid in load_vereine():
        g = load_groups()
        # Trainer, der anlegt, ist automatisch Trainer-Mitglied
        trs = [cur()] if (has_role(cur(), "trainer") or has_role(cur(), "analyst")) else []
        g[uuid.uuid4().hex[:12]] = {"verein": vid, "name": name, "players": [], "trainers": trs}
        save_groups(g)
    return redirect(url_for("team"))


@app.route("/group/rename", methods=["POST"])
def group_rename():
    require(can_analyze())
    gid, new = request.form.get("gid", ""), request.form.get("new", "").strip()[:80]
    g = load_groups()
    if gid in g and group_can_manage(g[gid]) and new:
        g[gid]["name"] = new
        save_groups(g)
    return redirect(url_for("team"))


@app.route("/group/delete", methods=["POST"])
def group_delete():
    require(can_analyze())
    gid = request.form.get("gid", "")
    g = load_groups()
    if gid in g and group_can_manage(g[gid]):
        g.pop(gid)
        save_groups(g)
        for mm in matches.values():                 # Gruppe aus allen Freigaben entfernen
            if gid in (mm.get("shared_groups") or []):
                mm["shared_groups"] = [x for x in mm["shared_groups"] if x != gid]
                save_match_meta(mm)
                for j in match_analyses(mm["id"]):
                    j["shared_groups"] = mm["shared_groups"]
    return redirect(url_for("team"))


@app.route("/group/member", methods=["POST"])
def group_member():
    """Spieler oder Trainer per Klick zur Gruppe hinzufügen/entfernen (AJAX)."""
    require(can_analyze())
    gid = request.form.get("gid", "")
    who = request.form.get("who", "")
    kind = request.form.get("kind", "")        # "players" | "trainers"
    act = request.form.get("act", "")
    g = load_groups()
    grp = g.get(gid)
    if not grp or not group_can_manage(grp) or kind not in ("players", "trainers"):
        abort(403)
    vid = grp.get("verein")
    valid = set(players_in_verein(vid) if kind == "players" else coaches_in_verein(vid))
    lst = grp.setdefault(kind, [])
    if act == "add" and who in valid and who not in lst:
        lst.append(who)
        lst.sort()
        save_groups(g)
    elif act == "remove" and who in lst:        # Entfernen immer erlaubt (auch Reste)
        lst.remove(who)
        save_groups(g)
    if request.form.get("ajax"):
        return jsonify(players=grp.get("players", []), trainers=grp.get("trainers", []))
    return redirect(url_for("team"))
