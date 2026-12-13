"""Mannschaften (Gruppen) verwalten."""
import re
import uuid

from flask import abort, jsonify, redirect, render_template, request, url_for

from core import app, matches
from werkzeug.security import generate_password_hash

from auth import (_slug, audit, can_analyze, coaches_in_verein, cur, edit_users, group_can_manage, has_role, is_admin, load_groups,
                  load_users, load_vereine, my_groups, players_in_verein, require, save_groups, trainer_can_manage_player, verein_of)
from core import MIN_PW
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
            "can_manage": group_can_manage(grp),
            # Spieler-Konten, deren Passwort der Trainer setzen darf (keine Trainer/Manager-Konten)
            "pw_players": [p for p in (grp.get("players") or []) if trainer_can_manage_player(grp, p)]})
    if is_admin():
        create_vereine = [{"vid": vid, "name": v.get("name")} for vid, v in vereine.items()]
    else:
        vv = verein_of(cur())
        create_vereine = [{"vid": vv, "name": vlabel(vv)}] if vv else []
    return render_template("team.html", me=cur(), admin=is_admin(), min_pw=MIN_PW, err=request.args.get("err"),
                           groups=groups, create_vereine=create_vereine)


def _name_taken(g, vid, name, except_gid=None):
    """Mannschaftsnamen sind je Verein eindeutig (ohne Groß/Klein) — sie stecken in den
    Benutzernamen der Spieler (vorname-mannschaft)."""
    n = _slug(name)
    return any(k != except_gid and grp.get("verein") == vid and _slug(grp.get("name")) == n for k, grp in g.items())


@app.route("/group/new", methods=["POST"])
def group_new():
    require(can_analyze())
    name = request.form.get("name", "").strip()[:80]
    vid = request.form.get("verein", "") if is_admin() else verein_of(cur())
    if name and vid in load_vereine():
        g = load_groups()
        if _name_taken(g, vid, name):
            return redirect(url_for("team", err=f"Es gibt im Verein schon eine Mannschaft „{name}“."))
        # Trainer, der anlegt, ist automatisch Trainer-Mitglied
        trs = [cur()] if (has_role(cur(), "trainer") or has_role(cur(), "analyst")) else []
        g[uuid.uuid4().hex[:12]] = {"verein": vid, "name": name, "players": [], "trainers": trs}
        save_groups(g)
    return redirect(url_for("team"))


def pattern_players(grp, users):
    """Spieler der Mannschaft, deren Benutzername nach dem Muster vorname-mannschaft gebildet ist
    (nur reine Spieler-Konten) -> [(name, vorname-teil)]."""
    suf = "-" + _slug(grp.get("name") or "")
    out = []
    for p in grp.get("players") or []:
        rec = users.get(p) or {}
        if p.endswith(suf) and len(p) > len(suf) and not (set(rec.get("roles") or [rec.get("role", "")]) - {"spieler", "viewer"}):
            out.append((p, p[:-len(suf)]))
    return out


@app.route("/group/rename", methods=["POST"])
def group_rename():
    """Umbenennen — beim Jugendwechsel (D-Jugend -> C-Jugend) entscheidet der Trainer, was mit
    den Spieler-Konten passiert: Benutzernamen mitziehen (max-d-jugend -> max-c-jugend),
    Spieler löschen (Konten weg, Löschkonzept) oder Namen lassen."""
    require(can_analyze())
    gid, new = request.form.get("gid", ""), request.form.get("new", "").strip()[:80]
    mode = request.form.get("players", "keep")
    g = load_groups()
    grp = g.get(gid)
    if not grp or not group_can_manage(grp) or not new:
        return redirect(url_for("team"))
    if _name_taken(g, grp.get("verein"), new, except_gid=gid):
        return redirect(url_for("team", err=f"Es gibt im Verein schon eine Mannschaft „{new}“."))
    old = grp.get("name") or ""
    from views_admin import delete_user, rename_user
    users = load_users()
    affected = pattern_players(grp, users) if _slug(old) != _slug(new) else []
    changes = []
    if mode == "delete":
        for p, _ in affected:
            if delete_user(p):
                changes.append((p, None))
                audit("user_delete", p, f"Jugendwechsel {old} -> {new}")
        g = load_groups()               # Gruppen wurden durch delete_user verändert
        grp = g[gid]
    elif mode == "rename":
        newsuf = "-" + _slug(new)
        for p, vor in affected:
            target, n = vor + newsuf, 1
            while target in users and target != p:
                n += 1
                target = f"{vor}{n}{newsuf}"
            if rename_user(p, target):
                users = load_users()
                changes.append((p, target))
        audit("user_rename", f"{len(changes)} Spieler", f"Jugendwechsel {old} -> {new}")
        g = load_groups()
        grp = g[gid]
    grp["name"] = new
    save_groups(g)
    audit("group_rename", gid, f"{old} -> {new}")
    if changes:
        return render_template("team_rename.html", grp=grp, gid=gid, old=old, new=new, mode=mode, changes=changes)
    return redirect(url_for("team") + f"#g-{gid}")


@app.route("/group/<gid>/rename_preview")
def group_rename_preview(gid):
    """Für den Dialog: wie viele Spieler-Konten wären vom Jugendwechsel betroffen?"""
    require(can_analyze())
    grp = load_groups().get(gid)
    if not grp or not group_can_manage(grp):
        abort(403)
    aff = pattern_players(grp, load_users())
    return jsonify(n=len(aff), total=len(grp.get("players") or []), names=[p for p, _ in aff][:200])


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


# ── Spieler durch den Trainer verwalten ─────────────────────────────────────
@app.route("/team/player/new", methods=["POST"])
def team_player_new():
    """Trainer legt ein Spieler-Konto im Verein der Mannschaft an und nimmt es direkt auf."""
    require(can_analyze())
    gid = request.form.get("gid", "")
    u, p = request.form.get("username", "").strip(), request.form.get("password", "")
    g = load_groups()
    grp = g.get(gid)
    if not grp or not group_can_manage(grp):
        abort(403)
    if not u or len(u) > 40 or any(ch in u for ch in "/\\ \t") or len(p) < MIN_PW:
        abort(400, f"Benutzername ohne Leer-/Sonderzeichen, Passwort mindestens {MIN_PW} Zeichen.")
    with edit_users() as users:
        if u in users:
            abort(400, "Benutzername ist schon vergeben.")
        users[u] = {"hash": generate_password_hash(p), "roles": ["spieler"], "verein": grp.get("verein"),
                    "consent": {"status": "fehlt"}}
    grp.setdefault("players", [])
    if u not in grp["players"]:
        grp["players"].append(u)
        grp["players"].sort()
        save_groups(g)
    audit("user_add", u, f"spieler (durch Trainer, Mannschaft {grp.get('name')})")
    return redirect(url_for("team") + f"#g-{gid}")


@app.route("/team/player/password", methods=["POST"])
def team_player_password():
    """Trainer setzt das Passwort eines Spielers seiner Mannschaft neu (AJAX)."""
    require(can_analyze())
    gid, who, p = request.form.get("gid", ""), request.form.get("who", ""), request.form.get("password", "")
    grp = load_groups().get(gid)
    if not trainer_can_manage_player(grp, who):
        abort(403)
    if len(p) < MIN_PW:
        return jsonify(ok=False, error=f"Passwort mindestens {MIN_PW} Zeichen."), 400
    with edit_users() as users:
        if who not in users:
            abort(404)
        users[who]["hash"] = generate_password_hash(p)
    audit("password_reset", who, f"durch Trainer ({grp.get('name')})")
    return jsonify(ok=True)


_PW_WORDS = ("rot", "blau", "gruen", "gelb", "weiss", "ball", "tor", "ecke", "flanke", "pass", "sprint", "elfer",
             "abseits", "anstoss", "kapitaen", "latte", "pfosten", "netz", "rasen", "trikot")


def _gen_pw():
    """Lesbares Startpasswort: wort-wort-zahl (Spieler sollen es beim ersten Login ändern)."""
    import secrets
    return f"{secrets.choice(_PW_WORDS)}-{secrets.choice(_PW_WORDS)}-{secrets.randbelow(90) + 10}"


def batch_username(vorname, grp, users):
    """Benutzername = vorname-gruppe (klein, ohne Umlaute/Sonderzeichen), z. B. max-d1;
    bei zwei gleichen Vornamen max2-d1, max3-d1 …"""
    v, gslug = _slug(vorname), _slug(grp.get("name") or "team")
    if not v:
        return None
    cand, n = f"{v}-{gslug}", 1
    while cand in users:
        n += 1
        cand = f"{v}{n}-{gslug}"
    return cand


@app.route("/team/player/batch", methods=["POST"])
def team_player_batch():
    """Mehrere Spieler auf einmal anlegen und in die Mannschaft aufnehmen.
    Eine Zeile je Spieler: Vorname, optional Passwort dahinter (Leerzeichen, Komma oder
    Semikolon). Benutzername = vorname-gruppe; ohne Passwort wird eins erzeugt. Ergebnis: Liste
    mit den Kennwörtern zum Weitergeben — gespeichert wird nur der Hash, die Liste gibt es nur jetzt."""
    require(can_analyze())
    gid = request.form.get("gid", "")
    g = load_groups()
    grp = g.get(gid)
    if not grp or not group_can_manage(grp):
        abort(403)
    vid = grp.get("verein")
    rows, seen = [], set()
    with edit_users() as users:
        for raw in (request.form.get("lines") or "").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p for p in re.split(r"[\s,;]+", line) if p]
            vorname, pw = parts[0][:40], (parts[1] if len(parts) > 1 else "")
            # Vorname, der schon ein Benutzername dieser Mannschaft ist (z. B. "max-d1" aus einer
            # früheren Liste): nur aufnehmen, nicht doppelt anlegen. Derselbe Vorname zweimal in
            # EINER Liste sind dagegen zwei Kinder -> max-d1 und max2-d1.
            existing = next((n for n in users if n == _slug(vorname) + "-" + _slug(grp.get("name") or "team")
                             or n == vorname.lower()), None)
            if _slug(vorname) in seen:
                existing = None
            seen.add(_slug(vorname))
            if existing and existing in (grp.get("players") or []):
                rows.append({"vorname": vorname, "name": existing, "status": "schon in der Mannschaft", "pw": ""})
                continue
            if existing and users[existing].get("verein") == vid \
                    and not (set(users[existing].get("roles") or [users[existing].get("role", "")]) - {"spieler", "viewer"}):
                name = existing
                rows.append({"vorname": vorname, "name": name, "status": "schon vorhanden — nur aufgenommen", "pw": ""})
            else:
                name = batch_username(vorname, grp, users)
                if not name:
                    rows.append({"vorname": vorname, "name": "", "status": "übersprungen: kein brauchbarer Vorname"})
                    continue
                if pw and len(pw) < MIN_PW:
                    rows.append({"vorname": vorname, "name": name, "status": f"übersprungen: Passwort kürzer als {MIN_PW}"})
                    continue
                pw = pw or _gen_pw()
                users[name] = {"hash": generate_password_hash(pw), "roles": ["spieler"], "verein": vid,
                               "display": vorname, "consent": {"status": "fehlt"}}
                rows.append({"vorname": vorname, "name": name, "status": "angelegt", "pw": pw})
            lst = grp.setdefault("players", [])
            if name not in lst:
                lst.append(name)
    grp["players"].sort()
    save_groups(g)
    created = [r["name"] for r in rows if r["status"] == "angelegt"]
    if created:
        audit("user_add", ", ".join(created[:20]) + (" …" if len(created) > 20 else ""),
              f"{len(created)} Spieler per Liste (Mannschaft {grp.get('name')})")
    return render_template("team_batch.html", grp=grp, gid=gid, rows=rows, host=request.host,
                           n_new=len(created), n_add=sum(1 for r in rows if r.get("pw") == ""),
                           n_skip=sum(1 for r in rows if r["status"].startswith("übersprungen")))
