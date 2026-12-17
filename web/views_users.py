"""Nutzerverwaltung: Anlegen, Rollen, Einwilligung, Passwörter, Löschen/Umbenennen (Löschkonzept), Datenauskunft."""
import datetime
import json

from flask import abort, jsonify, redirect, request, session, url_for
from pathlib import Path
from werkzeug.security import generate_password_hash
from werkzeug.utils import secure_filename

from auth import (ACTIVITY, CONSENT_STATES, _rec_has, anonymize_audit, assignable_roles, audit, can_manage_user, cur, is_admin, load_groups, load_users, load_vereine, read_audit, save_groups, save_users, trainers_in_verein, verein_name, verein_of)
from core import MIN_PW, ROLES, SKETCH_DIR, app, jobs, matches
from persist import _save_players, save_job_meta, save_match_meta
from views_label import _label_file
import store                          # noqa: E402


@app.route("/admin/add", methods=["POST"])
def admin_add():
    u, p = request.form.get("username", "").strip(), request.form.get("password", "")
    allowed = set(assignable_roles())
    wanted = request.form.getlist("roles") or [request.form.get("role", "trainer")]   # Rückfall: Einzel-Feld 'role'
    roles = [r for r in wanted if r in allowed]
    if len(roles) != len(wanted):      # z. B. Manager will einen Admin anlegen: kein stiller Rückfall
        abort(403)
    if not roles:
        abort(403)
    if is_admin():
        vereine = load_vereine()
        vid = request.form.get("verein", "")
        if vid not in vereine:
            vid = next(iter(vereine), None)
    else:
        vid = verein_of(cur())      # Manager: immer eigener Verein
    users = load_users()
    if u and len(p) >= MIN_PW and u not in users and vid:
        users[u] = {"hash": generate_password_hash(p),
                    "roles": sorted(set(roles), key=ROLES.index), "verein": vid}
        email = (request.form.get("email") or "").strip()[:200]
        if email:
            users[u]["email"] = email
        if "spieler" in roles:
            users[u]["consent"] = {"status": "fehlt"}
        save_users(users)
        audit("user_add", u, ",".join(roles))
    return redirect(url_for("admin"))


@app.route("/admin/trainer", methods=["POST"])
def admin_trainer():
    """Trainer-Zuordnung eines Spielers setzen (mehrere möglich)."""
    u = request.form.get("username", "")
    if not can_manage_user(u):
        abort(403)
    users = load_users()
    if u in users and _rec_has(users[u], "spieler"):
        valid_tr = set(trainers_in_verein(users[u].get("verein")))
        trs = sorted(t for t in request.form.getlist("trainers") if t in valid_tr)
        if trs:
            users[u]["trainers"] = trs
        else:
            users[u].pop("trainers", None)
        users[u].pop("trainer", None)       # Alt-Feld entfernen
        save_users(users)
    return redirect(url_for("admin"))


@app.route("/admin/role", methods=["POST"])
def admin_role():
    u = request.form.get("username", "")
    if not can_manage_user(u):
        abort(403)
    allowed = set(assignable_roles())
    roles = sorted({r for r in request.form.getlist("roles") if r in allowed}, key=ROLES.index)
    users = load_users()
    if u in users and roles:
        users[u]["roles"] = roles
        users[u].pop("role", None)      # Alt-Feld entfernen, 'roles' ist maßgeblich
        save_users(users)
        audit("role_change", u, ",".join(roles))
    return redirect(url_for("admin"))


@app.route("/admin/consent", methods=["POST"])
def admin_consent():
    """Einwilligungsstatus eines Spielers setzen (Admin/Manager im eigenen Verein)."""
    u = request.form.get("username", "")
    if not can_manage_user(u):
        abort(403)
    st = request.form.get("status", "")
    if st not in CONSENT_STATES:
        abort(400)
    users = load_users()
    if u in users:
        users[u]["consent"] = {"status": st, "date": datetime.date.today().isoformat(),
                               "by": cur(), "note": (request.form.get("note") or "").strip()[:200]}
        save_users(users)
        audit("consent_change", u, st)
        if st != "erteilt":
            # Widerruf/fehlend: Einzel-Freigaben und Track-Zuordnungen sofort entfernen
            for mm in matches.values():
                if u in (mm.get("shared") or []):
                    mm["shared"] = [x for x in mm["shared"] if x != u]
                    save_match_meta(mm)
            for j in jobs.values():
                pl = j.get("players") or {}
                hit = [tid for tid, rec in pl.items() if rec.get("user") == u]
                if hit:
                    for tid in hit:
                        pl.pop(tid, None)
                    _save_players(j)
    if request.form.get("ajax"):
        return jsonify(ok=True, status=st)
    return redirect(url_for("admin"))


@app.route("/admin/email", methods=["POST"])
def admin_email():
    """E-Mail-Adresse setzen (eigene, oder als Admin/Manager für verwaltete Nutzer)."""
    u = request.form.get("username", "") or cur()
    if u != cur() and not can_manage_user(u):
        abort(403)
    users = load_users()
    if u in users:
        email = (request.form.get("email") or "").strip()[:200]
        if email:
            users[u]["email"] = email
        else:
            users[u].pop("email", None)
        save_users(users)
    return redirect(url_for("admin"))


@app.route("/admin/delete", methods=["POST"])
def admin_delete():
    u = request.form.get("username", "")
    if not can_manage_user(u):
        abort(403)
    if delete_user(u):
        audit("user_delete", u)
        if u == cur():
            session.pop("user", None)
            return redirect(url_for("login"))
    return redirect(url_for("admin"))


def delete_user(u):
    """Konto löschen inkl. Löschkonzept (Gruppen, Freigaben, Marker, Skizzen, Zuordnungen)."""
    users = load_users()
    if u not in users or len(users) <= 1:
        return False
    users.pop(u)
    # Reste aufräumen, damit der Nutzer nirgends als „Geist" hängen bleibt:
    for rec in users.values():
        tr = rec.get("trainers")
        if isinstance(tr, list) and u in tr:
            rec["trainers"] = [t for t in tr if t != u]
        elif rec.get("trainer") == u:
            rec["trainer"] = ""
    save_users(users)
    purge_user_data(u)
    return True


def rename_user(old, new):
    """Benutzername überall umziehen: Konto, Gruppen, Trainer-Listen, Spiele (Besitzer,
    Freigaben, Szenen, Skizzen), Analysen (gestartet von, Spieler-Zuordnungen, Ablehnungen),
    Download-Links, Protokoll. Passwort und alles Weitere bleiben."""
    users = load_users()
    if old not in users or new in users or not new:
        return False
    users[new] = users.pop(old)
    for rec in users.values():
        tr = rec.get("trainers")
        if isinstance(tr, list) and old in tr:
            rec["trainers"] = sorted(new if t == old else t for t in tr)
        elif rec.get("trainer") == old:
            rec["trainer"] = new
    save_users(users)
    g = load_groups()
    gch = False
    for grp in g.values():
        for kind in ("players", "trainers"):
            lst = grp.get(kind) or []
            if old in lst:
                grp[kind] = sorted(new if x == old else x for x in lst)
                gch = True
    if gch:
        save_groups(g)
    for mm in matches.values():
        ch = False
        if mm.get("owner") == old:
            mm["owner"] = new
            ch = True
        if old in (mm.get("shared") or []):
            mm["shared"] = sorted(new if x == old else x for x in mm["shared"])
            ch = True
        for key in ("user_highlights", "sketches"):
            d = mm.get(key) or {}
            if old in d:
                d[new] = d.pop(old)
                ch = True
        for tp in mm.get("topics") or []:
            if tp.get("by") == old:
                tp["by"] = new
                ch = True
            for it in tp.get("items") or []:
                if it.get("user") == old:
                    it["user"] = new
                    ch = True
        if ch:
            save_match_meta(mm)
    for j in jobs.values():
        ch = False
        if j.get("started_by") == old:
            j["started_by"] = new
            ch = True
        for rec in (j.get("players") or {}).values():
            for k in ("user", "by"):
                if rec.get(k) == old:
                    rec[k] = new
                    ch = True
        for tid, us in list((j.get("rejected") or {}).items()):
            if old in us:
                j["rejected"][tid] = sorted(new if x == old else x for x in us)
                ch = True
        if ch:
            save_job_meta(j)
    for t, d in store.all_rows("shares").items():
        if d.get("created_by") == old:
            d["created_by"] = new
            store.put_row("shares", t, d)
    store.audit_rename(old, new)
    return True


def purge_user_data(u):
    """Löschkonzept: alles entfernen, was an einem Konto hängt (Gruppen, Freigaben,
    Marker, Skizzen, Track-Zuordnungen); Ball-Labels und Protokoll werden anonymisiert."""
    g = load_groups()
    gch = False
    for grp in g.values():
        for kind in ("players", "trainers"):
            lst = grp.get(kind) or []
            if u in lst:
                grp[kind] = [x for x in lst if x != u]
                gch = True
    if gch:
        save_groups(g)
    for mm in matches.values():
        ch = False
        if u in (mm.get("shared") or []):
            mm["shared"] = [x for x in mm["shared"] if x != u]
            ch = True
        for tp in mm.get("topics") or []:
            n0 = len(tp.get("items") or [])
            tp["items"] = [it for it in tp.get("items") or [] if it.get("user") != u]
            if tp.get("by") == u:
                tp["by"] = "[gelöscht]"
                ch = True
            ch = ch or len(tp["items"]) != n0
        if u in (mm.get("user_highlights") or {}):
            mm["user_highlights"].pop(u, None)
            ch = True
        sk = (mm.get("sketches") or {}).get(u)
        if sk:
            for x in sk:
                for ext in ("jpg", "png"):
                    try:
                        (SKETCH_DIR / f"{mm['id']}_{x['id']}.{ext}").unlink()
                    except OSError:
                        pass
            mm["sketches"].pop(u, None)
            ch = True
        if ch:
            save_match_meta(mm)
    for j in jobs.values():
        pl = j.get("players") or {}
        hit = [tid for tid, rec in pl.items() if rec.get("user") == u]
        if hit:
            for tid in hit:
                pl.pop(tid, None)
            _save_players(j)
        if j.get("started_by") == u:
            j["started_by"] = "[gelöscht]"
        # Ball-Labels: Inhalt bleibt (Trainingsdaten ohne Personenbezug), Name weg
        lp = Path(_label_file(j))
        if lp.exists():
            try:
                lines = lp.read_text(encoding="utf-8").splitlines()
                out = []
                for ln in lines:
                    try:
                        r = json.loads(ln)
                        if r.get("user") == u:
                            r["user"] = "[gelöscht]"
                        out.append(json.dumps(r))
                    except Exception:
                        pass
                lp.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
            except OSError:
                pass
    ACTIVITY.pop(u, None)
    anonymize_audit(u)


def user_data_export(u):
    """Auskunft: alles, was zu einem Konto gespeichert ist (ohne Passwort-Hash)."""
    users = load_users()
    rec = dict(users.get(u) or {})
    rec.pop("hash", None)
    out = {"konto": {"name": u, **rec}, "exportiert": datetime.datetime.now().isoformat(timespec="seconds"),
           "gruppen": [{"name": g.get("name"), "verein": verein_name(g.get("verein")),
                        "als": "Trainer" if u in (g.get("trainers") or []) else "Spieler"}
                       for g in load_groups().values()
                       if u in (g.get("players") or []) or u in (g.get("trainers") or [])],
           "spiele": [], "zuordnungen": [], "ball_labels": 0, "protokoll": read_audit(100000, user=u)[::-1]}
    for mm in matches.values():
        entry = {}
        if mm.get("owner") == u:
            entry["besitzer"] = True
        if u in (mm.get("shared") or []):
            entry["freigegeben"] = True
        hl = (mm.get("user_highlights") or {}).get(u)
        if hl:
            entry["marker"] = hl
        sk = (mm.get("sketches") or {}).get(u)
        if sk:
            entry["skizzen"] = sk
        if entry:
            entry.update(spiel=f"{mm.get('home')} vs {mm.get('away')}", datum=mm.get("date"), id=mm["id"])
            out["spiele"].append(entry)
    for j in jobs.values():
        for tid, r in (j.get("players") or {}).items():
            if r.get("user") == u:
                mm = matches.get(j.get("match_id")) or {}
                out["zuordnungen"].append({"analyse": j["id"], "spiel": f"{mm.get('home')} vs {mm.get('away')}",
                                           "track": tid, "durch": r.get("by"), "wann": r.get("ts")})
        lp = Path(_label_file(j))
        if lp.exists():
            out["ball_labels"] += sum(1 for ln in lp.read_text(encoding="utf-8").splitlines()
                                      if f'"user": "{u}"' in ln)
    return out


@app.route("/admin/export/<name>")
def admin_export(name):
    if not can_manage_user(name):
        abort(403)
    audit("user_export", name)
    data = json.dumps(user_data_export(name), indent=2, ensure_ascii=False)
    return app.response_class(data, mimetype="application/json",
                              headers={"Content-Disposition": f'attachment; filename="auskunft_{secure_filename(name)}.json"'})


@app.route("/me/export")
def me_export():
    """Jeder Nutzer kann seine eigenen Daten exportieren (Recht auf Auskunft)."""
    audit("self_export", cur())
    data = json.dumps(user_data_export(cur()), indent=2, ensure_ascii=False)
    return app.response_class(data, mimetype="application/json",
                              headers={"Content-Disposition": f'attachment; filename="meine_daten_{secure_filename(cur())}.json"'})


@app.route("/admin/password", methods=["POST"])
def admin_password():
    me, p = cur(), request.form.get("password", "")
    users = load_users()
    if me in users and len(p) >= MIN_PW:
        users[me]["hash"] = generate_password_hash(p)
        save_users(users)
        audit("password_change", me)
    return redirect(url_for("admin"))


@app.route("/admin/setpw", methods=["POST"])
def admin_setpw():
    """Passwort eines anderen Nutzers zurücksetzen (Admin global, Manager im Verein)."""
    u, p = request.form.get("username", ""), request.form.get("password", "")
    if not can_manage_user(u):
        abort(403)
    users = load_users()
    if u in users and len(p) >= MIN_PW:
        users[u]["hash"] = generate_password_hash(p)
        save_users(users)
        audit("password_reset", u)
    return redirect(url_for("admin"))
