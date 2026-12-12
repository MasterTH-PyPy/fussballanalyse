"""Seiten: Ersteinrichtung, Login/Logout, Datenschutz."""
from flask import redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from core import MIN_PW, app, load_settings
from auth import (_client_ip, audit, cur, load_users, login_blocked, login_failed, login_ok, save_users)

# ── Auth-Seiten ──────────────────────────────────────────────────────────────
@app.route("/first-run", methods=["GET", "POST"])
def first_run():
    if load_users():
        return redirect(url_for("login"))
    if request.method == "POST":
        u, p = request.form.get("username", "").strip(), request.form.get("password", "")
        if u and len(p) >= MIN_PW:
            save_users({u: {"hash": generate_password_hash(p), "role": "admin"}})
            session["user"] = u
            session.permanent = True
            audit("login", u, "erstes Konto angelegt", user=u)
            return redirect(url_for("index"))
        return render_template("login.html", first=True, err=f"Benutzername und Passwort (mind. {MIN_PW} Zeichen) nötig.")
    return render_template("login.html", first=True)


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        u, p = request.form.get("username", "").strip(), request.form.get("password", "")
        ip = _client_ip()
        wait = login_blocked(u, ip)
        if wait:
            audit("login_blocked", u, f"{wait}s", user=u)
            return render_template("login.html", err=f"Zu viele Fehlversuche — bitte {wait} s warten.")
        users = load_users()
        if u in users and check_password_hash(users[u]["hash"], p):
            session.clear()
            session["user"] = u
            session.permanent = True
            login_ok(u, ip)
            audit("login", u, user=u)
            return redirect(url_for("index"))
        login_failed(u, ip)
        audit("login_fail", u, user=u)
        return render_template("login.html", err="Login fehlgeschlagen.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    audit("logout", cur() or "")
    session.pop("user", None)
    return redirect(url_for("login"))


DEFAULT_PRIVACY = """<h2>Datenschutzhinweise</h2>
<p>Diese Plattform dient der sportlichen Analyse von Spielen des Vereins. Verantwortlich im Sinne der DSGVO ist der
Verein; Betreiber der Technik ist der auf der Admin-Seite genannte Ansprechpartner.</p>
<p><b>Was wird gespeichert?</b> Spielvideos, daraus berechnete Positions-/Bewegungsdaten (ohne Gesichtserkennung),
von Trainern und Spielern gesetzte Marker und Skizzen, Benutzerkonten (Name, Rolle, Verein, optional E-Mail) sowie
ein Zugriffsprotokoll (wer hat wann welches Spiel/Video geöffnet).</p>
<p><b>Rechtsgrundlage</b> ist die Einwilligung der Spielerinnen und Spieler bzw. ihrer Erziehungsberechtigten.
Ohne erteilte Einwilligung werden Spiele für ein Spielerkonto nicht freigegeben und keine Namen mit
Bewegungsdaten verknüpft. Gegnerische Spieler werden nie namentlich erfasst.</p>
<p><b>Wer sieht was?</b> Nur angemeldete Nutzer des eigenen Vereins, und nur die Spiele, die ein Trainer ausdrücklich
freigegeben hat. Es gibt keine öffentlichen Links. Clips werden nur auf ausdrücklichen Wunsch erzeugt und nach kurzer
Zeit automatisch gelöscht.</p>
<p><b>Speicherdauer:</b> Videos werden nach der vom Verein festgelegten Frist automatisch gelöscht; das Zugriffsprotokoll
nach der eingestellten Frist. Beim Löschen eines Kontos werden alle damit verknüpften Marker, Skizzen und Zuordnungen
entfernt.</p>
<p><b>Deine Rechte:</b> Auskunft (Export aller zu dir gespeicherten Daten), Berichtigung, Löschung und Widerruf der
Einwilligung — jederzeit beim Trainer oder Verein.</p>"""


@app.route("/datenschutz")
def datenschutz():
    txt = (load_settings().get("privacy_text") or "").strip() or DEFAULT_PRIVACY
    return render_template("datenschutz.html", text=txt, logged=bool(cur()))
