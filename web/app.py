"""Fußballanalyse – Web-Einstieg (gunicorn app:app).

Die Anwendung ist in Module zerlegt; dieses Modul lädt sie in der richtigen
Reihenfolge, startet Migration/Rebuild und exportiert alle Namen (Tests,
Shell-Zugriff).
"""
import os

import core, auth, engine, persist                         # noqa: E401,F401
import views_auth, views_admin, views_label, views_verein, views_users   # noqa: E401,F401
import views_team, views_match, views_marks                 # noqa: E401,F401
import views_report, views_motion, views_sketch, views_upload  # noqa: E401,F401
import views_job, views_storage, views_download, selftest, preview   # noqa: E401,F401
from core import app                                        # noqa: F401

for _m in (core, auth, engine, persist, views_auth, views_admin, views_label, views_verein, views_users,
           views_team, views_match, views_marks,
           views_report, views_motion, views_sketch, views_upload, views_job, views_storage, views_download):
    globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})

preview.bind(persist.save_match_meta, auth.audit)
persist.run_migrations()
persist.rebuild_from_disk()
preview.start(core.matches)
core.remove_core_dumps()
views_storage.start_housekeeping()
selftest.run_on_start()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), threaded=True)
