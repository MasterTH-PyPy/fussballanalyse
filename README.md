# Fußballanalyse — Jugendspiel-Video-Analyse

Automatische Analyse von Jugend-Fußballspielen: Spieler- und Ball-Erkennung,
Tracking über das ganze Spiel, perspektivisch Team-Zuordnung und das
automatische Herausfiltern von Szenen/Highlights (Pässe, Schüsse, Tore).

Läuft auf **Intel Arc (B60 / XPU)** über **OpenVINO** — keine CUDA-Hardware nötig.

## Stack

- **Detection:** Ultralytics **YOLO26**, exportiert nach **OpenVINO** (läuft auf der Arc-GPU)
- **Tracking:** ByteTrack / BoT-SORT (Identität frameübergreifend — kein Re-ID pro Frame)
- **Video/GUI:** OpenCV
- Geplant: Team-Klassifikation (Embedding-Clustering), Event-Erkennung, Web-Oberfläche

---

## Installation auf frischem Debian 13 (Trixie), CLI-only

Reihenfolge von einem nackten `debian-13` ohne Desktop bis zum laufenden Benchmark.
Alle Befehle als `root` oder mit `sudo`.

### 1. System-Grundpakete

```bash
apt update && apt upgrade -y
apt install -y git ffmpeg python3 python3-venv python3-pip \
               libgl1 libglib2.0-0
```

`ffmpeg` wird für Video-Decode (und optional VAAPI-Hardware-Decode) gebraucht,
`libgl1`/`libglib2.0-0` sind die OpenCV-Laufzeitabhängigkeiten.

### 2. Intel-Arc-GPU-Treiber (für OpenVINO auf der GPU)

OpenVINO selbst kommt später per pip. Was das System braucht, ist der
**User-Mode-Treiber**: OpenCL + oneAPI Level Zero. Außerdem die GPU-Firmware.

```bash
# GuC/HuC-Firmware der Arc (non-free-firmware ist in Debian 13 standardmäßig aktiv)
apt install -y firmware-misc-nonfree

# Compute-Runtime: OpenCL-ICD + Level-Zero-Treiber + Tools
apt install -y intel-opencl-icd libze-intel-gpu1 libze1 intel-ocloc \
               clinfo intel-gpu-tools
```

Prüfen, ob die GPU erkannt wird:

```bash
ls -l /dev/dri/renderD*          # Render-Node muss existieren
clinfo | grep -i "Device Name"   # sollte die Arc nennen
```

> **Battlemage-Hinweis (B-Serie, also auch B60):** Die B-Serie braucht einen
> ausreichend neuen Kernel. Der Debian-13-Stock-Kernel (6.12) hatte bei
> B-Series-Karten teils einen `xe`-Probe-Fehler (`probe with driver xe failed
> with error -110`). Falls `clinfo` 0 Plattformen zeigt oder `dmesg | grep xe`
> diesen Fehler bringt:
> - neueren Kernel aus `trixie-backports` installieren, **oder**
> - die aktuelle Compute-Runtime aus Intels Graphics-APT-Repo bzw. von
>   <https://github.com/intel/compute-runtime/releases> ziehen
>   (Anleitung: <https://dgpu-docs.intel.com/driver/client/overview.html>).

### 3. Desktop + xrdp (für Picker- und Preview-Fenster)

Der Timeline-Picker (`--pick-marks`) und die Preview öffnen echte OpenCV-Fenster.
Auf einem CLI-only-Server brauchst du dafür einen schlanken Desktop und xrdp,
um dich per Remote-Desktop draufzuschalten.

```bash
apt install -y xfce4 xfce4-goodies xrdp dbus-x11
# xrdp soll eine XFCE-Sitzung starten (im Home des Login-Users ausführen)
echo "xfce4-session" > ~/.xsession
systemctl enable --now xrdp

# Falls ufw aktiv ist, RDP-Port öffnen:
command -v ufw >/dev/null && ufw allow 3389/tcp
```

Danach mit einem RDP-Client (Windows: „Remotedesktopverbindung", sonst Remmina)
auf `IP-DES-SERVERS:3389` verbinden, einloggen, im XFCE-Terminal das venv
aktivieren und die Tools mit Fenster starten.

> Für reine Benchmark-/Analyse-Läufe **ohne** Fenster (`--no-preview --benchmark`
> oder `--progress`) brauchst du weder Desktop noch xrdp — das geht direkt über SSH.
> Wer lieber ohne xrdp arbeitet: `ssh -X` tut es für die Fenster auch.
>
> Meckert OpenCV beim Fenster über das Qt-`xcb`-Plugin, fehlen X-Libs nach:
> `apt install -y libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0`

### 4. Projekt + venv + Python-Pakete

```bash
git clone https://github.com/MasterTH-PyPy/fu-ballanalyse.git
cd fu-ballanalyse

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` zieht `ultralytics[export-openvino]` (inkl. OpenVINO),
`opencv-python==4.11.0.86` (bewusst gepinnt — 5.x ist mit ultralytics kaum
getestet) und `numpy`.

### 5. Verifizieren

```bash
python -c "import cv2, ultralytics, numpy; print('cv2', cv2.__version__)"
python tracker_core.py --help
```

---

## Nutzung

Alle Befehle mit aktiviertem venv (`source venv/bin/activate`).

**1. Modell einmalig nach OpenVINO exportieren** (lädt die Gewichte automatisch):

```bash
python tracker_core.py --model yolo26s.pt --export-only --imgsz 1280 --precision fp16
```

**2. Marken setzen (Spielstart/Pause/Ende) und direkt analysieren** — braucht Fenster (xrdp):

```bash
python tracker_core.py --video spiel.mp4 --pick-marks --players-per-team 9
```

Picker-Tasten: `[1]` Start · `[2]` Pausenstart · `[3]` Pauseende · `[4]` Ende ·
`[T]` Tagging-Frame · `A/D` ±1 s · `Y/X` ±10 s · `C/V` ±1 min · `ENTER` speichern & weiter.
Die Marken landen als `spiel_marks.json` neben dem Video und werden beim nächsten
Lauf automatisch geladen.

**3. Benchmark (nur FPS messen, ohne Fenster):**

```bash
python tracker_core.py --video spiel.mp4 --model yolo26s.pt --benchmark --no-preview --max-frames 500
```

**4. Kompletter Durchlauf mit Fortschrittsbalken (headless, z. B. über SSH):**

Schreibt die Analyse nach `spiel_analysis.jsonl` (Spieler + Ball pro Frame):

```bash
python tracker_core.py --video spiel.mp4 --progress --no-preview
```

**5. Nachlauf: Tracks zusammenführen + Ballspur bereinigen** (CPU, Sekunden):

```bash
python postprocess.py spiel_analysis.jsonl
```

ByteTrack/BoT-SORT vergeben bei jeder Verdeckung eine neue ID — ein Spieler
zerfällt pro Spiel in dutzende Fragmente (7.000+ IDs sind normal). `stitch.py`
klebt Fragmente zusammen, wenn das zweite dort beginnt, wo das erste (mit seiner
Bewegung fortgeschrieben) aufgehört hat, die Zeitlücke klein ist und die
Trikotfarben passen; mehrdeutige Fälle (Zweikampf, Überkreuzen) bleiben bewusst
getrennt. Zwei Durchgänge: erst kurze Lücken eng, dann auf den entstandenen
Ketten Lücken bis 8 s (der Tracker-Puffer sorgt dafür, dass echte Fortsetzungen
meist erst nach 3–7 s als neue ID auftauchen). Messgröße ist der Anteil der
Spielzeit in Tracks ≥ 30 s / ≥ 2 min — an echten Jugendspielen von 45 % auf
~77 % bzw. 3 % auf ~22 %, ohne verdächtige Verbindungen. `ball.py` entfernt Ball-Ausreißer (Stutzen, Schilder) und interpoliert
kurze Lücken (Flag `bi`, zählt nicht in die Erkennungsrate). Der Tracker-Rohstand
bleibt als `*_analysis_raw.jsonl` erhalten; jeder weitere Lauf setzt darauf auf.
Die Web-App macht das automatisch nach jedem Tracking und bei „Neu auswerten".

**5b. Highlights herausfiltern** (CPU, Sekunden, ohne GPU — beliebig wiederholbar):

```bash
python events.py spiel_analysis.jsonl --top 12 --clip-pad 4
```

Ergebnis: Rangliste der Highlight-Kandidaten (Start/Peak/Ende + Typ),
`spiel_analysis_events.txt` und `spiel_analysis_highlights.json`. Die
Bewertung kombiniert Ballposition/-tempo mit der Spielerverteilung und bleibt
dadurch robust, wenn der Ball nicht jeden Frame erkannt wird.

**6. Pässe/Schüsse ableiten** (CPU, ebenfalls ohne GPU, nachjustierbar):

```bash
python actions.py spiel_analysis.jsonl
```

Ergebnis: `spiel_analysis_actions.txt`/`.json` mit erkannten Pässen
(Ballbesitzwechsel zwischen Spielern, kurz/mittel/lang) und Schüssen
(Ball schnell Richtung Tor, erreicht die Tor-Zone). Grenzen: hängt an der
Ballerkennung, kennt (noch) keine Teamzuordnung — Gegner-Ballgewinne zählen
wie Pässe, Schüsse sind eine Heuristik. Als grobe Orientierung gedacht, nicht
als exakte Statistik. Schwellen per `--poss-radius` / `--shot-speed` anpassbar.

### Ball besser finden

Drei Stufen, von billig nach aufwendig:

1. **Zoom-Pass** (`--ball-crop`, in den Qualitätsstufen „normal/gründlich" an):
   Findet das Hauptmodell keinen Ball, wird der Ausschnitt um die letzte bekannte
   Ballposition hochskaliert noch einmal durch das Modell geschickt — ein
   20-Pixel-Ball wird zu 40–60 Pixeln. Kostet eine zweite Inferenz nur in Frames
   ohne Ball, gibt nach `--ball-lost-max-sec` (4 s) auf.
2. **Nachlauf** (`ball.py`, automatisch): Ausreißer raus, Lücken bis 1,2 s interpoliert.
3. **Eigenes Ball-Modell**: Im Web unter „Ball-Labeling" Frames bewerten (Ball
   anklicken / „nicht im Bild"), dann

   ```bash
   python train_ball.py data --model yolo26s.pt --epochs 60 --device xpu
   ```

   baut aus allen gelabelten Spielen ein Datenset (`export_balldata.py`) und
   trainiert. Das Ergebnis (`…/runs/ball/weights/best.pt`) im Admin unter
   „Qualitätsstufen → Ball-Modell" eintragen; `tracker_core` nutzt es als zweiten
   Pass nur für den Ball (`--ball-model`).

### Tracking stabiler machen

* `--track-buffer-sec` (Standard 2,0; je Qualitätsstufe im Admin einstellbar):
  wie lange ein verlorener Track seine ID behält — in Sekunden, unabhängig von
  fps und `--fps-step`. Länger = weniger ID-Wechsel bei Verdeckung.
* `--tracker botsort`: bei Verdeckungen stabiler als ByteTrack, etwas langsamer.
* Den Rest erledigt `stitch.py` nachträglich (siehe oben). Auf der Analyseseite
  steht, wie viele Fragmente zu wie vielen Tracks wurden.

### Laufleistung in Metern

Mit Feldkalibrierung (Spielseite → „Feld kalibrieren", jetzt auch mit
Strafraum-Ecken und Elfmeterpunkt als Referenzpunkte) und Kamera-Ausgleich
rechnet `metrics.py` Pixel in Meter um: Distanz, Durchschnitts-/Spitzentempo,
Sprints (≥ 1 s über 20 km/h) je Track und Team — im Technischen Bericht und bei
„Meine Szenen". Positionen werden vorher geglättet, Punkte außerhalb des Feldes
ignoriert. Grobe Orientierung, keine GPS-Genauigkeit.

```bash
python metrics.py spiel_analysis.jsonl spiel_motion.json spiel_match.json
```

### Trefferquote messen (statt nach Gefühl zu tunen)

Die von Trainern gesetzten Marker sind die Ground Truth. `quality.py` misst je
Analyse, wie viele markierte Szenen ein automatischer Highlight-Kandidat trifft
(Recall) und wie viele Kandidaten eine Szene treffen (Precision), dazu Schüsse
und Tore. Sichtbar auf der Analyseseite (Reiter Highlights), im Bericht und als
Übersicht je Qualitätsstufe im Admin (Einstellungen → Trefferquote). Erst damit
sieht man, ob eine Schwellen- oder Modelländerung etwas bringt.

### Kamerabewegung ausgleichen — schwenkende Kamera

```bash
python motion.py spiel.mp4 spiel_analysis.jsonl spiel_motion.json
```

Eine Feldkalibrierung (`calib.py`) gilt immer nur für genau das Standbild, in
dem die Punkte gesetzt wurden — eine Veo-Kamera schwenkt aber dem Ball hinterher.
`motion.py` schätzt pro Frame per ORB-Merkmalen (RANSAC-Homographie) die
Bildverschiebung gegenüber dem Referenzframe (`M_t`) und maskiert dabei die
Spieler (aus den Fußpunkten der JSONL) sowie das Veo-Logo, damit nur der
statische Hintergrund (Linien, Tribüne, fernes Feld) zählt. Zusammen mit der
einmaligen Kalibrierung ergibt das für **jeden** Frame die richtige
Bild→Feld-Abbildung (`H_t = H0 · M_t`, Komposition in `calib.py`). Im Web läuft
der Ausgleich nachgelagert per Knopf auf der Kalibrierungsseite; „Kamera folgen"
zeigt zur Kontrolle, dass das gelbe Feldmodell beim Schwenk auf den Linien
haften bleibt.

### Pro Halbzeit aufteilen — zwei GPUs parallel

Mit gesetzten Marken (`ht_start`/`ht_end`) lässt sich das Spiel an der Pause in
zwei unabhängige Läufe teilen. Jede Halbzeit auf einer eigenen B60 → grob halbe
Wall-Time.

In **einem Befehl** (Wrapper-Skript, beide Halbzeiten parallel + Highlights):

```bash
./run_match.sh spiel.mp4 9      # Video, Spieler/Team; nutzt GPU 0 + GPU 1
```

Oder manuell:

```bash
# beide Halbzeiten gleichzeitig, je eine GPU
python tracker_core.py --video spiel.mp4 --half 1 --gpu-id 0 --progress --no-preview &
python tracker_core.py --video spiel.mp4 --half 2 --gpu-id 1 --progress --no-preview &
wait

# Highlights je Halbzeit
python events.py spiel_h1_analysis.jsonl
python events.py spiel_h2_analysis.jsonl
```

(Ein *einzelner* Lauf nutzt immer nur eine GPU — Tracking ist sequenziell.
Multi-GPU bringt Tempo über parallele Läufe: zwei Halbzeiten oder zwei Spiele.)

### Wichtige Optionen

| Flag | Bedeutung |
|------|-----------|
| `--model` | `yolo26n/s/m/l.pt` (oder `yolo11*.pt`) — n = schnellste, l = genaueste |
| `--backend` | `openvino` (Intel Arc/XPU, Standard) · `cuda` (NVIDIA) · `cpu` |
| `--gpu-id` | Welche GPU bei Multi-GPU (0, 1, ...) — eine GPU pro Analyse |
| `--device` | Optionaler expliziter Device-Override (sonst aus `--backend`/`--gpu-id`) |
| `--precision` | `fp16` (Standard) · `int8` (schneller, kleiner Genauigkeitsverlust) · `fp32` |
| `--imgsz` | Inferenz-Auflösung (Standard 1280; 1920 = natives 1080p ohne Verkleinerung, ferne Spieler/Ball deutlich besser, ~2× langsamer). Je Auflösung entsteht ein eigener OpenVINO-Export (`yolo26l_1920_openvino_model`) |
| `--players-per-team` | 7 / 9 / 11 — Spielformat (Jugend) |
| `--half` | `1` / `2` — nur 1. oder 2. Halbzeit (teilt an `ht_start`/`ht_end`) |
| `--fps-step` | jeden N-ten Frame verarbeiten (feste Kamera: 2 ≈ doppelte FPS) |
| `--tracker` | `bytetrack.yaml` (Standard) · `botsort.yaml` (stabiler bei Verdeckung) |
| `--pick-marks` | Timeline-Picker öffnen, Marken setzen/speichern, dann analysieren |
| `--marks PFAD` | vorhandene `*_marks.json` laden |
| `--progress` | Fortschrittsbalken mit %, FPS und ETA |
| `--decode` | `opencv` (Standard) · `vaapi` (Intel-HW-Decode, nur falls Decode limitiert) |
| `--out` / `--no-out` | Analyse-JSONL-Pfad (Standard `<video>_analysis.jsonl`) bzw. keine Ausgabe |

---

## Webinterface (Docker)

Der ganze Fluss in einem Rutsch über den Browser — **kein xrdp/GUI nötig**:
Video hochladen → Format wählen → Analyse + Highlight-Filter laufen automatisch
hintereinander → Ergebnis mit Videoplayer, in dem die Highlight-Kandidaten per
Klick angesprungen werden. Mehrere Spiele landen in einer Queue und werden der
Reihe nach abgearbeitet.

```bash
docker compose up --build
# dann im Browser:  http://SERVER-IP:8000
```

- Die Intel-Arc-GPU wird über `/dev/dri` in den Container durchgereicht (siehe
  `docker-compose.yml`); OpenVINO läuft darin auf der B60. Klappt der GPU-Zugriff
  nicht, ggf. die `render`-Gruppe durch ihre numerische GID ersetzen
  (`getent group render`).
- Uploads, Modelle/Exporte und Ergebnisse liegen persistent in `./data`.
- Der erste Lauf lädt das Modell und erzeugt den OpenVINO-Export (dauert einmalig).

**Spiel-Modell:** Ein **Spiel** (Heim vs Gast, Ergebnis, Datum, Spielform 7/9/11)
wird angelegt, einmal das Video hochgeladen und die Marker gesetzt; darunter
beliebig viele **Analysen** (verschiedene Modelle) — alte Ergebnisse bleiben
erhalten. Enthalten: Marker im Browser (HTML5-Player, kein OpenCV-Picker),
Halbzeit-Split über alle GPUs (default an; gleiche GPU-Nr = beide Halbzeiten auf
einer GPU), Live-Vorschau der erkannten Highlights während der Analyse,
Fortschritt mit FPS+ETA je Thread, Pause/Fortsetzen, Tracking-Overlay (default
aus) und anklickbare Highlight-/Marker-Zeitpunkte im Ergebnisvideo.

**Login & Rollen:** Beim ersten Start wird das Admin-Konto angelegt. Rollen (mehrere je Konto
möglich):
- `admin` — alles, alle Vereine.
- `manager` — verwaltet die Nutzer des eigenen Vereins über die Admin-Seite (Trainer, Analysten
  und Spieler anlegen, Rollen, Passwörter, Einwilligung, löschen — keine Admins) und darf im
  Verein alles, was Analysten dürfen.
- `analyst` — **Analysen starten / neu starten, Feld kalibrieren, Teamfarben, Neuberechnung**
  für Spiele, auf die er Zugriff hat. Das ist die GPU-Zeit; sie vergibt nicht jeder Trainer.
- `trainer` — Spiele anlegen, Video hochladen, Szenen markieren, Freigaben, Download-Links,
  Mannschaft verwalten: Spieler-Konten anlegen (einzeln oder als Liste, ein Vorname je Zeile;
  Benutzername wird `vorname-mannschaft`, Passwörter werden erzeugt und einmalig als Liste
  angezeigt), Passwort neu setzen, aus der Mannschaft nehmen — nur Spieler-Konten. Ohne
  `analyst` dazu kann ein Trainer keine Analyse starten.
- `spieler`/`viewer` — nur freigegebene Spiele ansehen.

Beim Update auf diese Version bekommen bestehende Trainer die Rolle `analyst` automatisch dazu
(damit sich nichts ändert); der Admin nimmt sie denen weg, die nur Trainer sein sollen.

**Mannschaften:** Namen sind je Verein eindeutig, weil sie in den Benutzernamen der Spieler
stecken. Beim Umbenennen (Jugendwechsel D-Jugend → C-Jugend) fragt die Team-Seite, was mit den
Spieler-Konten `vorname-d-jugend` passieren soll: Benutzernamen mitziehen (→ `vorname-c-jugend`,
Passwörter bleiben, Freigaben/Szenen/Zuordnungen/Protokoll ziehen mit), Spieler löschen
(Löschkonzept) oder Namen lassen. Die Admin-Nutzerliste filtert nach Name, Rolle, Mannschaft,
Einwilligung und Verein; auf der Team-Seite gibt es Suchfelder in großen Mannschaften.
Spiele haben einen Besitzer und lassen sich für Trainer, Spieler und Mannschaften freigeben.

**Parallelität / Spieltag:** Analysen laufen serverseitig (Browser kann zu) über
einen GPU-Slot-Scheduler: jede GPU trägt `SLOTS_PER_GPU` gleichzeitige Streams
(Standard 2), insgesamt also `NUM_GPUS * SLOTS_PER_GPU` parallele Tracker-Läufe
(2 GPUs × 2 = 4). Ein Spiel ohne Halbzeit-Split belegt 1 Slot, mit Split 2 Slots.
Kommen am Spieltag mehr Spiele rein als Slots, werden sie in Eingangsreihenfolge
abgearbeitet; die Analyse-/Spielseite zeigt die Warteschlangen-Position. Werte in
`.env` setzen (`NUM_GPUS`, `SLOTS_PER_GPU`).

**Server:** Im Container läuft **gunicorn** (1 Worker + Threads — der Job-/Queue-/
GPU-Scheduler-State ist prozessweit, mehrere Worker würden ihn zerreißen). Für
Zugriff von außen gehört **HTTPS davor** (z. B. Nginx Proxy Manager / Reverse-Proxy
auf `:8000`); den Container nicht ungeschützt ins Internet stellen.

### Spieler ↔ Track („Meine Szenen")

Auf der Analyseseite: Tracking-Overlay einschalten, „Spieler zuordnen"
anhaken, auf einen Spieler klicken und den Namen wählen (nur Spieler des
eigenen Vereins mit erteilter Einwilligung — Gastspieler bleiben anonym). Der
Name erscheint im Overlay, bei Pässen und in der Laufleistung; der Spieler sieht
im Reiter „Meine Szenen" seine Ballkontakte, Pässe und Schüsse mit Clip-Download.
Durch das Stitching sind Tracks lang genug, dass eine Zuordnung über weite
Teile des Spiels hält; ein Spieler kann trotzdem mehrere Tracks haben.

### Parallele Streams (alle GPUs auslasten)

Beim Start einer Analyse: **Parallele Streams** = auto (alle gerade freien
GPU-Streams, mindestens einer) oder fest 1/2/4/8/16. Das Spiel wird nach reiner
Spielzeit (Pause ausgenommen) in gleich lange Abschnitte geteilt
(`tracker_core.py --segment I --segments N`), die gleichzeitig auf allen GPUs
laufen; jede Abschnittsdatei bekommt eigene Track-ID-Bereiche, der Nachlauf
(stitch.py) kittet die Grenzen. GPUs werden erkannt (`NUM_GPUS` in .env, sonst
Zahl der `/dev/dri/renderD*`), Streams je GPU über `SLOTS_PER_GPU` (Standard 2).
Faustregel B60: 2 Streams je Karte sind der Sweet Spot; mehr teilt sich nur die
Rechenzeit und bringt zusätzliche Fragmentgrenzen. Abschnitte unter einer
Minute Video werden nicht gebildet.

### Watchdog (hängende Tracker)

Gibt ein Tracker-Prozess länger als `watchdog_min` (Admin → Parallele GPU-Streams, Standard 20 min)
keine Ausgabe mehr — typisch bei einem hängenden GPU-Treiber — wird er hart beendet und nur
dieser Stream einmal neu gestartet. Hängt er erneut, endet die Analyse mit Fehler (Job-Log:
`WATCHDOG`). Pausierte Analysen zählen nicht. Beim ersten Lauf mit neuer Auflösung dauert der
OpenVINO-Export einige Minuten ohne Fortschrittsausgabe — den Wert nicht zu knapp setzen.

### Vereine, Domains, Branding

Jeder Verein hat eigenes Branding (Logo, Farben, Sportart) und wird am aufgerufenen Host erkannt:

- **Basis-Domains** (Admin → Einstellungen → Domains, mehrere durch Komma): unter jeder davon
  bekommt jeder Verein eine Subdomain, `skv-buettelborn.fussballanalyse.de` wie
  `skv-buettelborn.spielanalyse.app`. Wildcard-DNS `*.<domain>` und ein Proxy-Host je Domain
  müssen auf den Server zeigen. Die erste Basis-Domain ist die Hauptdomain (Links in Mails).
- **Eigene Domain(s) je Verein** (im Verein unter Branding): vollständige Hostnamen wie
  `analyse.skv-buettelborn.de` — der Verein wird daran direkt erkannt, DNS und Proxy-Host wie
  oben. Mails an diesen Verein verlinken dann auf diese Domain.
- Download-Links werden immer unter dem Host erzeugt, über den man gerade angemeldet ist.

### Markierungen und Themen (Analyseabend)

Jeder Nutzer setzt seine Marker auf der Spielseite; sie bleiben je Person erhalten. Trainer,
Analysten, Manager und der Besitzer sehen unter **„📌 Markierungen"** auf der Spielseite alle
Marker eines Spiels in einer Liste (unabhängig von einer Analyse): Zeit, Art, wer, Notiz, mit
Filtern und Sprung ins Video.

Für den Analyseabend lassen sich dort viele Marker zu wenigen **Themen** bündeln: Marker
anhaken → „Zusammenfassen" mit Titel und Notiz; „freie Marker nach Art bündeln" legt je Art ein
Thema an. Themen sind sortierbar, umbenennbar und auflösbar — die Marker selbst werden dabei nie
gelöscht oder verändert. Im Analyseabend steht „Nur Themen" zur Auswahl (Voreinstellung, sobald es
Themen gibt): die Präsentation läuft dann Thema für Thema durch dessen Szenen.

### Feldkalibrierung: mehrere Standbilder, Pylonen, eigene Punkte

Die Kalibrierung braucht mindestens 4, besser 8–10 Punkte mit bekannter Lage — auch nahe an der
Kamera, sonst ist die Feldtiefe geraten. Hilfen dafür:

- **Mehrere Standbilder:** Zeigt die Kamera nie das ganze Feld, Punkte in mehreren Bildern setzen
  (Schwenk links / Mitte / rechts). Das erste Bild ist die Referenz, weitere werden per
  Direktvergleich dorthin umgerechnet (brauchen gemeinsamen Hintergrund mit der Referenz).
- **Pylonen/Bodenmarker:** werden im Standbild erkannt (gestrichelte Ringe); Klicks rasten am
  Fußpunkt ein. Ab 4 gesetzten Punkten legt „Rest vorschlagen" die offenen Punkte auf passende
  Marker (gelb umrandet, bitte prüfen). Empfehlung am Spieltag: Pylonen an Ecken, Mittellinie
  oben/unten und den vorderen Strafraumecken, in anderer Farbe als die Seitenlinien-Hütchen.
- **Eigene Punkte:** beliebiger Punkt mit gemessener Lage (m ab linker Torlinie / oberer
  Seitenlinie), z. B. für Marker eines Kleinfelds ohne Linien. Strafraummaße und
  Mittelkreis-Radius sind einstellbar.
- Der Kamera-Ausgleich lässt sich abbrechen; der bisherige bleibt dann gültig.

### Download-Link mit Passwort (Weitergabe an andere Vereine)

Auf der Spielseite (Abschnitt „Download-Link") erzeugt jeder, der das Spiel verwalten darf, einen
Link `/dl/<token>` mit Passwort (mind. 6 Zeichen), Gültigkeit 1/7/30/90 Tage und Vermerk, wer ihn
bekommt. Der Empfänger braucht kein Konto: Passwort eingeben, Datei laden (Wiedergabe-Fassung;
Admins können auch das Original freigeben). Fehlversuche werden gebremst wie beim Login, jeder
Abruf zählt und steht im Protokoll (`dl_download`), Links lassen sich jederzeit zurückziehen und
werden nach Ablauf automatisch entfernt. Link und Passwort getrennt weitergeben.

### Wiedergabe-Fassung (flüssiges Abspielen)

Der Player spielt nicht das 4K-Original (50–100 Mbit/s, oft HEVC — im Browser je nach Rechner
ruckelig oder gar nicht dekodierbar), sondern eine automatisch erzeugte **1080p-H.264-Fassung**
mit ~6 Mbit/s (`<mid>_<name>_preview.mp4`, 90 min ≈ 4 GB, also ~10 % des Originals). Sie entsteht
nach Upload/Import im Hintergrund — per VAAPI auf der Intel-GPU in wenigen Minuten, sonst auf der
CPU (x264 veryfast, ~30 min je Spiel); bis dahin läuft das Original. Analyse, Clips und
Standbilder nutzen weiterhin das Original; **Admins** können im Player auf das Original
umschalten, alle anderen sehen immer die Fassung. Einstellungen (Höhe 720/1080/1440p, Bitrate,
Encoder, „fehlende erzeugen" / „alle neu") unter Admin → Wiedergabe-Fassung; beim Start werden
fehlende Fassungen nachgeholt. Mit mehreren GPUs laufen so viele Umwandlungen parallel, wie
Render-Nodes da sind (je eine pro GPU; `VAAPI_DEVICE=/dev/dri/renderD128,/dev/dri/renderD129`
schränkt das ein, „Parallel" im Admin überschreibt es).

Die Aufbewahrungsfrist löscht standardmäßig **nur das Original** und behält die Fassung: das
Spiel bleibt anschaubar, Marker/Szenen/Clips funktionieren weiter, nur eine neue Analyse liefe in
Wiedergabe-Auflösung (abschaltbar unter Aufbewahrung).

VAAPI braucht im Container den Intel-Media-Treiber (`intel-media-va-driver-non-free`, im
Dockerfile) und `/dev/dri` (docker-compose). Prüfen: `docker compose exec web vainfo`. Schlägt
VAAPI fehl, fällt „auto" von selbst auf die CPU zurück.

### GPU-Selbsttest nach Rebuild

Admin → „GPU-Selbsttest": aus einer fertigen Analyse einen ~20-s-Referenzclip schneiden
(Szene mit Ball und beiden Teams, z. B. ab Sekunde 600). Der Clip wird einmal auf GPU 0 getrackt
und das Ergebnis als Baseline gespeichert (`data/reference/`). „Selbsttest jetzt" — und, wenn
eingestellt, automatisch nach jedem Container-Start — rechnet den Clip auf **jeder** GPU nach
und vergleicht: Frames gleich, Spieler je Frame ±10 %, Ballquote ±15 Punkte. Abweichungen oder
Abbrüche stehen pro GPU mit Log in der Admin-Seite; so fällt ein Treiber-/Versionsproblem nach
`docker compose build` auf, bevor die erste echte Analyse scheitert. Nach einem Modellwechsel die
Referenz neu setzen.

### Betrieb

* **Admin → Analysen:** alle Jobs quer über alle Spiele — abbrechen, vorziehen,
  nach Server-Neustart unterbrochene oder fehlgeschlagene neu starten.
* **Job-Log** je Analyse (`<jid>_…_job.log`, Link auf der Analyseseite) mit der
  kompletten Tracker-Ausgabe — für fehlgeschlagene Läufe.
* **Benachrichtigung:** SMTP im Admin eintragen, E-Mail am Nutzerkonto hinterlegen
  → Mail bei „fertig" / „fehlgeschlagen".
* **Speicher:** Admin → Speicher zeigt Platte und Belegung je Spiel; Aufbewahrungs-
  frist für Videos (Einstellungen) löscht täglich automatisch — Marker, Skizzen,
  Berichte und Heatmap-Daten bleiben, das Spiel bleibt sichtbar.

### Datenschutz

Technisch umgesetzt (das Organisatorische — Einwilligungen einholen, Verantwortlicher
Verein, ggf. Auftragsverarbeitungsvertrag mit dem Betreiber — bleibt beim Verein):

* **Einwilligung je Spieler** (Admin → Benutzer): ohne „erteilt" bekommt ein
  Spielerkonto keine Spiele zu sehen (auch nicht über Gruppen) und kann keinem
  Track zugeordnet werden. Widerruf entfernt Freigaben und Zuordnungen sofort.
* **Löschkonzept:** Aufbewahrungsfrist für Videos; Clips werden nach kurzer Zeit
  gelöscht; Konto löschen entfernt Marker, Skizzen, Freigaben, Zuordnungen und
  anonymisiert Protokoll und Ball-Labels.
* **Auskunft:** jeder Nutzer kann unter „Datenschutz" alle zu ihm gespeicherten
  Daten als JSON laden; Admin/Manager je Nutzer in der Benutzerliste.
* **Zugriffsprotokoll** (Admin → Protokoll): Anmeldungen, Video-/Berichtsaufrufe,
  Clip-Exporte, Freigaben, Nutzerverwaltung — mit eigener Aufbewahrungsfrist.
* **Härtung:** Session-Ablauf nach Inaktivität, Cookie-Flags (`COOKIE_SECURE=1`
  hinter HTTPS), Login-Bremse nach Fehlversuchen, Mindestpasswortlänge 8.
* **Datenschutzhinweise** unter `/datenschutz` (vom Login aus erreichbar), Text im
  Admin anpassbar — Verein, Ansprechpartner und Fristen eintragen.

### Upload großer Videos

Der Upload läuft in 32-MB-Stücken: unabhängig von Größenlimits und Timeouts
des Reverse-Proxys, jedes Stück wird bei Fehlern wiederholt, und ein
abgebrochener Upload derselben Datei wird beim nächsten Versuch fortgesetzt
(Browser merkt sich die Upload-Kennung). Liegengebliebene Teil-Uploads werden
nach einem Tag gelöscht. Hinter Nginx Proxy Manager trotzdem sinnvoll
(Proxy Host → Advanced): `client_max_body_size 0; proxy_read_timeout 600;`

### Videos über nginx ausliefern (X-Accel-Redirect) — empfohlen

Ohne diese Einstellung laufen Videos durch gunicorn-Threads. Pausiert ein Browser die
Wiedergabe, bleibt der Thread in `sendall()` hängen, bis der TCP-Timeout greift (im Log:
`Socket error processing request … Connection timed out`); ein paar pausierte Streams
blockieren dann den ganzen Server. Mit `MEDIA_ACCEL` prüft die App nur die Berechtigung und
nginx liefert die Datei selbst (sendfile, Range-Requests, Pausen):

1. In `.env`: `MEDIA_ACCEL=/_media/`
2. Das Datenverzeichnis **nur lesend** in den Proxy-Container mounten, z. B. in der
   docker-compose des Nginx Proxy Managers: `- /pfad/zu/fussballanalyse/data:/fa-data:ro`
3. Proxy Host → Advanced:
   ```
   location /_media/ { internal; alias /fa-data/; }
   client_max_body_size 0; proxy_read_timeout 600;
   ```
   `internal` sorgt dafür, dass `/_media/…` von außen nicht direkt aufrufbar ist — nur
   nach einer Berechtigungsprüfung der App.

Ohne Reverse-Proxy (direkt auf Port 8000) `MEDIA_ACCEL` leer lassen.

### Datenhaltung (SQLite)

Nutzer, Gruppen, Vereine, Spiele, Analysen-Metadaten, Einstellungen und das
Zugriffsprotokoll liegen in `data/app.db` (SQLite, WAL-Modus). Jede Änderung ist
eine Transaktion; ändernde Anfragen werden serialisiert — kein „der Letzte
gewinnt" mehr zwischen gleichzeitigen Trainern. Beim ersten Start mit dieser
Version werden die bisherigen JSON-Dateien automatisch übernommen und als
`*.json.imported` liegen gelassen (Sicherung; können später gelöscht werden) — auch
`meta.json` (Schema-Version, jetzt in der DB) und `group_shares.json` (Altformat der Gruppen).
Große Ergebnisdateien (Tracking-JSONL, Highlights, Heatmaps, Videos) bleiben
Dateien in `data/`.

**Backup:** `data/` komplett sichern (Videos + `app.db`). Die Datenbank allein
konsistent kopieren: `sqlite3 data/app.db ".backup data/app-backup.db"`.

### Code-Aufbau (web/)

| Modul | Inhalt |
|---|---|
| `app.py` | Einstieg (`gunicorn app:app`): lädt die Module, startet Migration, Rebuild und Housekeeping |
| `core.py` | Flask-App, Konfiguration, Qualitätsstufen, Einstellungen, GPU-Slots, Job-Queue, `jobs`/`matches` |
| `auth.py` | Nutzer, Vereine, Gruppen, Rollen/Rechte, Zugriffsprotokoll, Einwilligung, Login-Bremse, Request-Gate |
| `engine.py` | Tracker-/Nachbearbeitungs-Subprozesse, Worker-Threads, Job-Lebenszyklus, Mail |
| `persist.py` | Spiel-/Analyse-Metadaten, Rebuild beim Start, Schema-Migrationen, Kamerabewegungs-Worker |
| `store.py` | SQLite-Zugriff |
| `selftest.py` | GPU-Selbsttest mit Referenzclip |
| `preview.py` | Wiedergabe-Fassung (ffmpeg VAAPI/CPU), Warteschlange, Status |
| `views_*.py` | Routen nach Bereich: auth, admin (Übersicht/Einstellungen), users (Nutzer, Löschkonzept), verein (Branding), label (Ball-Labeling), team, match, marks (Markierungen/Themen), report, motion, sketch, upload, job, storage, download |
| `markers.py` | Pylonen-/Marker-Erkennung für die Kalibrierung |

Die Module bauen in dieser Reihenfolge aufeinander auf (core → auth → engine → persist → views);
Rückwärts-Abhängigkeiten gibt es nicht.

### Upgrade / Migration

Datenschema wird versioniert (`data/meta.json`). Beim Start laufen nötige
Migrationen **automatisch und idempotent**, vorher wird ein Backup aller
JSON-Zustände unter `data/backups/pre-migrate-<zeitstempel>/` angelegt. Upgrade:

```bash
cp -r data data.bak            # optional, zusätzliche Sicherung
git pull
docker compose up --build -d   # Migrationen laufen beim Start
```

Bestehende Daten bleiben erhalten; alte Analysen werden aus `./data`
rekonstruiert. Für alte Analysen ohne Pässe/Schüsse auf der Analyseseite einmal
**„↻ CPU-Teil neu"** drücken (rechnet Highlights + Aktionen ohne GPU neu).

## Roadmap

- **Phase 1 — GPU-Kern (erledigt):** Detection + Tracking auf der B60 via OpenVINO, Benchmark, Timeline-Picker, einstellbares Spielformat.
- **Phase 2 — Team-Klassifikation:** Heim/Gast/Torwart/Schiri per Embedding-Clustering statt HSV.
- **Phase 3 — Event-Erkennung (erweitert):** `events.py` filtert Highlight-Kandidaten aus Ball + Spielerverteilung; `actions.py` leitet Pässe (Ballbesitzwechsel) und Schüsse (Balltrajektorie Richtung Tor) ab. Offen: Teamzuordnung (Trikot/Seite), echtes Aktionsmodell, Feldkalibrierung.
- **Phase 4 — Web-Oberfläche (erweitert):** Flask + Docker, Upload → Analyse → Highlights/Aktionen im Browser, Rollen/Freigaben, Marker + Vollbild, technischer Bericht, GPU-Slot-Scheduler (mehrere Spiele parallel, Warteschlange am Spieltag).
- **Phase 5 — Stabilität & Messbarkeit (erledigt):** Track-Stitching, Ball-Zoom-Pass + Spurbereinigung, Laufleistung in Metern, Spieler↔Track, Trefferquote gegen Trainer-Marker, Job-Verwaltung/Log/Neustart, Aufbewahrung, Einwilligung/Protokoll/Auskunft.
- Offen: gelernter Event-Klassifikator aus den Trainer-Markern, Pitch-Keypoint-Modell für Veo-Schwenks ohne Handkalibrierung, Trikotnummern-OCR (nur eigenes Team).
