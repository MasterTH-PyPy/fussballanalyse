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

**5. Highlights herausfiltern** (CPU, Sekunden, ohne GPU — beliebig wiederholbar):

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
| `--imgsz` | Inferenz-Auflösung (Standard 1280; höher = kleine Spieler besser, langsamer) |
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

**Login & Rollen:** Beim ersten Start wird das Admin-Konto angelegt. Rollen:
`admin` (Nutzer/Rollen verwalten + alles sehen), `analyst` (analysieren, eigene +
freigegebene Spiele), `viewer` (nur freigegebene ansehen). Spiele haben einen
Besitzer und lassen sich für andere freigeben.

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
- **Phase 4 — Web-Oberfläche (erweitert):** Flask + Docker, Upload → Analyse → Highlights/Aktionen im Browser, Rollen/Freigaben, Marker + Vollbild, technischer Bericht, GPU-Slot-Scheduler (mehrere Spiele parallel, Warteschlange am Spieltag). Offen: Team-Ansicht/Live-Streaming, Phase-2-Teamklassifikation.
