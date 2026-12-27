# INSPECTRA

PCB inspection for small manufacturers. Show it one good card, or load the design files, and it inspects that design.
It runs on a Raspberry Pi or a Jetson, without internet. The simulator runs on any PC.

![A faulty card: missing resistor, solder bridge and cut track are marked](docs/images/inspect-fail.jpg)
*All pictures on this page come from the simulator, not from a real card.*

| Bare board, before assembly | Power-up heat test |
|---|---|
| ![Cut track and copper short on a bare board](docs/images/bare-board.jpg) | ![Transistor Q1 is too hot](docs/images/heat-test.jpg) |

## Start
| Command | What it does |
|---|---|
| `./start-simulator.sh` | demonstration, no hardware needed |
| `./start.sh` | **the real machine**; first follow `docs/hardware.md` |
| `./test.sh` | all tests |

Then open http://127.0.0.1:8000. The first installation is described under *Installing on another computer*.

The simulator is only in `simulator/`, with its own cards, settings and results (`data/simulator`).
The real program in `inspectra/` works without that folder, and simulated results never mix with real ones.

## Five-minute demonstration (simulator)
1. **Inspect** page, card "Demo card": press *Teach good card*, then *Inspect card*. Result: PASS.
2. Tick "R3 not fitted" and "Solder bridge", enter a serial number, inspect again. Result: FAIL, with both faults marked.
3. Card "Demo bare board": press *Load design file*, tick "Track cut", inspect. It needs only the Gerber file.
4. **Heat test** page, "Demo card": *Record good card*, tick "Q1 runs too hot", *Power on and test*.
5. **History** page: decide on findings and open the PDF report.

## What the heat test finds
It compares a powered card with a recorded good card, so it needs that recording first.

| Fault | What the program sees | Result |
|---|---|---|
| Shorted or overloaded part | The part is hotter | FAIL |
| Bad joint on a connector or large part | The part is hotter | FAIL |
| Shorted, cracked or burnt track | A hot place beside the parts | FAIL, or REVIEW when it is only a little hotter |
| Broken supply track or joint | Several parts stay cold together | FAIL |
| No supply at all | Almost no current | FAIL |
| Short that trips the current limit | Power goes off; the first warm place is shown if it warmed enough | FAIL |
| Dead part | One part stays cold | FAIL, or REVIEW for a part under about 6 mm |
| Loose or cracked joint | The current jumps | REVIEW |
| Moisture | A cool place before power-on | REVIEW |

It does **not** find faults that change neither heat nor current: corrosion that still conducts, a damaged coating, a thin crack,
a signal track that carries almost no current. Lay the card in the same place each time. Good patterns recorded with an older version
still work, but record them again to use the checks for tracks and moisture.

These checks were tried only in the simulator, with invented temperatures. The limits are in `config/default.yaml` under `thermal`
and must be set again with the real camera and real cards.

## Connection list of a two-sided bare board
The camera scans the top, you turn the board over, and it scans the bottom. Together with the parts list, the program writes which pins
are connected, for example `R1.2 - U1.3`. Use it as a **draft** to draw the schematic in a CAD program such as KiCad.
It is not a finished schematic, and it needs the **bare** board: on an assembled board the parts hide the copper.

1. Copy a card profile and set `stage: bare`, `two_sided: true`, and `pad_finish: gold` or `silver`.
2. Set `allow_copy: true` **only if the board is yours or its owner agreed in writing**: the list shows how the circuit is built.
3. Set `design: pick_and_place` to a CSV with the columns *Ref, Package, PosX, PosY, Rot, Side* (KiCad: *File > Fabrication Outputs > Component Placement*).
   Positions are in mm from the lower left corner of the board. For a board without files, measure the parts and write the CSV yourself.
   Without this file the list has positions only.
4. **Connection list** page: *Scan top side*, turn the board over like a page, *Scan bottom side*. *Save list (CSV)* saves it.

Known packages: chip parts 0402 to 2512, SMA/SMB/SMC, SOD, SOT-23, SOT-223, SOIC, SSOP, TSSOP, MSOP, DIP and one-row connectors.
For any other package the pads are listed as `?1`, `?2`: they are not the real pin numbers.

**Only one side available?** Scan it as the top and press *Only one side?*. Connections through the other side are then missing, and the page says so.

Limits: it sees only the two outer sides, so a board with inner layers gives an incomplete list. A hole with copper on both sides is taken
to be connected. Copper hidden below white print is guessed and listed under *Please check*. Black boards are not supported. The holes must
not be symmetrical, otherwise the sides cannot be joined safely and the program refuses. Pin 1 follows the KiCad directions; other CAD
programs may turn parts differently. **Check the list with a multimeter.**

It was tested on simulated boards whose connections are known, not yet on a real board.

## Modules
| Module | File |
|---|---|
| Find the board, size and angle | `inspectra/board.py` |
| Grid for any size, snake path, smart scan | `inspectra/grid.py` |
| CNC control, X/Y and Z | `inspectra/cnc.py`, `firmware/README.md` |
| Fixed image filters | `inspectra/filters.py` |
| Position measurement and correction | `inspectra/align.py` |
| Good card, Gerber, pick-and-place | `inspectra/design.py` |
| Check 1: compare with the design | `inspectra/compare.py` |
| Check 2: anomaly AI, good cards only | `inspectra/anomaly.py` |
| Check 3: YOLO | `inspectra/detector.py` |
| Connection list of a two-sided board | `inspectra/trace.py`, `inspectra/netlist.py` |
| PASS / FAIL / REVIEW rules | `inspectra/verdict.py` |
| Power-up heat test | `inspectra/thermal.py` |
| Model approval | `inspectra/registry.py` |
| Device detection, benchmark | `inspectra/device.py`, `inspectra/benchmark.py` |
| Cloud connection | `inspectra/cloud.py`, `cloud/`, `training/cloud_job.py` |
| Dashboard | `inspectra/server.py`, `inspectra/static/index.html` |
| Real cameras, lights, power supply | `inspectra/hardware.py` |
| Simulator | `simulator/` |

Guides: `docs/edge.md` (Raspberry Pi and Jetson), `docs/hardware.md`, `docs/protected_card.md`.

## Your own card
Copy `config/cards/protected_card.yaml`, give it a new `id` and `name`, set `stage` to `assembled` or `bare`,
and add design files if you have them. Without a pick-and-place file, parts are found from the picture and named P1, P2...

## Training
    training/download_data.sh                        (about 1 GB)
    .venv/bin/python -m training.prepare_data bare   (or: assembly)
    .venv/bin/python -m training.train bare pi       (or: jetson; or: assembly)

On a computer with ROS, put `env -u PYTHONPATH` in front. A new model is a *candidate*. It works only after
somebody approves it on the Models page, and it must beat the current one on the same test pictures.

![Models page: each computer has its own tested model](docs/images/models.jpg)

### Results on 25 December 2026
Bare boards: 3,603 training pictures of 7 boards, tested on 965 pictures of 2 boards the models had never seen.

| Model for | Network | mAP50 | Precision | Recall | Shorts (AP50) |
|---|---|---|---|---|---|
| Raspberry Pi | YOLO11n, 480 px | 93% | 94% | 90% | 89% |
| Raspberry Pi, 8-bit version | YOLO11n, 480 px | 92% | 94% | 88% | 88% |
| Jetson | YOLO11s, 640 px | 90% | 85% | 93% | **60%** |

The Jetson model misses fewer defects overall but gives more false alarms and is weak on shorts. The comparison with the design file
also looks for shorts, so load the Gerber file whenever you have it.

### Assembled boards, results on 27 December 2026
3,013 training pictures, tested on 321 pictures of other boards. Pictures: public set *pcb-solder-defect-detection* by ParsaVictor,
and a few hand-marked photographs of corroded boards.

| Model for | Network | mAP50 | Precision | Recall |
|---|---|---|---|---|
| Raspberry Pi | YOLO11n, 480 px | 57% | 59% | 58% |
| Raspberry Pi, 8-bit version | YOLO11n, 480 px | 56% | 64% | 51% |
| Jetson | YOLO11s, 640 px | 66% | 74% | 64% |

| AP50 for each defect | Raspberry Pi | Jetson |
|---|---|---|
| Too little solder | 91% | 93% |
| Too much solder | 64% | 64% |
| Solder bridge (short) | 81% | 82% |
| Hole in the solder | 72% | 86% |
| Missing part | 96% | 96% |
| Shifted part | 61% | 78% |
| Burn | 29% | 48% |
| Physical damage | 13% | 41% |
| Oxidation | 8% | 7% |

**Do not rely on these models for burns, physical damage or oxidation.** There are too few public pictures of them (only 5 test photographs
of oxidation, from few boards). For those, use the comparison with a good card, and collect your own pictures.
The machine also runs the model on the good card's picture and ignores what it reports there, because the models raise some false alarms.

These figures come from public pictures, not from your own camera or cards. Speed on a real Pi or Jetson has not been measured;
run `python -m inspectra.benchmark` there.

## Cloud (off)
| Step | Who does it |
|---|---|
| Mark every finding *Defect* or *Acceptable* | operator |
| Send the checked pictures | automatic, every 10 minutes |
| Retrain and test the two models, after 100 new pictures | automatic, on the training computer |
| **Download a new model and use it** | **only after the authority owner approves, with the owner's code** |

The station reads only the test report of a new model and shows it on the Models page. The model file stays in the cloud until
the approval. After it, the file is checked against its report, and it is used only if it tested better than the current model.

An upload needs all three: `cloud.enabled: true`, `allow_cloud: true` in that card's profile, and the keys
`INSPECTRA_S3_KEY` and `INSPECTRA_S3_SECRET` in the environment. Use Amazon S3 or your own server (`cloud/docker-compose.yml`).
A model that learned from a protected card is held back like its pictures. Simulated pictures are never sent.

- **Owner's code**, once on each Pi or Jetson. The owner types it: `.venv/bin/python -m inspectra.owner`.
  Without it no model can be approved. Whoever has the computer's administrator login can remove the code, so protect that login too.
- **Training computer:** `python -m training.cloud_job bare --watch`
- The times and numbers are under `cloud.auto` in `config/default.yaml`.

## Installing on another computer
    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
Add `requirements-pi.txt` on the Raspberry Pi (create the environment with `--system-site-packages` so it finds picamera2),
or `requirements-train.txt` on the training computer. For `./test.sh`, also install `pytest httpx`.
If Ubuntu says that `ensurepip` is not available: `sudo apt install python3-venv`, then repeat.

## Limits
- Tested only on simulated cards and public pictures. The real camera, CNC, power supply and thermal code has not run on hardware.
- The outer 0.8 mm of a card is not compared, and the anomaly AI ignores the outer 2 mm.
- A camera above the card cannot see joints below chips. The thermal camera cannot judge parts smaller than about 6 mm on its own.
- Gerber: one copper layer, no aperture macros, no arcs. Anything else is refused with a message.

## Author
Bharath V

## Licence
Copyright (C) 2026 Bharath V

INSPECTRA is free software under the GNU Affero General Public License, version 3 (AGPL-3.0). The full text is in [LICENSE](LICENSE).
Anyone may use, change and share it, but shared or online versions must also give their source code under this licence.
It comes without any warranty.

Parts made by others:
- Ultralytics YOLO is AGPL-3.0. Selling a closed product needs their commercial licence or a different detector.
- Bare-board pictures: `itsyoboieltr/pcb` on Hugging Face (listed as MIT). Assembled pictures: `ParsaVictor/pcb-solder-defect-detection` on Hugging Face,
  for research, education and internal use only. Ask its author before you sell the models or share the pictures.
- Photographs of corroded boards from Wikimedia Commons: *PCB corrosion* by Binarysequence (CC BY-SA 3.0),
  *Polysix Battery corroded KLM367A* by Untergeek (CC BY-SA 4.0), *NiCd VARTA battery leakage* by John R. Southern (CC BY-SA 2.0).
  Some corroded boards inside the ParsaVictor set look like pictures from repair shops, and their rights are not clear.
