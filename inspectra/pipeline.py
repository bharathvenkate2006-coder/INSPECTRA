"""The inspection itself: overview, grid, scan, checks and result."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
import cv2
import numpy as np
from . import compare as cmp, netlist, thermal, trace
from .align import locate
from .anomaly import AnomalyModel
from .board import BoardPose, find_board, flip_pose, overview_homography
from .compare import Finding
from .design import Design, design_from_gerber, find_parts, measure_unknown_sizes, read_pick_and_place, render_gerber
from .detector import Detector
from .device import device_of, settings
from .filters import preprocess, sharpness
from .grid import check_reach, plan_grid
from .verdict import fuse

MARGIN = 4.0             # mm kept around the board while learning a good card


class Stopped(RuntimeError):
    pass


class Inspector:
    def __init__(self, cfg, hw, on_event=None):
        self.cfg, self.hw = cfg, hw
        self.emit = on_event or (lambda kind, **d: None)
        self.refs = Path(cfg["data_dir"]) / "designs"
        self.stop_flag = threading.Event()
        self.H = overview_homography(cfg)
        self.ppm = cfg["scan"]["px_per_mm"]
        self.models = Path(cfg["models"]["dir"])
        self.device, self.speed = device_of(cfg), settings(cfg)
        cv2.setNumThreads(self.speed["cv_threads"])
        self._usual_key = self._usual_found = None
        self._yolo, self._good = {}, None        # loaded models stay in memory between cards
        self.fov = usable_fov(cfg)

    # ---------- movement and pictures ----------
    def _check_stop(self):
        if self.stop_flag.is_set(): raise Stopped("The scan was stopped")

    def _go(self, xy):
        """Moves the head to a fixed place, if the settings name one."""
        if xy: self.hw.cnc.move(*xy)

    def overview(self):
        """Overview picture, with the head out of the camera's view."""
        self._go(self.cfg["overview"].get("park_at"))
        return self.hw.overview()

    def _capture(self, xy):
        """Moves, takes a picture, and repeats it if it is blurred."""
        s, best = self.cfg["scan"], None
        z = self.cfg["machine"]["z_focus_mm"] if "Z" in self.cfg["machine"]["axes"] else None
        self.hw.cnc.move(xy[0], xy[1], z)
        for i in range(s["retries"] + 1):
            self._check_stop()
            raw = self.hw.closeup(); v = sharpness(raw)
            if best is None or v > best[1]: best = (raw, v)
            if v >= s["min_sharpness"]: break
        return preprocess(best[0]), best[1]

    def _to_board(self, img, at, pose, origin, corr, size):
        """Turns a camera picture into board coordinates. corr = true minus assumed position, board mm."""
        fov, px = self.cfg["closeup"]["fov_mm"], self.cfg["closeup"]["size_px"]
        s = px[0] / fov[0]
        m = pose.matrix()[:, :2]
        start = pose.to_machine([np.array(origin) - corr])[0]
        a = np.zeros((2, 3)); a[:, :2] = m / self.ppm * s
        a[:, 2] = (start - at) * s + np.array(px) / 2
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        out = cv2.warpAffine(img, a, size, flags=flags)
        ok = cv2.warpAffine(np.full(img.shape[:2], 255, np.uint8), a, size, flags=flags)
        return out, (ok > 250).astype(np.uint8)

    def _tile_px(self, t, fov=None):
        fov = fov or self.fov
        x, y, *_ = t.rect(fov)
        return int(round(x * self.ppm)), int(round(y * self.ppm)), int(round(fov[0] * self.ppm)), int(round(fov[1] * self.ppm))

    def look(self):
        """Overview picture and the board's place on the bed."""
        img = self.overview()
        pose = find_board(img, self.H)
        self.emit("board", width=pose.width, height=pose.height, angle=pose.angle_deg, x=pose.x, y=pose.y)
        return img, pose

    def _overview_to_board(self, img, pose, ppm=5):
        H = np.vstack([pose.matrix(), [0, 0, 1]]) @ np.diag([1 / ppm, 1 / ppm, 1])
        M = np.linalg.inv(self.H) @ H
        return cv2.warpPerspective(img, M, (int(pose.width * ppm), int(pose.height * ppm)), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def _check_angle(self, pose):
        a, limit = abs((pose.angle_deg + 90) % 180 - 90), self.cfg["scan"]["max_angle_deg"]
        if a > limit:
            raise RuntimeError(f"The card lies at {a:.0f} degrees. Turn it straight (at most {limit} degrees), long side along X")

    def _which_way(self, img, pose, design):
        """A rectangle looks the same after half a turn; the good card's picture decides."""
        def g(i):
            i = cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2)
            return cv2.GaussianBlur(cv2.magnitude(cv2.Sobel(i, cv2.CV_32F, 1, 0), cv2.Sobel(i, cv2.CV_32F, 0, 1)), (0, 0), 2)
        best = None
        for p in (pose, flip_pose(pose)):
            v = self._overview_to_board(img, p)
            r = cv2.resize(design.image, v.shape[1::-1], interpolation=cv2.INTER_AREA)
            s = float(np.corrcoef(g(v).ravel(), g(r).ravel())[0, 1])
            if best is None or s > best[0]: best = (s, p)
        return best[1], best[0]

    # ---------- a board seen for the first time ----------
    def photograph(self):
        """Scans the whole board without knowing it. Returns one sharp picture with exact edges."""
        _, pose = self.look()
        self._check_angle(pose)
        tiles, shape = plan_grid(pose.width, pose.height, self.fov, self.cfg["scan"]["overlap"])
        targets = check_reach(tiles, pose, self.cfg["machine"]["travel_mm"])
        self.emit("grid", rows=shape[0], cols=shape[1], tiles=[vars(t) for t in tiles], width=pose.width, height=pose.height)
        W, H = int((pose.width + 2 * MARGIN) * self.ppm), int((pose.height + 2 * MARGIN) * self.ppm)
        canvas, done = np.zeros((H, W, 3), np.uint8), np.zeros((H, W), np.uint8)
        corr = np.zeros(2)
        for t, xy in zip(tiles, targets):
            self._check_stop()
            img, sharp = self._capture(xy)
            if sharp < self.cfg["scan"]["min_sharpness"]:
                raise RuntimeError(f"Grid {t.index + 1} is blurred (sharpness {sharp:.0f}). Focus the camera and scan again")
            x, y, w, h = self._tile_px(t, self.cfg["closeup"]["fov_mm"]); m = int(MARGIN * self.ppm)     # learn from the whole picture
            for step in range(2):
                part, ok = self._to_board(img, xy, pose, (x / self.ppm, y / self.ppm), corr, (w, h))
                Y, X = slice(max(y + m, 0), min(y + m + h, H)), slice(max(x + m, 0), min(x + m + w, W))
                part, ok = part[Y.start - y - m:Y.stop - y - m, X.start - x - m:X.stop - x - m], ok[Y.start - y - m:Y.stop - y - m, X.start - x - m:X.stop - x - m]
                if step or t.index == 0: break
                dx, dy, score = locate(part, canvas[Y, X], done[Y, X] & cv2.erode(ok, np.ones((25, 25), np.uint8)), max_shift=int(self.cfg["scan"]["repeat_mm"] * self.ppm))
                if score > .6: corr = corr + np.array([dx, dy]) / self.ppm
            new = (ok > 0) & (done[Y, X] == 0)
            canvas[Y, X][new] = part[new]; done[Y, X][new] = 1
            self._tile_event(t, part, "taught", sharp)
        # Find the exact board edges in the sharp picture, so design files line up with it.
        exact = find_board(cv2.copyMakeBorder(canvas, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(20, 19, 20)), np.diag([1 / self.ppm, 1 / self.ppm, 1.0]), 100)
        w, h = int(round(exact.width * self.ppm)), int(round(exact.height * self.ppm))
        a = np.hstack([exact.matrix()[:, :2], exact.matrix()[:, 2:] * self.ppm])
        full = cv2.copyMakeBorder(canvas, 40, 40, 40, 40, cv2.BORDER_CONSTANT)
        return cv2.warpAffine(full, a, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def trace_side(self, card, side):
        """Connection list: scans one side. After the bottom, both sides are joined."""
        if card["stage"] != "bare" or not card.get("two_sided"): raise ValueError("The connection list needs a card profile with stage: bare and two_sided: true")
        if card.get("allow_copy") is not True: raise PermissionError("Locked: the card's owner has not allowed a connection list (allow_copy in the card profile)")
        self.stop_flag.clear()
        folder = Path(self.cfg["data_dir"]) / "trace" / card["id"]
        if side == "bottom" and not (folder / "top.png").exists(): raise ValueError("Scan the top side first")
        image = self.photograph()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "result.json").unlink(missing_ok=True)              # an old list must not pass for the new board
        if side == "top":
            trace.read_side(image, self.ppm, card.get("pad_finish", "gold"))     # complain now, not after the board was turned
            cv2.imwrite(str(folder / "top.png"), image)
            return None
        cv2.imwrite(str(folder / "bottom.png"), image)
        self.emit("note", text="Joining the two sides")
        return self.trace_map(card, image)

    def trace_map(self, card, bottom=None):
        """Makes the list from the saved top side, with the bottom side or without it."""
        folder = Path(self.cfg["data_dir"]) / "trace" / card["id"]
        if card.get("allow_copy") is not True: raise PermissionError("Locked: the card's owner has not allowed a connection list (allow_copy in the card profile)")
        if not (folder / "top.png").exists(): raise ValueError("Scan the top side first")
        (folder / "result.json").unlink(missing_ok=True)
        result, numbers = trace.connect(cv2.imread(str(folder / "top.png")), bottom, self.ppm, card.get("pad_finish", "gold"))
        result["scanned_at"] = time.strftime("%Y-%m-%d %H:%M")
        file = (card.get("design") or {}).get("pick_and_place")
        if file:
            read = {side: read_pick_and_place(Path(card.get("folder", ".")) / file, result["height"], side) for side in trace.SIDES}
            if read["top"] == read["bottom"]: read["bottom"] = []             # the file names no side: all parts are on top
            result["netlist"] = netlist.build(result, numbers, [(p, side) for side, parts in read.items() for p in parts], self.ppm)
        trace.save(folder, result, numbers)
        return result

    # ---------- teaching ----------
    def teach(self, card, extra=False):
        """Scans a known-good card. extra=True adds another good card to the anomaly AI."""
        self.stop_flag.clear()
        gerber = (card.get("design") or {}).get("gerber")
        if card["stage"] == "bare" and gerber and card.get("size_mm"):
            d = design_from_gerber(card["id"], Path(card["folder"]) / gerber, *card["size_mm"], self.ppm)
            d.save(self.refs)
            self.emit("taught", card=card["id"], parts=0)
            return d
        old = Design.load(self.refs, card["id"])
        if extra:
            if old is None: raise RuntimeError("Teach the first good card before adding more")
            image, valid, _, _ = self._scan(card, old, smart=False)
            self._teach_anomaly(card, old, image, more=True)
            self.emit("taught", card=card["id"], parts=len(old.parts))
            return old
        image = self.photograph()
        height, width = (v / self.ppm for v in image.shape[:2])
        files, base = card.get("design") or {}, Path(card.get("folder", "."))
        parts, copper = [], None
        if card["stage"] == "assembled":
            parts = measure_unknown_sizes(read_pick_and_place(base / files["pick_and_place"], height), image, self.ppm) \
                if files.get("pick_and_place") else find_parts(image, self.ppm)
        elif files.get("gerber"):
            copper = render_gerber(base / files["gerber"], width, height, self.ppm)
        d = Design(card["id"], card["stage"], width, height, self.ppm, image, parts, copper)
        d.save(self.refs)
        self._teach_anomaly(card, d, image)
        self.emit("taught", card=card["id"], parts=len(parts))
        return d

    def _anomaly_file(self, card_id): return self.refs / card_id / "anomaly.npz"

    def _teach_anomaly(self, card, d, image, more=False):
        net = self.models / "features.onnx"
        if not net.exists():
            self.emit("note", text="The anomaly AI is off: models/features.onnx is missing"); return
        m = AnomalyModel(net, self.speed["threads"])
        f = self._anomaly_file(card["id"])
        if more and f.exists(): m.load(f)
        for t in self._tiles(d)[0]:
            m.teach(f"{t.row}-{t.col}", self._crop(image, t), seed=t.index)
        m.finish(); m.save(f); self._good = None

    # ---------- inspection ----------
    def _tiles(self, d, smart=False):
        return plan_grid(d.width, d.height, self.fov, self.cfg["scan"]["overlap"], d.rois() if smart else None)

    def _crop(self, image, t):
        x, y, w, h = self._tile_px(t)
        return cmp._crop(image, x, y, x + w, y + h)

    def _tile_event(self, t, img, state, sharp=0, shift=0.0):
        ok, jpg = cv2.imencode(".jpg", cv2.resize(img, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
        self.emit("tile", index=t.index, state=state, sharpness=round(sharp), shift=round(float(shift), 2), jpg=jpg.tobytes())

    def _scan(self, card, d, smart=None, each=None):
        """each(tile, picture) is called for every sharp grid, while the machine moves on."""
        s, findings = self.cfg["scan"], []
        over, pose = self.look()
        if abs(pose.width - d.width) > 4 or abs(pose.height - d.height) > 4:
            raise RuntimeError(f"This board is {pose.width:.0f} x {pose.height:.0f} mm, but the design is {d.width:.0f} x {d.height:.0f} mm. Is it the right card?")
        self._check_angle(pose)
        pose, sure = self._which_way(over, pose, d)
        pose = BoardPose(pose.x, pose.y, pose.angle_deg, d.width, d.height)
        tiles, shape = self._tiles(d, s["smart"] if smart is None else smart)
        targets = check_reach(tiles, pose, self.cfg["machine"]["travel_mm"])
        self.emit("grid", rows=shape[0], cols=shape[1], tiles=[vars(t) for t in tiles], width=d.width, height=d.height)
        H, W = d.image.shape[:2]
        canvas, done = d.image.copy(), np.zeros((H, W), np.uint8)
        corr, log = np.zeros(2), []
        limits = np.array(self.cfg["machine"]["travel_mm"][:2])
        for t, target in zip(tiles, targets):
            if not t.inspect:
                log.append({"index": t.index, "state": "skipped"}); self.emit("tile", index=t.index, state="skipped", jpg=None); continue
            self._check_stop()
            x, y, w, h = self._tile_px(t)
            origin, ref = (x / self.ppm, y / self.ppm), self._crop(d.image, t)
            xy = np.clip(pose.to_machine([np.array([t.cx, t.cy]) - corr])[0], 0, limits)
            for attempt in range(2):
                img, sharp = self._capture(xy)
                part, ok = self._to_board(img, xy, pose, origin, corr, (w, h))
                dx, dy, score = locate(part, ref, max_shift=int(min(s["max_correction_mm"] * self.ppm, .3 * h)))
                found = score > .35
                step = np.array([dx, dy]) / self.ppm if found else np.zeros(2)
                corr = corr + step
                if np.hypot(*step) <= s["recenter_mm"] or attempt: break
                xy = np.clip(pose.to_machine([np.array([t.cx, t.cy]) - corr])[0], 0, limits)     # go to the right place
            if np.hypot(*corr) > s["max_correction_mm"]:
                raise RuntimeError(f"The CNC is {np.hypot(*corr):.1f} mm away from the expected place. Set the zero point again")
            part, ok = self._to_board(img, xy, pose, origin, corr, (w, h))
            state = "ok"
            if sharp < s["min_sharpness"]:
                state = "blurred"
                findings.append(Finding("blurred", "scan", t.rect(self.fov), 1.0, f"Grid {t.index + 1} is blurred and was not checked"))
            elif not found and _edgy(ref):
                state = "lost"
                findings.append(Finding("not_matched", "scan", t.rect(self.fov), 1.0, f"Grid {t.index + 1} does not match the good card"))
            if state == "ok":
                Y, X = slice(max(y, 0), min(y + h, H)), slice(max(x, 0), min(x + w, W))
                p, o = part[Y.start - y:Y.stop - y, X.start - x:X.stop - x], ok[Y.start - y:Y.stop - y, X.start - x:X.stop - x] > 0
                if not d.drawn: p = cmp.match_gain(p, d.image[Y, X])
                new = o & (done[Y, X] == 0)
                canvas[Y, X][new] = p[new]; done[Y, X][new] = 1
                if each: each(t, self._crop(canvas, t).copy())
            log.append({"index": t.index, "state": state, "sharpness": round(sharp), "shift_mm": [round(float(v), 2) for v in corr], "match": round(score, 2)})
            self._tile_event(t, part, state, sharp, np.hypot(*corr))
        # Anything that was meant to be seen but was not must be reported, never assumed good.
        want = np.zeros((H, W), np.uint8)
        for t, l in zip(tiles, log):
            if l["state"] == "ok":
                x, y, w, h = self._tile_px(t); want[max(y, 0):y + h, max(x, 0):x + w] = 1
        e = int(cmp.EDGE * self.ppm)
        gap = (want & (done == 0)).astype(np.uint8); gap[:e] = 0; gap[-e:] = 0; gap[:, :e] = 0; gap[:, -e:] = 0
        n, _, box, _ = cv2.connectedComponentsWithStats(gap)
        for i in range(1, n):
            if box[i, 4] < .25 * self.ppm ** 2: continue
            x, y, w, h = box[i, :4] / self.ppm
            findings.append(Finding("not_seen", "scan", (x, y, x + w, y + h), 1.0, f"An area of {box[i, 4] / self.ppm ** 2:.1f} mm2 was not photographed"))
        return canvas, done, findings, {"grid": shape, "tiles": log, "orientation_match": round(sure, 2), "size_mm": [round(d.width, 1), round(d.height, 1)]}

    def inspect(self, card):
        self.stop_flag.clear()
        t0 = time.time()
        d = Design.load(self.refs, card["id"])
        if d is None: raise RuntimeError("This card is not taught yet. Teach a good card or load its Gerber file first")
        yolo, good = self._detector(card["stage"]), None if d.drawn else self._anomaly_model(card["id"])
        jobs, waiting, busy = [], deque(), [0.0]

        def ai(t, img):
            t1 = time.time()
            heat = good.score(f"{t.row}-{t.col}", img) if good else None
            named = yolo(img, self.cfg["checks"]["yolo_conf"]) if yolo else []
            busy[0] += time.time() - t1
            return t, heat, named

        def each(t, img):
            if not (yolo or good): return
            while len(waiting) >= 6: waiting.popleft().result()          # keeps memory small on a large card
            f = pool.submit(ai, t, img); jobs.append(f); waiting.append(f)

        pool = ThreadPoolExecutor(1, thread_name_prefix="ai")
        try: image, done, findings, info = self._scan(card, d, each=each)
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        info["scan_s"] = round(time.time() - t0, 1); t1 = time.time()
        self.emit("note", text="Checking the pictures")
        seen = lambda p: _covered(done, p.rect(), self.ppm)
        for p in d.parts:
            if not seen(p): continue
            f = cmp.check_part(p, image, d.image, self.ppm, self.cfg)
            if f: findings.append(f)
        if d.copper is not None and card["stage"] == "bare":
            findings += cmp.check_copper(image, d.copper, done, self.ppm, self.cfg)
        used = ["design"]
        if not d.drawn:
            findings += cmp.differences(image, d.image, done, self.ppm, self.cfg, [f.box for f in findings if f.source == "design"])
            used.append("difference")
        results = [f.result() for f in jobs]
        pool.shutdown()
        if good: findings += self._anomalies(results, image.shape[:2]); used.append("anomaly")
        if yolo:
            named = self._named(results)
            if not d.drawn:                                # what it also reports on the good card is a false alarm
                usual = self._usual(card, d, yolo, [t for t, *_ in results]) if named else []
                kept = [f for f in named if not any(f.kind == u.kind and cmp.overlap(f.box, u.box) > .5 for u in usual)]
                info["same_on_good_card"], named = len(named) - len(kept), kept
            findings += named; used.append("yolo")
        info["ai_s"], info["device"], info["engine"] = round(busy[0], 2), self.device, yolo.engine.name if yolo else None
        info["checks"], info["check_s"] = used, round(time.time() - t1, 1)
        verdict, findings = fuse(findings, self.cfg)
        return verdict, findings, info, image

    def _anomaly_model(self, card_id):
        f, net = self._anomaly_file(card_id), self.models / "features.onnx"
        if not (f.exists() and net.exists()): return None
        key = (card_id, f.stat().st_mtime_ns)
        if not self._good or self._good[0] != key:
            self._good = None                                            # free the old one first
            self._good = (key, AnomalyModel(net, self.speed["threads"]).load(f))
        return self._good[1]

    def _anomalies(self, results, shape):
        H, W = shape
        heat = np.zeros((H, W), np.float32)
        for t, s, _ in results:
            if s is None: continue
            x, y, w, h = self._tile_px(t)
            Y, X = slice(max(y, 0), min(y + h, H)), slice(max(x, 0), min(x + w, W))
            heat[Y, X] = np.maximum(heat[Y, X], s[Y.start - y:Y.stop - y, X.start - x:X.stop - x])
        limit = self.cfg["checks"]["anomaly_margin"]
        e = int(self.cfg["checks"]["anomaly_edge_mm"] * self.ppm)      # the network also sees the bed here
        heat[:e] = 0; heat[-e:] = 0; heat[:, :e] = 0; heat[:, -e:] = 0
        n, _, st, _ = cv2.connectedComponentsWithStats((heat > limit).astype(np.uint8))
        out = []
        for i in range(1, n):
            x, y, w, h = st[i, :4]
            v = float(heat[y:y + h, x:x + w].max())
            out.append(Finding("anomaly", "anomaly", tuple(np.array([x, y, x + w, y + h]) / self.ppm), min(1.0, v / limit / 2), f"Unusual area, {v:.1f} times the good-card limit"))
        return out

    def _detector(self, stage):
        if stage not in self._yolo:
            kind = "bare" if stage == "bare" else "assembly"
            folder = self.models / self.cfg["models"][kind] / self.device / "current"
            self._yolo[stage] = Detector(folder, self.speed["threads"]) if (folder / "model.onnx").exists() else None
        return self._yolo[stage]

    def reload_models(self): self._yolo, self._good, self._usual_key = {}, None, None

    def _usual(self, card, d, yolo, tiles):
        """What the model reports on the good card's own picture. Kept until the card or the model changes."""
        spots = tuple(self._tile_px(t) for t in tiles)
        key = (card["id"], id(yolo), hash(d.image[::7, ::7].tobytes()), spots)
        if key != self._usual_key:
            out = []
            for t, (x, y, w, h) in zip(tiles, spots):
                self._check_stop()
                m = max(0, -x, -y, x + w - d.image.shape[1], y + h - d.image.shape[0])
                pic = cv2.copyMakeBorder(d.image, m, m, m, m, cv2.BORDER_REPLICATE)[y + m:y + m + h, x + m:x + m + w]
                out.append((t, None, yolo(pic, self.cfg["checks"]["yolo_conf"] / 2)))      # half: a slightly weaker alarm is the same alarm
            self._usual_key, self._usual_found = key, self._named(out)
        return self._usual_found

    def _named(self, results):
        out = []
        for t, _, named in results:
            x, y, *_ = self._tile_px(t)
            for name, score, (x0, y0, x1, y1) in named:
                out.append(Finding(name, "yolo", tuple(np.array([x + x0, y + y0, x + x1, y + y1]) / self.ppm), score, f"{name.replace('_', ' ').capitalize()} ({score:.0%}), seen by YOLO only"))
        return out

    # ---------- thermal ----------
    def heat_run(self, card, on_sample=None):
        self.stop_flag.clear()
        d = Design.load(self.refs, card["id"])
        if d is None or not d.parts: raise RuntimeError("Teach the good card first, so the program knows where the parts are")
        self._go(self.cfg["thermal"].get("sensor_at"))
        return d, thermal.run_test(self.hw, card, d.parts, (d.width, d.height), self.cfg, on_sample, self.stop_flag.is_set)

    def heat_teach(self, card, on_sample=None):
        _, run = self.heat_run(card, on_sample)
        thermal.save_signature(self.refs / card["id"] / "heat.json", thermal.signature([run]))
        return run

    def heat_test(self, card, on_sample=None):
        good = thermal.load_signature(self.refs / card["id"] / "heat.json")
        if good is None: raise RuntimeError("Record the heat pattern of a good card first")
        d, run = self.heat_run(card, on_sample)
        verdict, findings = fuse(thermal.compare(run, good, d.parts, self.cfg), self.cfg)
        return verdict, findings, run, good


def usable_fov(cfg):
    """The part of a picture that is certain to be on target when the card lies at the largest
    allowed angle and the CNC is off by the largest error that is not corrected by a new move."""
    (w, h), a, slack = cfg["closeup"]["fov_mm"], np.deg2rad(cfg["scan"]["max_angle_deg"]), 2 * cfg["scan"]["recenter_mm"]
    k = min((w - slack) / (w * np.cos(a) + h * np.sin(a)), (h - slack) / (w * np.sin(a) + h * np.cos(a)))
    return round(float(w * k), 2), round(float(h * k), 2)


def _covered(done, rect, ppm):
    x0, y0, x1, y1 = (int(max(v, 0) * ppm) for v in rect)
    a = done[y0:y1, x0:x1]
    return a.size > 0 and a.mean() > .9


def _edgy(ref):
    return cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 0), cv2.CV_32F).std() > 2.5
