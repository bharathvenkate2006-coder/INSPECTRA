"""Check 2: an AI that has only ever seen good cards, and flags anything unusual.

A small pretrained network turns the picture into features. Each place on the card is
compared with the same place on the good cards (a location-aware PatchCore).
"""
from pathlib import Path
import cv2
import numpy as np

MEAN, STD = np.float32([.485, .456, .406]), np.float32([.229, .224, .225])


class AnomalyModel:
    def __init__(self, onnx_path, threads=2):
        from .detector import ort_session
        self.net = ort_session(onnx_path, threads)
        self.bank, self.limit, self.ready = {}, None, {}

    def features(self, img):
        small = cv2.resize(img, (384, 288), interpolation=cv2.INTER_AREA)
        x = cv2.dnn.blobFromImage(small, 1 / 255, swapRB=True)
        x -= MEAN[None, :, None, None]; x /= STD[None, :, None, None]
        f = self.net.run(None, {"image": x})[0][0]
        f /= np.sqrt(np.einsum("chw,chw->hw", f, f)) + 1e-6
        return f

    @staticmethod
    def variants(img, rng):
        """Small allowed changes: light, noise and movement of a pixel or two."""
        yield img
        for dx, dy, gain in ((2, 0, 1.06), (-2, 0, .94), (0, 2, .97), (0, -2, 1.03), (2, 2, 1.0), (-2, -2, 1.0)):
            m = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), img.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
            yield np.clip(m * gain + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)

    def teach(self, key, img, seed=0):
        """Call once per tile and per good card."""
        self.bank.setdefault(str(key), []).append([self.features(v) for v in self.variants(img, np.random.default_rng(seed))])

    def finish(self):
        """The limit is how much one good picture differs from the other good pictures."""
        worst = 0.0
        for sets in self.bank.values():
            flat = [f for s in sets for f in s]
            for i in range(len(flat)):
                worst = max(worst, float(self._distance(flat[i], self._pad(flat[:i] + flat[i + 1:])).max()))
        self.limit, self.ready = worst, {}

    @staticmethod
    def _pad(bank): return np.pad(np.stack(bank), ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge").astype(np.float32)

    @staticmethod
    def _distance(f, bank):
        """Distance to the most similar good feature at the same place or one step beside it.

        All features have length 1, so distance^2 = 2 - 2 * (dot product): one multiplication pass."""
        h, w = f.shape[1:]
        best = np.full((h, w), -1, np.float32)
        for dy in range(3):
            for dx in range(3):
                np.maximum(best, np.einsum("chw,vchw->vhw", f, bank[:, :, dy:dy + h, dx:dx + w]).max(0), out=best)
        return np.sqrt(np.maximum(2 - 2 * best, 0))

    def score(self, key, img):
        """Map of 'unusualness'; above 1 is more unusual than any good card."""
        key = str(key)
        sets = self.bank.get(key)
        if not sets or not self.limit: return None
        if key not in self.ready: self.ready[key] = self._pad([f for s in sets for f in s])
        d = self._distance(self.features(img), self.ready[key]) / self.limit
        return cv2.resize(d, img.shape[1::-1], interpolation=cv2.INTER_LINEAR)

    def save(self, path):
        arrays = {f"{k}|{i}": np.stack(s).astype(np.float16) for k, sets in self.bank.items() for i, s in enumerate(sets)}
        np.savez(path, limit=self.limit, **arrays)

    def load(self, path):
        z = np.load(path)
        self.bank, self.limit, self.ready = {}, float(z["limit"]), {}
        for name in z.files:
            if name != "limit": self.bank.setdefault(name.split("|")[0], []).append(list(z[name]))      # stays 16-bit to save memory
        return self


def export_backbone(path):
    """Run once on the training computer: saves the pretrained feature network as ONNX."""
    import torch, torchvision
    base = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1").features.eval()

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.a, self.b = base[:4], base[4:9]

        def forward(self, x):
            a = self.a(x); b = self.b(a)
            n = torch.nn.functional.normalize
            return torch.cat([n(a, dim=1), n(torch.nn.functional.interpolate(b, scale_factor=2.0, mode="bilinear"), dim=1)], 1)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(Net().eval(), torch.zeros(1, 3, 288, 384), str(path), input_names=["image"], output_names=["features"], opset_version=17, dynamo=False)
