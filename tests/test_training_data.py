"""The test pictures for assembled boards must not repeat the training pictures."""
import zipfile
import cv2
import numpy as np
import yaml
from training.prepare_data import assembly, photo_group


def test_copies_of_one_photo_share_a_group():
    a = photo_group("sssssc_assembly__0024_00_jpg")
    assert all(photo_group(n) == a for n in ("sssssc_assembly__noise_0024_01_jpg", "sssssc_assembly__changeLight_0024_00_jpg__r90", "sssssc_assembly__filp_0024_03_jpg"))
    assert photo_group("sssssc_assembly__0025_00_jpg") != a
    assert photo_group("neazu_solder__AB1__20240722124003001_jpg__full__r90") == photo_group("neazu_solder__AB1__20240722999999001_jpg__t960_1920")


def test_a_board_is_never_in_two_parts(tmp_path):
    r = np.random.default_rng(0)
    raw = tmp_path / "raw"; raw.mkdir()
    (raw / "data.yaml").write_text(yaml.safe_dump({"names": ["burn", "oxidation"]}))
    with zipfile.ZipFile(raw / "images_and_labels.zip", "w") as z:
        for i in range(40):
            pic = cv2.resize(r.integers(0, 255, (12, 12, 3), np.uint8), (400, 300), interpolation=cv2.INTER_CUBIC)
            # the same photograph as published: once in train, once noisy in test, once under a different number
            for part, name, m in (("train", f"sssssc_assembly__{i:04d}_00_jpg", pic), ("test", f"sssssc_assembly__noise_{i:04d}_00_jpg", pic), ("val", f"numeric123__{i}_png_jpg", pic[:, ::-1])):
                z.writestr(f"images/{part}/{name}.jpg", cv2.imencode(".jpg", m)[1].tobytes())
                z.writestr(f"labels/{part}/{name}.txt", "0 .5 .5 .1 .1\n1 .2 .2 .1 .1\n")
    out = tmp_path / "out"; assembly(raw, out)
    where = {}
    for s in ("train", "val", "test"):
        for f in (out / "images" / s).iterdir():
            n = int(f.stem.replace("noise_", "").split("__")[1].split("_")[0])
            where.setdefault((f.stem.split("_")[0], n), set()).add(s)
            assert (out / "labels" / s / f"{f.stem}.txt").read_text() == "6 .5 .5 .1 .1\n8 .2 .2 .1 .1\n"
            assert s == "train" or "noise" not in f.stem
    assert where and all(len(v) == 1 for v in where.values())
    twins = [i for i in range(40) if where.get(("sssssc", i), {"x"}) == {"train"} and where.get(("numeric123", i), set()) & {"val", "test"}]
    assert not twins


def test_no_corroded_board_is_in_two_parts():
    from pathlib import Path
    import training.prepare_data as p
    photos = yaml.safe_load(Path(p.__file__).with_name("oxidation.yaml").read_text())["photos"]
    names = [x["file"] for x in photos]
    assert len(set(names)) == len(names) and {x["part"] for x in photos} == {"train", "val", "test"}
    assert all(0 <= a < c <= 1 and 0 <= b < d <= 1 for x in photos for a, b, c, d in x["boxes"]) and all(x["boxes"] for x in photos)
