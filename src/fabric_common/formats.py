"""Read heterogeneous fabric-defect datasets into one record format.

Supported per image (first match wins): COCO json, Pascal VOC xml, YOLO txt (bbox / polygon /
YOLO-OBB), DOTA txt, binary masks (connected components). Images without any annotation keep
their folder name as `folder_label` (classification-style datasets): they are only usable as
background images when that folder maps to `background`.

Record = dict(source, image, width, height, objects=[(raw_name, x1, y1, x2, y2), ...] | None,
              folder_label, ann_type, group_key)
Coordinates are absolute pixels of the image as read by OpenCV (what Ultralytics sees).
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MASK_DIR_HINTS = {"mask", "masks", "ground_truth", "groundtruth", "gt", "mask_images", "label_masks",
                  "segmentation_masks", "masks_png"}
MASK_STEM_RE = re.compile(r"^(.*?)[_\-](mask|gt)\d*$", re.I)
GENERIC_DIRS = {"images", "image", "imgs", "img", "train", "test", "valid", "val", "validation", "data",
                "dataset", "labels", "annotations", "ground_truth", "groundtruth", "defect_images",
                "nodefect_images", "mask_images", "jpegimages", "all", "raw", "original", "originals"}
NON_LABEL_TXT = {"readme", "license", "classes", "obj", "train", "val", "test", "valid", "labels",
                 "notes", "names"}
ROBOFLOW_RE = re.compile(r"(_(jpg|jpeg|png|bmp))?\.rf\.[0-9a-f]+$", re.I)


def norm_name(s) -> str:
    return re.sub(r"[\s_\-]+", " ", str(s).strip().lower())


def base_group_key(stem: str) -> str:
    """Roboflow exports add '_jpg.rf.<hash>' - augmented copies share the base stem."""
    return ROBOFLOW_RE.sub("", stem)


def is_mask_file(p: Path) -> bool:
    if MASK_STEM_RE.match(p.stem):
        return True
    return any(part.lower() in MASK_DIR_HINTS for part in p.parts[:-1])


def class_from_dirs(p: Path, root: Path) -> str:
    """First non-generic directory name between the file and the dataset root."""
    for d in p.parents:
        if d == root or root not in d.parents:
            break
        n = norm_name(d.name)
        if {n, n.replace(" ", "_"), n.replace(" ", "")} & GENERIC_DIRS:
            continue
        return d.name
    return "defect"


def _names_from_yaml(p: Path):
    try:
        d = yaml.safe_load(p.read_text(errors="ignore"))
    except Exception:
        return None
    if not isinstance(d, dict) or "names" not in d:
        return None
    names = d["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    return [str(n) for n in names]


def _names_from_txt(p: Path):
    lines = [ln.strip() for ln in p.read_text(errors="ignore").splitlines() if ln.strip()]
    return lines or None


def _parse_voc(p: Path):
    root = ET.parse(p).getroot()
    out = []
    for obj in root.iter("object"):
        name = obj.findtext("name", default="unknown")
        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (TypeError, ValueError):
            continue
        out.append((name, x1, y1, x2, y2))
    return out


def _parse_yolo_txt(p: Path, W: int, H: int, names):
    """YOLO bbox / polygon / OBB (normalised) or DOTA (pixels, class name after 8 coords)."""
    out, bad = [], 0
    for ln in p.read_text(errors="ignore").splitlines():
        tok = ln.split()
        if not tok or ":" in tok[0]:   # DOTA headers 'imagesource:...', 'gsd:...'
            continue
        try:
            vals = [float(t) for t in tok]
        except ValueError:
            vals = None
        if vals is not None:
            c = int(vals[0])
            rest = vals[1:]
            name = names[c] if names and 0 <= c < len(names) else f"id{c}"
            if len(rest) == 4:
                cx, cy, w, h = rest
                out.append((name, (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
            elif len(rest) >= 6 and len(rest) % 2 == 0:
                xs, ys = np.array(rest[0::2]), np.array(rest[1::2])
                if max(xs.max(), ys.max()) <= 1.0 + 1e-6:
                    xs, ys = xs * W, ys * H
                out.append((name, xs.min(), ys.min(), xs.max(), ys.max()))
            else:
                bad += 1
            continue
        # DOTA: x1 y1 x2 y2 x3 y3 x4 y4 class [difficult]
        try:
            coords = [float(t) for t in tok[:8]]
            name = tok[8]
        except (ValueError, IndexError):
            bad += 1  # header lines such as 'imagesource:...'
            continue
        xs, ys = np.array(coords[0::2]), np.array(coords[1::2])
        out.append((name, xs.min(), ys.min(), xs.max(), ys.max()))
    return out, bad


def mask_to_boxes(mask_path: Path, W: int, H: int, min_area=16, dilate=3):
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return []
    binary = (m > 0).astype(np.uint8)
    if binary.sum() == 0:
        return []
    merged = cv2.dilate(binary, np.ones((dilate, dilate), np.uint8)) if dilate > 1 else binary
    n, lab = cv2.connectedComponents(merged)
    sy, sx = H / m.shape[0], W / m.shape[1]
    boxes = []
    for k in range(1, n):
        ys, xs = np.where((lab == k) & (binary > 0))
        if len(xs) < min_area:
            continue
        boxes.append((xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy))
    return boxes


def _image_size(p: Path):
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    return int(img.shape[1]), int(img.shape[0])


def scan_source(root, source: str, mask_min_area=16, mask_dilate=3, log=print):
    """Walk one dataset folder and return (records, problems)."""
    root = Path(root)
    images, masks, txts, xmls, jsons, yamls, name_txts = [], [], [], [], [], [], []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            p = Path(dp) / fn
            ext = p.suffix.lower()
            if ext in IMG_EXT:
                (masks if is_mask_file(p) else images).append(p)
            elif ext == ".txt":
                if p.stem.lower() in {"classes", "obj", "names"}:
                    name_txts.append(p)
                elif p.stem.lower() not in NON_LABEL_TXT:
                    txts.append(p)
            elif ext == ".xml":
                xmls.append(p)
            elif ext == ".json":
                jsons.append(p)
            elif ext in {".yaml", ".yml"}:
                yamls.append(p)
            elif ext in {".names", ".labels"}:
                name_txts.append(p)
    log(f"[{source}] {len(images)} images, {len(masks)} masks, {len(txts)} txt, {len(xmls)} xml, "
        f"{len(jsons)} json under {root}")

    names_by_dir = {}
    for p in yamls:
        n = _names_from_yaml(p)
        if n:
            names_by_dir[p.parent] = n
    for p in name_txts:
        n = _names_from_txt(p)
        if n and p.parent not in names_by_dir:
            names_by_dir[p.parent] = n

    def names_for(p: Path):
        for d in [p.parent, *p.parents]:
            if d in names_by_dir:
                return names_by_dir[d]
            if d == root:
                break
        return None

    # COCO
    coco = {}
    for jp in jsons:
        if jp.stat().st_size > 300e6:
            continue
        try:
            d = json.loads(jp.read_text(errors="ignore"))
        except Exception:
            continue
        if not (isinstance(d, dict) and "images" in d and "annotations" in d):
            continue
        cats = {c["id"]: c.get("name", str(c["id"])) for c in d.get("categories", [])}
        id2file = {im["id"]: Path(im["file_name"]).name for im in d["images"]}
        per = defaultdict(list)
        for a in d["annotations"]:
            if "bbox" not in a or a.get("image_id") not in id2file:
                continue
            x, y, w, h = a["bbox"]
            per[id2file[a["image_id"]]].append((cats.get(a.get("category_id"), "unknown"), x, y, x + w, y + h))
        for im in d["images"]:
            fn = Path(im["file_name"]).name
            coco[(jp.parent, fn)] = per.get(fn, [])
            coco.setdefault(("*", fn), per.get(fn, []))
    if coco:
        log(f"[{source}] COCO entries: {sum(1 for k in coco if k[0] != '*')}")

    txt_by_stem, xml_by_stem = defaultdict(list), defaultdict(list)
    for p in txts:
        txt_by_stem[p.stem].append(p)
    for p in xmls:
        xml_by_stem[p.stem].append(p)
    mask_index = defaultdict(list)
    for p in masks:
        mm = MASK_STEM_RE.match(p.stem)
        stem = mm.group(1) if mm else p.stem
        mask_index[(p.parent.name.lower(), stem)].append(p)
        mask_index[("*", stem)].append(p)

    def pick(cands, img: Path):
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        rel = str(img.parent).replace(os.sep + "images", os.sep + "labels")
        for c in cands:
            if str(c.parent) == rel or c.parent == img.parent:
                return c
        best = max(cands, key=lambda c: len(os.path.commonpath([str(c), str(img)])))
        return best

    records, problems = [], []
    for img in sorted(images):
        size = _image_size(img)
        if size is None:
            problems.append(dict(source=source, image=str(img), problem="unreadable image"))
            continue
        W, H = size
        rec = dict(source=source, image=str(img), width=W, height=H, objects=None, folder_label=None,
                   ann_type="none", group_key=f"{source}:{base_group_key(img.stem)}")
        key = (img.parent, img.name)
        if key in coco or ("*", img.name) in coco:
            rec["objects"] = list(coco.get(key, coco.get(("*", img.name), [])))
            rec["ann_type"] = "coco"
        elif pick(xml_by_stem.get(img.stem), img) is not None:
            try:
                rec["objects"] = _parse_voc(pick(xml_by_stem[img.stem], img))
                rec["ann_type"] = "voc"
            except ET.ParseError:
                problems.append(dict(source=source, image=str(img), problem="bad xml"))
        elif pick(txt_by_stem.get(img.stem), img) is not None:
            tp = pick(txt_by_stem[img.stem], img)
            objs, bad = _parse_yolo_txt(tp, W, H, names_for(tp))
            rec["objects"], rec["ann_type"] = objs, "yolo_txt"
            if bad:
                problems.append(dict(source=source, image=str(img), problem=f"{bad} unparsed label lines"))
        else:
            mk = mask_index.get((img.parent.name.lower(), img.stem))
            if not mk:
                cand = mask_index.get(("*", img.stem)) or []
                # stem-only match is safe only when all candidate masks live in one folder (e.g. AITEX)
                mk = cand if cand and len({c.parent for c in cand}) == 1 and \
                    img.parent.name.lower() not in {"good", "nodefect_images", "normal", "ok"} else None
            if mk:
                cls_name = class_from_dirs(mk[0], root)
                if cls_name == "defect":
                    cls_name = class_from_dirs(img, root)
                objs = []
                for mp in mk:
                    objs += [(cls_name, *b) for b in mask_to_boxes(mp, W, H, mask_min_area, mask_dilate)]
                rec["objects"], rec["ann_type"] = objs, "mask"
            else:
                rec["folder_label"] = class_from_dirs(img, root)
        records.append(rec)
    return records, problems


def raw_class_inventory(records):
    """DataFrame: source, raw name, normalised name, images, boxes, annotation types."""
    import pandas as pd
    rows = defaultdict(lambda: dict(images=0, boxes=0, ann=set()))
    for r in records:
        if r["objects"] is None:
            k = (r["source"], f"[folder] {r['folder_label']}")
            rows[k]["images"] += 1
            rows[k]["ann"].add("folder")
            continue
        if not r["objects"]:
            k = (r["source"], "[empty label]")
            rows[k]["images"] += 1
            rows[k]["ann"].add(r["ann_type"])
            continue
        seen = set()
        for o in r["objects"]:
            k = (r["source"], o[0])
            rows[k]["boxes"] += 1
            rows[k]["ann"].add(r["ann_type"])
            if k not in seen:
                rows[k]["images"] += 1
                seen.add(k)
    out = [dict(source=s, raw_name=n, norm=norm_name(n.replace("[folder] ", "")), images=v["images"],
                boxes=v["boxes"], ann_types=",".join(sorted(v["ann"]))) for (s, n), v in rows.items()]
    return pd.DataFrame(out).sort_values(["source", "images"], ascending=[True, False]).reset_index(drop=True)
