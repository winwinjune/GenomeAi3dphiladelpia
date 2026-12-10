"""Pilot box-conditioned segmentation from reviewed TRAIN-only pixel masks."""
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import mask_annotation_store as store

ROOT = Path(__file__).resolve().parents[1]


def reviewed_rows():
    rows = []
    for task in store.catalog().values():
        latest = store._latest(task["id"])
        if not latest or latest["status"] != "reviewed":
            continue
        if latest.get("provenance") != "user_reviewed" or latest.get("split") != "train":
            raise ValueError("Only user-reviewed training masks may be exported")
        digest = hashlib.sha256(Path(task["path"]).read_bytes()).hexdigest()
        if digest != task["source_sha256"] or digest != latest.get("source_sha256"):
            raise ValueError("Source changed after annotation")
        mask_path = (store.STORE / "records" / task["id"] / latest["mask_file"]).resolve()
        if not mask_path.is_relative_to((store.STORE / "records" / task["id"]).resolve()):
            raise ValueError("Invalid mask path")
        with Image.open(mask_path) as mask:
            pixels = np.asarray(mask)
            if mask.size != (latest["width"], latest["height"]) or not set(np.unique(pixels)).issubset({0, 255}):
                raise ValueError("Mask must be binary and match source coordinates")
        rows.append({"id": task["id"], "source": task["source"], "image_path": task["path"],
                     "source_sha256": digest, "number": task["number"], "box": task["box"],
                     "crop_bounds": latest["crop_bounds"], "mask_path": str(mask_path),
                     "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
                     "touches_crop_edge": latest.get("touches_crop_edge", False)})
    return rows


def progress(show_details=False):
    tasks = store.tasks()["tasks"]
    rows = reviewed_rows()
    result = {"total_tasks": len(tasks), "status_counts": dict(Counter(t["status"] for t in tasks)),
              "reviewed_masks": len(rows), "reviewed_source_photos": len({r["source_sha256"] for r in rows}),
              "by_number": dict(Counter(r["number"] for r in rows)),
              "minimum_photos_for_pilot": 6,
              "note": "Six source photos is a software pilot minimum, not sufficient evidence of generalization."}
    pending = result["status_counts"].get("pending", 0)
    uncertain = result["status_counts"].get("uncertain", 0)
    photos = result["reviewed_source_photos"]
    print("윤곽 정답 저장 현황")
    print(f"검토·저장한 조각: {len(rows)}개 / 작업 대상 {len(tasks)}개")
    print(f"검토한 서로 다른 원본 사진: {photos}장 / 시험 학습 최소 6장")
    print(f"아직 저장하지 않은 조각: {pending}개 · 판단 어려움: {uncertain}개")
    if photos < 6:
        print(f"학습 준비 중: 서로 다른 사진 {6-photos}장을 더 검토·저장해야 합니다.")
    else:
        print("시험 학습을 실행할 수 있습니다. 이 수량이 성능 검증에 충분하다는 뜻은 아닙니다.")
    if not rows:
        print("자동 초안을 열어본 것만으로는 저장되지 않습니다. 주석 화면의 '검토한 마스크 저장'을 눌러 주세요.")
    if show_details:
        print("저장 폴더:", store.STORE)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def export_reviewed(seed=42):
    rows = reviewed_rows()
    groups = sorted({r["source_sha256"] for r in rows})
    if len(groups) < 6:
        raise ValueError(f"Reviewed masks from {len(groups)} source photos; need at least 6 for a pilot source holdout. No drafts will be substituted.")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    held_out = set(groups[:max(2, round(len(groups)*.2))])
    for row in rows:
        row["partition"] = "holdout" if row["source_sha256"] in held_out else "fit"
    folder = ROOT / "outputs/box_mask_v1" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {"purpose": "pilot_source_photo_holdout_within_TVG_train",
                "seed": seed, "rows": rows, "original_dataset_split": "train",
                "warning": "User masks are not expert-certified truth; patient grouping unavailable. No original TVG validation/test images used."}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return folder


def encode(image, mask, box, bounds, size=192):
    image = image.convert("L")
    mask = mask.convert("L")
    if image.size != mask.size:
        raise ValueError("Mask and crop dimensions differ")
    scale = size/max(image.size)
    width, height = max(1, round(image.width*scale)), max(1, round(image.height*scale))
    left, top = (size-width)//2, (size-height)//2
    pixels = np.ones((size, size), dtype=np.float32)
    target = np.zeros((size, size), dtype=np.float32)
    prompt = np.zeros((size, size), dtype=np.float32)
    pixels[top:top+height, left:left+width] = np.asarray(image.resize((width, height), Image.Resampling.BILINEAR))/255.
    target[top:top+height, left:left+width] = np.asarray(mask.resize((width, height), Image.Resampling.NEAREST)) > 127
    x1, y1, x2, y2 = box
    bx, by = bounds[:2]
    x1, x2 = [int(np.clip(round((x-bx)*scale)+left, 0, size)) for x in (x1, x2)]
    y1, y2 = [int(np.clip(round((y-by)*scale)+top, 0, size)) for y in (y1, y2)]
    prompt[y1:y2, x1:x2] = 1
    return torch.from_numpy(np.stack((1-pixels, prompt))), torch.from_numpy(target[None])


class Masks(Dataset):
    def __init__(self, rows, augment=False):
        self.rows, self.augment, self.samples = rows, augment, []
        for row in rows:
            if hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest() != row["source_sha256"]:
                raise ValueError("Exported source image changed")
            if hashlib.sha256(Path(row["mask_path"]).read_bytes()).hexdigest() != row["mask_sha256"]:
                raise ValueError("Exported mask changed")
            with Image.open(row["image_path"]) as source, Image.open(row["mask_path"]) as mask:
                self.samples.append(encode(source.crop(row["crop_bounds"]), mask, row["box"], row["crop_bounds"]))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, index):
        x, y = self.samples[index]
        if self.augment:
            turns = int(torch.randint(4, ()).item())
            x, y = x.rot90(turns, (1, 2)), y.rot90(turns, (1, 2))
            if torch.rand(()) < .5:
                x, y = x.flip(2), y.flip(2)
        return x, y


def block(first, second):
    return nn.Sequential(nn.Conv2d(first, second, 3, padding=1), nn.GroupNorm(4, second), nn.ReLU(),
                         nn.Conv2d(second, second, 3, padding=1), nn.GroupNorm(4, second), nn.ReLU())


class BoxMaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = block(2, 16), block(16, 32), block(32, 64)
        self.d, self.e = block(96, 32), block(48, 16)
        self.out = nn.Conv2d(16, 1, 1)
    def forward(self, x):
        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(torch.cat((F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b), 1))
        return self.out(self.e(torch.cat((F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False), a), 1)))


def metrics(prediction, target):
    intersection = (prediction & target).sum((1, 2, 3)).float()
    union = (prediction | target).sum((1, 2, 3)).float()
    return (2*intersection+1e-6)/(prediction.sum((1, 2, 3))+target.sum((1, 2, 3))+1e-6), (intersection+1e-6)/(union+1e-6)


def train(epochs=30, seed=42):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    rows = reviewed_rows()
    source_count = len({row["source_sha256"] for row in rows})
    if source_count < 6:
        result = {"status": "needs_annotations", "reviewed_masks": len(rows),
                  "reviewed_source_photos": source_count, "required_source_photos": 6,
                  "remaining_source_photos": 6-source_count}
        print(f"검토 저장된 마스크 {len(rows)}개 / 원본 {source_count}장입니다.")
        print(f"아직 학습하지 않았습니다. 서로 다른 원본 {6-source_count}장을 더 검토·저장하세요.")
        print("http://127.0.0.1:8765/annotate 에서 확인 체크 후 '검토한 마스크 저장'을 누르세요.")
        print("화면에 보이는 자동 초안은 저장된 정답에 포함되지 않습니다.")
        return result, None
    torch.manual_seed(seed)
    folder = export_reviewed(seed)
    manifest = json.loads((folder / "manifest.json").read_text())
    fit_rows = [r for r in manifest["rows"] if r["partition"] == "fit"]
    val_rows = [r for r in manifest["rows"] if r["partition"] == "holdout"]
    assert not {r["source_sha256"] for r in fit_rows} & {r["source_sha256"] for r in val_rows}
    fit, val = Masks(fit_rows, True), Masks(val_rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BoxMaskNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    history, best, best_state = [], -1., None
    for epoch in tqdm(range(1, epochs+1), desc="Box-mask pilot epochs"):
        model.train()
        for x, y in DataLoader(fit, batch_size=8, shuffle=True):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            probability = logits.sigmoid()
            overlap = (probability*y).sum((1, 2, 3))
            dice_loss = 1-((2*overlap+1)/(probability.sum((1, 2, 3))+y.sum((1, 2, 3))+1)).mean()
            loss = F.binary_cross_entropy_with_logits(logits, y)+dice_loss
            loss.backward()
            optimizer.step()
        model.eval()
        measured, prompt_scores = [], []
        with torch.inference_mode():
            for x, y in DataLoader(val, batch_size=8):
                target = y.to(device) > .5
                prediction = model(x.to(device)).sigmoid() > .5
                measured.append(torch.stack(metrics(prediction, target), 1).cpu())
                prompt_scores.append(torch.stack(metrics(x[:, 1:2].to(device) > .5, target), 1).cpu())
        values = torch.cat(measured).mean(0)
        prompt_values = torch.cat(prompt_scores).mean(0)
        row = {"epoch": epoch, "holdout_dice": float(values[0]), "holdout_iou": float(values[1]),
               "box_only_dice": float(prompt_values[0]), "box_only_iou": float(prompt_values[1])}
        history.append(row)
        if row["holdout_dice"] > best:
            best = row["holdout_dice"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"model": best_state, "architecture": "box_conditioned_unet_16_32_64_v1",
                "input_channels": ["inverted_grayscale", "target_box"], "size": 192,
                "seed": seed, "manifest": str(folder / "manifest.json")}, folder / "best.pt")
    report = {"fit_masks": len(fit), "holdout_masks": len(val),
              "fit_photos": len({r["source_sha256"] for r in fit_rows}),
              "holdout_photos": len({r["source_sha256"] for r in val_rows}),
              "history": history, "best_holdout_dice": best,
              "limitations": ["Pilot with user-reviewed masks; no pixel ground truth from experts",
                              "Holdout used for epoch selection, not independent final evaluation",
                              "Sigmoid pixel outputs are not calibrated confidence",
                              "No translocation classifier or website model replaced"]}
    (folder / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Saved:", folder, "| best development Dice:", round(best, 4))
    return report, folder


def preview_predictions(folder, limit=6):
    """Compare held-out user masks to the saved model, without retraining."""
    if folder is None:
        print("아직 학습 결과가 없습니다. 윤곽을 검토·저장한 뒤 학습 셀을 다시 실행하세요.")
        return
    import matplotlib.pyplot as plt
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    rows = [r for r in manifest["rows"] if r["partition"] == "holdout"][:limit]
    data = Masks(rows)
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = BoxMaskNet().eval()
    model.load_state_dict(checkpoint["model"])
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 3*len(rows)), squeeze=False)
    with torch.inference_mode():
        for index, (row, (x, y)) in enumerate(zip(rows, data.samples)):
            prediction = model(x[None]).sigmoid() > .5
            dice, iou = metrics(prediction, y[None] > .5)
            background = 1-x[0].numpy()
            for ax in axes[index]:
                ax.imshow(background, cmap="gray", vmin=0, vmax=1)
                ax.axis("off")
            axes[index, 0].contour(x[1].numpy(), [.5], colors=["orange"], linewidths=1)
            axes[index, 1].contour(y[0].numpy(), [.5], colors=["deepskyblue"], linewidths=1)
            if prediction.any():
                axes[index, 2].contour(prediction[0, 0].numpy(), [.5], colors=["limegreen"], linewidths=1)
            axes[index, 0].set_title(f"{row['source']} chr{row['number']}")
            axes[index, 1].set_title("User-reviewed target")
            axes[index, 2].set_title(f"Prediction / Dice {dice.item():.3f} / IoU {iou.item():.3f}")
    plt.tight_layout()
    plt.show()
