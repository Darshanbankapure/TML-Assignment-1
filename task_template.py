import sys
import torch
import torch.nn.functional as F
import pandas as pd
import requests
import numpy as np
from copy import deepcopy
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18
import torchvision.transforms as transforms


BASE        = Path(__file__).parent
PUB_PATH    = BASE / "pub.pt"
PRIV_PATH   = BASE / "priv.pt"
MODEL_PATH  = BASE / "model.pt"
OUTPUT_CSV  = BASE / "submission.csv"

BASE_URL    = "http://34.63.153.158"
API_KEY     = "82652e347ce04036ba8878dcb09f55e9"
TASK_ID     = "01-mia"

BATCH_SIZE  = 128
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 9
N_TTA       = 10


class TaskDataset(Dataset):
    def __init__(self, transform=None):
        self.ids=[]; self.imgs=[]; self.labels=[]; self.transform=transform
    def __getitem__(self, i):
        img = self.imgs[i]
        if self.transform: img = self.transform(img)
        return self.ids[i], img, self.labels[i]
    def __len__(self): return len(self.ids)

class MembershipDataset(TaskDataset):
    def __init__(self, transform=None):
        super().__init__(transform); self.membership=[]
    def __getitem__(self, i):
        id_, img, label = super().__getitem__(i)
        return id_, img, label, self.membership[i]


MEAN = [0.7406, 0.5331, 0.7059]
STD  = [0.1491, 0.1864, 0.1301]

clean_tf = transforms.Compose([
    transforms.Resize(32),
    transforms.Normalize(mean=MEAN, std=STD),
])

tta_tf = transforms.Compose([
    transforms.Resize(32),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(32, padding=4),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.Normalize(mean=MEAN, std=STD),
])


print("Loading datasets...")
pub_ds  = torch.load(PUB_PATH,  weights_only=False)
priv_ds = torch.load(PRIV_PATH, weights_only=False)

print(f"Loading model -> {DEVICE}")
model = resnet18(weights=None)
model.conv1   = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
model.maxpool = torch.nn.Identity()
model.fc      = torch.nn.Linear(512, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval().to(DEVICE)

ce_none = torch.nn.CrossEntropyLoss(reduction="none")

def normalize_01(arr):
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-9)

def tpr_at_fpr(scores, labels, fpr_target=0.05):
    thresholds = np.sort(np.unique(scores))[::-1]
    n_pos = labels.sum(); n_neg = len(labels) - n_pos
    best = 0.0
    for t in thresholds:
        preds = scores >= t
        fpr = (preds & (labels == 0)).sum() / (n_neg + 1e-9)
        tpr = (preds & (labels == 1)).sum() / (n_pos + 1e-9)
        if fpr <= fpr_target:
            best = max(best, tpr)
    return best

def per_class_normalise(signal_arr, labels_arr):
    """Z-score within each class — removes class difficulty bias."""
    out = np.zeros_like(signal_arr, dtype=float)
    for c in range(NUM_CLASSES):
        mask = labels_arr == c
        if mask.sum() < 2:
            out[mask] = signal_arr[mask]; continue
        v = signal_arr[mask]
        out[mask] = (v - v.mean()) / (v.std() + 1e-9)
    return out


def extract_clean(ds):
    ds2 = deepcopy(ds); ds2.transform = clean_tf
    loader = DataLoader(ds2, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    R = {k: [] for k in [
        "ids","labels","neg_loss","mentr","logit","conf",
        "margin","p_y","neg_entr","ratio","grad_norm"
    ]}

    for batch in loader:
        id_, imgs, labels, *_ = batch
        imgs   = imgs.to(DEVICE)
        labels = labels.to(DEVICE)

        with torch.no_grad():
            logits = model(imgs)
            probs  = F.softmax(logits, dim=1)
            loss   = ce_none(logits, labels)
            p_y    = probs[torch.arange(len(labels)), labels]
            p_y_c  = p_y.clamp(1e-7, 1-1e-7)

            # mentr
            t1  = -(1 - p_y_c) * p_y_c.log()
            po  = probs.clone()
            po[torch.arange(len(labels)), labels] = 0.0
            poc = po.clamp(1e-7, 1-1e-7)
            t2  = -(po * (1-poc).log()).sum(dim=1)
            _mentr = -(t1 + t2)

            # ratio (Zarifzadeh 2023)
            om  = ((1-p_y) / (NUM_CLASSES-1)).clamp(1e-7)
            _ratio = p_y_c.log() - om.log()

            top2    = probs.topk(2, dim=1).values
            _conf   = top2[:, 0]
            _margin = top2[:, 0] - top2[:, 1]
            _ne     = (probs * (probs+1e-9).log()).sum(dim=1)  # neg entropy

        imgs_g   = imgs.detach().requires_grad_(True)
        logits_g = model(imgs_g)
        ce_none(logits_g, labels).mean().backward()
        gn = imgs_g.grad.view(imgs_g.size(0), -1).norm(dim=1).detach()

        R["ids"].extend(id_.tolist())
        R["labels"].extend(labels.cpu().tolist())
        R["neg_loss"].extend((-loss).cpu().tolist())
        R["mentr"].extend(_mentr.cpu().tolist())
        R["logit"].extend(((p_y_c/(1-p_y_c)).log()).cpu().tolist())
        R["conf"].extend(_conf.cpu().tolist())
        R["margin"].extend(_margin.cpu().tolist())
        R["p_y"].extend(p_y.cpu().tolist())
        R["neg_entr"].extend(_ne.cpu().tolist())
        R["ratio"].extend(_ratio.cpu().tolist())
        R["grad_norm"].extend((-gn).cpu().tolist()) 

    return {k: np.array(v) for k, v in R.items()}


def extract_tta(ds, n=N_TTA):
    print(f"  TTA: {n} passes...")
    acc = None
    for t in range(n):
        ds2 = deepcopy(ds); ds2.transform = tta_tf
        loader = DataLoader(ds2, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        nl=[]; mn=[]; ra=[]
        with torch.no_grad():
            for batch in loader:
                id_, imgs, labels, *_ = batch
                imgs   = imgs.to(DEVICE)
                labels = labels.to(DEVICE)
                logits = model(imgs)
                probs  = F.softmax(logits, dim=1)
                loss   = ce_none(logits, labels)
                p_y    = probs[torch.arange(len(labels)), labels]
                p_y_c  = p_y.clamp(1e-7, 1-1e-7)

                t1  = -(1-p_y_c)*p_y_c.log()
                po  = probs.clone()
                po[torch.arange(len(labels)), labels] = 0.0
                poc = po.clamp(1e-7, 1-1e-7)
                t2  = -(po*(1-poc).log()).sum(dim=1)
                mn_b = -(t1+t2)

                om   = ((1-p_y)/(NUM_CLASSES-1)).clamp(1e-7)
                ra_b = p_y_c.log() - om.log()

                nl.extend((-loss).cpu().tolist())
                mn.extend(mn_b.cpu().tolist())
                ra.extend(ra_b.cpu().tolist())

        cur = {"tta_neg_loss": np.array(nl),
               "tta_mentr":    np.array(mn),
               "tta_ratio":    np.array(ra)}
        acc = cur if acc is None else {k: acc[k]+cur[k] for k in acc}

    return {k: v/n for k, v in acc.items()}

print("\n[1/4] Clean signals — public set...")
pub    = extract_clean(pub_ds)
pub_gt = np.array([m for m in pub_ds.membership], dtype=int)

print("[2/4] TTA signals — public set...")
pub.update(extract_tta(pub_ds))

print("[3/4] Per-class normalisation...")
for sig in ["neg_loss","mentr","logit","ratio","tta_neg_loss","tta_mentr","tta_ratio"]:
    pub[f"{sig}_pc"] = per_class_normalise(pub[sig], pub["labels"])

ALL_SIGNALS = [
    "neg_loss","mentr","logit","conf","margin","p_y",
    "neg_entr","ratio","grad_norm",
    "tta_neg_loss","tta_mentr","tta_ratio",
    "neg_loss_pc","mentr_pc","logit_pc","ratio_pc",
    "tta_neg_loss_pc","tta_mentr_pc","tta_ratio_pc",
]

print("\nPer-signal TPR@5%FPR on public set:")
weights = {}
for name in ALL_SIGNALS:
    s = tpr_at_fpr(pub[name], pub_gt)
    print(f"  {name:22s}  {s:.4f}")
    weights[name] = max(s, 0.0)

total_w = sum(weights.values()) + 1e-9
ensemble_pub = sum(normalize_01(pub[n]) * (weights[n]/total_w) for n in ALL_SIGNALS)
print(f"\nEnsemble TPR@5%FPR on public set: {tpr_at_fpr(ensemble_pub, pub_gt):.4f}")


print("\n[4/4] Scoring private set...")
priv = extract_clean(priv_ds)
priv.update(extract_tta(priv_ds))
for sig in ["neg_loss","mentr","logit","ratio","tta_neg_loss","tta_mentr","tta_ratio"]:
    priv[f"{sig}_pc"] = per_class_normalise(priv[sig], priv["labels"])

ensemble_priv = np.clip(
    sum(normalize_01(priv[n]) * (weights[n]/total_w) for n in ALL_SIGNALS),
    0.0, 1.0
)

df = pd.DataFrame({"id": priv["ids"].tolist(), "score": ensemble_priv.tolist()})
df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved {len(df)} rows -> {OUTPUT_CSV}")
print(df["score"].describe())

