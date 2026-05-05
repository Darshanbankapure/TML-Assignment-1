import os
import sys
import torch
import torch.nn.functional as F
import pandas as pd
import requests
import random
import argparse
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset
from torchvision.models import resnet18
import torchvision.transforms as transforms
from sklearn.metrics import roc_curve


# config
BASE = Path(__file__).parent
PUB_PATH = BASE / "pub.pt"
PRIV_PATH = BASE / "priv.pt"
MODEL_PATH = BASE / "model.pt"
OUTPUT_CSV = BASE / "submission.csv"

BASE_URL = "http://34.63.153.158"
API_KEY = "82652e347ce04036ba8878dcb09f55e9"
TASK_ID = "01-mia"


# dataset classes
class TaskDataset(Dataset):
    def __init__(self, transform=None):
        self.ids = []
        self.imgs = []
        self.labels = []
        self.transform = transform

    def __getitem__(self, index):
        id_ = self.ids[index]
        img = self.imgs[index]
        if self.transform is not None:
            img = self.transform(img)
        label = self.labels[index]
        return id_, img, label

    def __len__(self):
        return len(self.ids)


class MembershipDataset(TaskDataset):
    def __init__(self, transform=None):
        super().__init__(transform)
        self.membership = []

    def __getitem__(self, index):
        id_, img, label = super().__getitem__(index)
        return id_, img, label, self.membership[index]


# load datasets
print("Loading datasets...")
pub_ds = torch.load(PUB_PATH, weights_only=False)
priv_ds = torch.load(PRIV_PATH, weights_only=False)

# normalization (same as training)
MEAN = [0.7406, 0.5331, 0.7059]
STD  = [0.1491, 0.1864, 0.1301]

transform = transforms.Compose([
    transforms.Resize(32),
    transforms.Normalize(mean=MEAN, std=STD),
])

pub_ds.transform  = transform
priv_ds.transform = transform

# load model
print("Loading model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = resnet18(weights=None)
model.conv1  = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
model.maxpool = torch.nn.Identity()
model.fc     = torch.nn.Linear(512, 9)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
model.to(device)


# ── Feature extraction (multiple attack signals) ──────────────
def extract_features(dataset, has_membership=False):
    results = []
    for i in range(len(dataset)):
        if has_membership:
            id_, img, label, membership = dataset[i]
        else:
            id_, img, label = dataset[i]

        img = img.unsqueeze(0).to(device)
        label_tensor = torch.tensor([label]).to(device)

        with torch.no_grad():
            logits = model(img)
            probs  = F.softmax(logits, dim=1)

            # 1. Cross entropy loss (Shokri et al.)
            loss = F.cross_entropy(logits, label_tensor).item()

            # 2. Prediction entropy (Shokri et al.)
            entropy = -(probs * torch.log(probs + 1e-10)).sum().item()

            # 3. Max confidence
            max_conf = probs.max().item()

            # 4. Correct class confidence
            correct_conf = probs[0, label].item()

            # 5. Logit ratio (Carlini et al.)
            logit_correct = logits[0, label].item()
            logit_others  = torch.cat([
                logits[0, :label],
                logits[0, label+1:]
            ])
            logit_ratio = logit_correct - torch.logsumexp(logit_others, dim=0).item()

        entry = {
            "id":           id_,
            "loss":         loss,
            "entropy":      entropy,
            "max_conf":     max_conf,
            "correct_conf": correct_conf,
            "logit_ratio":  logit_ratio,
        }
        if has_membership:
            entry["membership"] = membership

        results.append(entry)

        if (i + 1) % 500 == 0:
            print(f"  Processed {i+1}/{len(dataset)} samples...")

    return results


# ── Normalize to [0, 1] ───────────────────────────────────────
def normalize(values):
    arr = np.array(values, dtype=float)
    mn, mx = arr.min(), arr.max()
    if mx - mn == 0:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


# ── Evaluate TPR @ 5% FPR ─────────────────────────────────────
def evaluate(scores, labels, name=""):
    fpr, tpr, _ = roc_curve(labels, scores)
    idx      = np.searchsorted(fpr, 0.05)
    tpr_at_5 = tpr[min(idx, len(tpr)-1)]
    print(f"  [{name}] TPR @ 5% FPR: {tpr_at_5:.4f}")
    return tpr_at_5


# ══════════════════════════════════════════════════════════════
# PUBLIC DATASET — test and compare attacks
# ══════════════════════════════════════════════════════════════
print("\nExtracting features from PUBLIC dataset...")
pub_feats = extract_features(pub_ds, has_membership=True)

labels         = [f["membership"] for f in pub_feats]
loss_scores    = 1 - normalize([f["loss"]         for f in pub_feats])
entropy_scores = 1 - normalize([f["entropy"]      for f in pub_feats])
conf_scores    =     normalize([f["max_conf"]      for f in pub_feats])
correct_scores =     normalize([f["correct_conf"]  for f in pub_feats])
logit_scores   =     normalize([f["logit_ratio"]   for f in pub_feats])

print("\n── Individual Attack Results on Public Dataset ──")
evaluate(loss_scores,    labels, "Loss-based      (Shokri)")
evaluate(entropy_scores, labels, "Entropy-based   (Shokri)")
evaluate(conf_scores,    labels, "Max-Confidence          ")
evaluate(correct_scores, labels, "Correct-Conf            ")
evaluate(logit_scores,   labels, "Logit-Ratio    (Carlini)")

combined_pub = (loss_scores + entropy_scores + conf_scores + correct_scores + logit_scores) / 5
print("\n── Combined Attack Result ──")
evaluate(combined_pub, labels, "COMBINED (all signals)  ")


# ══════════════════════════════════════════════════════════════
# PRIVATE DATASET — generate submission
# ══════════════════════════════════════════════════════════════
print("\nExtracting features from PRIVATE dataset...")
priv_feats = extract_features(priv_ds, has_membership=False)

loss_scores_p    = 1 - normalize([f["loss"]         for f in priv_feats])
entropy_scores_p = 1 - normalize([f["entropy"]      for f in priv_feats])
conf_scores_p    =     normalize([f["max_conf"]      for f in priv_feats])
correct_scores_p =     normalize([f["correct_conf"]  for f in priv_feats])
logit_scores_p   =     normalize([f["logit_ratio"]   for f in priv_feats])

combined_p = (loss_scores_p + entropy_scores_p + conf_scores_p + correct_scores_p + logit_scores_p) / 5

# ── Save submission ───────────────────────────────────────────
df = pd.DataFrame([
    {"id": f["id"], "score": float(combined_p[i])}
    for i, f in enumerate(priv_feats)
])
df.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ submission.csv saved with {len(df)} rows!")
print(df.head(10))


# ══════════════════════════════════════════════════════════════
# SUBMIT TO LEADERBOARD
# ══════════════════════════════════════════════════════════════
def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)

parser = argparse.ArgumentParser(description="Submit a CSV file to the server.")
args = parser.parse_args()

if not OUTPUT_CSV.exists():
    die(f"File not found: {OUTPUT_CSV}")

try:
    with open(OUTPUT_CSV, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/submit/{TASK_ID}",
            headers={"X-API-Key": API_KEY},
            files={"file": (OUTPUT_CSV.name, f, "application/csv")},
            timeout=(10, 600),
        )
    try:
        body = resp.json()
    except Exception:
        body = {"raw_text": resp.text}

    if resp.status_code == 413:
        die("Upload rejected: file too large (HTTP 413).")

    resp.raise_for_status()

    print("Successfully submitted!")
    print("Server response:", body)
    submission_id = body.get("submission_id")
    if submission_id:
        print(f"Submission ID: {submission_id}")

except requests.exceptions.RequestException as e:
    detail = getattr(e, "response", None)
    print(f"Submission error: {e}")
    if detail is not None:
        try:
            print("Server response:", detail.json())
        except Exception:
            print("Server response (text):", detail.text)
    sys.exit(1)
