import os
import sys
import time
import pandas as pd
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.tfidf_ovr import TfidfOvRModel
from src.taxonomy.scopus_taxonomy import APPROVED_20_SCOPUS_CATEGORIES

train_csv = PROJECT_ROOT / "data" / "splits" / "train.csv"
val_csv = PROJECT_ROOT / "data" / "splits" / "val.csv"
artifact_dir = PROJECT_ROOT / "models_saved"
artifact_path = artifact_dir / "tfidf_ovr_model.joblib"

print(f"Loading train data from: {train_csv}")
train_df = pd.read_csv(train_csv)
val_df = pd.read_csv(val_csv)

print(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")

# Initialize Model 2 with selected Configuration B (2x title weighting)
model = TfidfOvRModel(
    approved_categories=APPROVED_20_SCOPUS_CATEGORIES,
    ngram_range=(1, 2),
    sublinear_tf=True,
    max_features=20000,
    class_weight="balanced",
    solver="liblinear",
    max_iter=1000,
    title_multiplier=2,
    random_state=42,
    max_tags=5,
    default_threshold=0.50,
)

print("\n--- Fitting Model 2 (TF-IDF + One-vs-Rest) on TRAINING DATA ONLY ---")
t0 = time.time()
model.fit(train_df)
train_time = time.time() - t0
print(f"Training completed in {train_time:.2f} seconds!")

print("\n--- Tuning Per-Category Thresholds on VALIDATION DATA ONLY ---")
t1 = time.time()
tuned_thresholds = model.tune_thresholds(val_df)
tune_time = time.time() - t1
print(f"Threshold tuning completed in {tune_time:.2f} seconds!")
print("Tuned thresholds per category:")
for cat, th in tuned_thresholds.items():
    print(f"  {cat:<6}: {th:.2f}")

print(f"\n--- Saving Model Artifact to {artifact_path} ---")
artifact_dir.mkdir(parents=True, exist_ok=True)
model.save(artifact_path)
artifact_size = os.path.getsize(artifact_path)
print(f"Artifact saved successfully! Size: {artifact_size:,} bytes ({artifact_size / (1024*1024):.2f} MB)")

print("\n--- Verifying Model Reload from Disk ---")
loaded_model = TfidfOvRModel.load(artifact_path)
test_title = "Deep Learning for Glioma Tumor Segmentation using MRI"
test_body = "Convolutional neural networks were applied to brain tumor MRI scans for automated oncology segmentation."
pred1 = model.predict(test_title, test_body)
pred2 = loaded_model.predict(test_title, test_body)

assert pred1["predicted_tags"] == pred2["predicted_tags"], "Reloaded model prediction tags mismatch!"
assert pred1["top_confidence"] == pred2["top_confidence"], "Reloaded model confidence mismatch!"
print("Verification passed! Reloaded model produces identical predictions:")
print("Predicted tags:", pred2["predicted_tags"])
print("Top confidence:", pred2["top_confidence"])
print("Ranked scores:", pred2["ranked_scores"][:3])
