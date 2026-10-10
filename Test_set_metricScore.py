import pandas as pd
import numpy as np

# ------------------------
# LOAD FILES
# ------------------------
pred_df = pd.read_parquet(
    "/home/cse/Desktop/ayush/forecast-mae/submission/single_agent_2026-04-24-17-46.parquet"
)

gt_df = pd.read_parquet(
    "/home/cse/Desktop/ayush/forecast-mae/AV2-test-samples/av2_mf_focal_test_annotations.parquet"   # <-- change path
)

# Verify horizon
print("GT horizon:", len(gt_df.iloc[0]["gt_trajectory_x"]))

MISS_THRESH = 2.0   # verify AV2 threshold if needed


# ------------------------
# METRIC FUNCTIONS
# ------------------------
def ade(pred, gt):
    return np.mean(
        np.linalg.norm(pred - gt, axis=1)
    )

def fde(pred, gt):
    return np.linalg.norm(
        pred[-1] - gt[-1]
    )


# ------------------------
# BUILD GT LOOKUP
# ------------------------
gt_map = {}

for _, row in gt_df.iterrows():
    gt = np.stack(
        [
            np.array(row["gt_trajectory_x"]),
            np.array(row["gt_trajectory_y"])
        ],
        axis=1
    )

    gt_map[row["scenario_id"]] = gt


# ------------------------
# GROUP 6 MODES PER SCENARIO
# ------------------------
grouped = {}

for _, row in pred_df.iterrows():

    sid = row["scenario_id"]

    traj = np.stack(
        [
            np.array(row["predicted_trajectory_x"]),
            np.array(row["predicted_trajectory_y"])
        ],
        axis=1
    )

    p = row["probability"]

    if sid not in grouped:
        grouped[sid] = {
            "preds": [],
            "prob": []
        }

    grouped[sid]["preds"].append(traj)
    grouped[sid]["prob"].append(p)


# ------------------------
# EVALUATE
# ------------------------
ADE1=[]
FDE1=[]

ADE6=[]
FDE6=[]

MR=[]


for sid, vals in grouped.items():

    gt = gt_map[sid]

    preds = np.array(vals["preds"])   # [6,T,2]
    probs = np.array(vals["prob"])    # [6]

    # ---------------- TOP-1 ----------------
    k = np.argmax(probs)

    p1 = preds[k]

    ADE1.append(
        ade(p1, gt)
    )

    FDE1.append(
        fde(p1, gt)
    )


    # ---------------- BEST OF 6 ----------------
    ades = [ade(p,gt) for p in preds]
    fdes = [fde(p,gt) for p in preds]

    minade = min(ades)
    minfde = min(fdes)

    ADE6.append(minade)
    FDE6.append(minfde)

    MR.append(minfde > MISS_THRESH)


# ------------------------
# RESULTS
# ------------------------
print("\nTEST RESULTS")
print("---------------------------")
print("minADE1 :", np.mean(ADE1))
print("minFDE1 :", np.mean(FDE1))
print("minADE6 :", np.mean(ADE6))
print("minFDE6 :", np.mean(FDE6))
print("MR6     :", np.mean(MR))