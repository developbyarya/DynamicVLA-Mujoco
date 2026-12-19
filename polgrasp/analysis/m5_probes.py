"""Plan D M5: Linear probes on frozen vision encoder features (ACT ResNet18 & SmolVLA vision tokens).

Targets (split strictly by pose_seed):
  - mean_object_normal_cam (3-D unit vector, Ridge: cosine sim & R^2)
  - mean_object_depth_m (scalar, Ridge: R^2 & MAE)
  - material_class (3-class matte/metal/glass, LogisticRegression: acc & macro-F1)
  - object_position_xyz (3-D positive control, Ridge: R^2 & MAE)
  - expert_grasp_pose (7-D object pose / grasp target, Ridge: R^2 & MAE)
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

from pol_proxy import normals_from_depth

MATERIALS = ("matte", "metal", "glass")
MAT_TO_ID = {"matte": 0, "metal": 1, "glass": 2}


def compute_probe_targets_from_obs(obs: dict[str, Any]) -> dict[str, Any]:
    """Compute ground-truth M5 targets from one `PolSimEnv.get_pol_observation()` dict."""
    polar = obs["cameras"]["polar"]
    mask_mat = np.asarray(polar["mask_mat"], dtype=np.int32)
    obj_mask = (mask_mat >= 1) & (mask_mat <= 3)
    depth_clean = np.asarray(polar["depth_clean"], dtype=np.float64)
    intr = polar["intrinsics"]

    if np.any(obj_mask):
        n, _ = normals_from_depth(
            depth_clean,
            float(intr["fx"]),
            float(intr["fy"]),
            float(intr["cx"]),
            float(intr["cy"]),
        )
        mean_n = np.mean(n[obj_mask], axis=0)
        mean_n = mean_n / (np.linalg.norm(mean_n) + 1e-9)
        mean_d = float(np.mean(depth_clean[obj_mask]))
    else:
        mean_n = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        mean_d = 0.0

    obj_pose = np.asarray(obs["object_pose"], dtype=np.float64).reshape(7)
    mat_id = MAT_TO_ID[str(obs["material"])]
    return {
        "mean_object_normal_cam": mean_n.astype(np.float32),
        "mean_object_depth_m": np.float32(mean_d),
        "material_class": int(mat_id),
        "object_position_xyz": obj_pose[:3].astype(np.float32),
        "expert_grasp_pose": obj_pose.astype(np.float32),
    }


def extract_act_backbone_feature(
    policy: Any,
    img_hwc_u8: np.ndarray,
    device: Any,
    *,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> np.ndarray:
    """Extract global-average-pooled ResNet feature vector from a frozen ACT policy backbone."""
    import torch

    x = torch.from_numpy(np.asarray(img_hwc_u8)).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
    if mean is not None and std is not None:
        m_t = torch.as_tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        s_t = torch.as_tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1).clamp_min(1e-6)
        x = (x - m_t) / s_t

    backbone = policy.model.backbone if hasattr(policy, "model") and hasattr(policy.model, "backbone") else policy
    with torch.inference_mode():
        out = backbone(x)
        if isinstance(out, dict):
            feat = out.get("feature_map", next(iter(out.values())))
        elif isinstance(out, (tuple, list)):
            feat = out[0]
        else:
            feat = out
        if feat.ndim == 4:
            feat = feat.mean(dim=(2, 3))
        return feat.squeeze(0).detach().float().cpu().numpy()


def extract_smolvla_polar_feature(
    policy: Any,
    preprocessor: Any,
    vla_obs: dict[str, Any],
    device: Any,
) -> np.ndarray:
    """Extract mean-pooled frozen vision encoder tokens for the polar slot (`camera2`) in SmolVLA."""
    import torch
    from polgrasp.analysis.m1_runner import _to_smolvla_batch

    batch = preprocessor(_to_smolvla_batch(vla_obs, device))
    if hasattr(policy, "prepare_images"):
        imgs_list, _ = policy.prepare_images(batch)
        # camera2 is index 1 in [camera1, camera2, camera3]
        img = imgs_list[1] if len(imgs_list) > 1 else imgs_list[0]
    else:
        img = batch["observation.images.camera2"]
        if img.ndim == 3:
            img = img.unsqueeze(0)

    # Locate SmolVLM vision encoder cleanly across LeRobot 0.7.0 SmolVLA structure
    vlm_expert = getattr(policy, "model", policy)
    vlm_wrap = getattr(vlm_expert, "vlm_with_expert", vlm_expert)

    with torch.inference_mode():
        if hasattr(vlm_wrap, "embed_image"):
            # Cast to model dtype (bf16 on L4)
            target_dtype = next(policy.parameters()).dtype
            toks = vlm_wrap.embed_image(img.to(device=device, dtype=target_dtype))
        elif hasattr(vlm_wrap, "get_vlm_model"):
            vlm = vlm_wrap.get_vlm_model()
            target_dtype = next(vlm.parameters()).dtype
            vis = vlm.vision_model(pixel_values=img.to(device=device, dtype=target_dtype))
            toks = vis.last_hidden_state if hasattr(vis, "last_hidden_state") else vis[0]
        else:
            raise AttributeError("Cannot locate SmolVLA vision encoder (`embed_image` or `get_vlm_model`).")
        pooled = toks.mean(dim=1) if toks.ndim == 3 else toks
        return pooled.squeeze(0).detach().float().cpu().numpy()


def fit_and_evaluate_probes(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    targets_train: dict[str, np.ndarray],
    targets_val: dict[str, np.ndarray],
    targets_test: dict[str, np.ndarray],
    *,
    ridge_alphas: list[float] | None = None,
    logreg_Cs: list[float] | None = None,
    shuffle_labels: bool = False,
    shuffle_seed: int = 2026,
) -> dict[str, Any]:
    """Fit Ridge / LogisticRegression probes (hyperparams tuned strictly on val) and score on test."""
    alphas = ridge_alphas or [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    cs = logreg_Cs or [0.01, 0.1, 1.0, 10.0, 100.0]

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
    Xva = scaler.transform(np.asarray(X_val, dtype=np.float64))
    Xte = scaler.transform(np.asarray(X_test, dtype=np.float64))

    rng = np.random.default_rng(int(shuffle_seed))
    perm = rng.permutation(len(Xtr)) if shuffle_labels else None

    results: dict[str, Any] = {}

    # 1. Classification: material_class
    y_tr_cls = np.asarray(targets_train["material_class"], dtype=np.int64)
    if perm is not None:
        y_tr_cls = y_tr_cls[perm]
    y_va_cls = np.asarray(targets_val["material_class"], dtype=np.int64)
    y_te_cls = np.asarray(targets_test["material_class"], dtype=np.int64)

    best_c, best_va_f1 = cs[0], -1.0
    for c_val in cs:
        clf = LogisticRegression(C=float(c_val), max_iter=1000)
        clf.fit(Xtr, y_tr_cls)
        va_f1 = float(f1_score(y_va_cls, clf.predict(Xva), average="macro"))
        if va_f1 > best_va_f1:
            best_va_f1 = va_f1
            best_c = float(c_val)
    clf = LogisticRegression(C=best_c, max_iter=1000)
    clf.fit(Xtr, y_tr_cls)
    pred_cls = clf.predict(Xte)
    results["material_class"] = {
        "best_C": best_c,
        "val_macro_f1": round(best_va_f1, 4),
        "test_accuracy": round(float(accuracy_score(y_te_cls, pred_cls)), 4),
        "test_macro_f1": round(float(f1_score(y_te_cls, pred_cls, average="macro")), 4),
    }

    # 2. Regression targets
    reg_targets = [
        "mean_object_normal_cam",
        "mean_object_depth_m",
        "object_position_xyz",
        "expert_grasp_pose",
    ]
    for tname in reg_targets:
        y_tr = np.asarray(targets_train[tname], dtype=np.float64)
        if perm is not None:
            y_tr = y_tr[perm]
        y_va = np.asarray(targets_val[tname], dtype=np.float64)
        y_te = np.asarray(targets_test[tname], dtype=np.float64)

        best_a, best_va_r2 = alphas[0], -1e9
        for a_val in alphas:
            reg = Ridge(alpha=float(a_val))
            reg.fit(Xtr, y_tr)
            va_r2 = float(r2_score(y_va, reg.predict(Xva)))
            if va_r2 > best_va_r2:
                best_va_r2 = va_r2
                best_a = float(a_val)
        reg = Ridge(alpha=best_a)
        reg.fit(Xtr, y_tr)
        pred = reg.predict(Xte)
        entry: dict[str, Any] = {
            "best_alpha": best_a,
            "val_r2": round(best_va_r2, 4),
            "test_r2": round(float(r2_score(y_te, pred)), 4),
            "test_mae": round(float(mean_absolute_error(y_te, pred)), 5),
        }
        if tname == "mean_object_normal_cam":
            pred_u = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-9)
            true_u = y_te / (np.linalg.norm(y_te, axis=-1, keepdims=True) + 1e-9)
            cos_sim = np.sum(pred_u * true_u, axis=-1)
            entry["test_cosine_sim"] = round(float(np.mean(cos_sim)), 4)
        results[tname] = entry

    return results
