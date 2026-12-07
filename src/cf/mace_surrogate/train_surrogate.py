"""
Train a much smaller EmbedMLP (surrogate) to DISTILL the exact decision boundary
of the original model, used solely for the SMT encoding in the MACE baseline.

Why this step is needed: SMT/Z3 (real-number theory, without a dedicated MILP big-M
encoding such as Marabou/Reluplex) does not scale to wide networks (128 neurons/layer) x many categorical
embeddings; it times out ("unknown") instead of finding a solution, even when one exists.

Strategy: train a small surrogate (e.g. hidden_dims=(16,8)) to re-learn the OUTPUT PROBABILITY
(soft label) of the original model on the train set (not the true labels) so that the boundary
of the surrogate follows the true boundary as closely as possible in the observed data region.

Usage:
    python -m src.cf.mace_surrogate.train_surrogate --dataset german_credit
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.embed_mlp import EmbedMLP
from src.models.model_wrapper import EmbedMLPWrapper
from src.data_processing.preprocess import CreditPreprocessor
from src.data_processing.utils import load_data, split_data, get_target_col
from src.cf.mace_explainer import _load_embed_model  # reuse the existing loader for the original model

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def split_transformed(X_arr: np.ndarray, n_num: int):
    x_num = X_arr[:, :n_num].astype(np.float32)
    x_cat = np.rint(X_arr[:, n_num:]).astype(np.int64)
    return x_num, x_cat


def find_best_threshold(probs: np.ndarray, teacher_labels: np.ndarray) -> float:
    """Choose the surrogate threshold that best matches the teacher's labels
    (true labels are not used, since the goal is to follow the BOUNDARY of the original model)."""
    best_t, best_agree = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        pred = (probs >= t).astype(int)
        agree = (pred == teacher_labels).mean()
        if agree > best_agree:
            best_agree, best_t = agree, t
    return float(best_t), float(best_agree)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="german_credit",
                         choices=["german_credit", "lending_club", "gmsc"])
    parser.add_argument("--hidden-h1", type=int, default=16)
    parser.add_argument("--hidden-h2", type=int, default=8)
    parser.add_argument("--max-emb-dim", type=int, default=3,
                         help="Maximum embedding dimension (reduces arithmetic complexity in Z3).")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    dataset_name = args.dataset
    target_col = get_target_col(dataset_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[1] Load data + preprocessor ({dataset_name})...")
    df = load_data(dataset_name)
    X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(df=df, target_col=target_col)
    preprocessor = CreditPreprocessor(dataset_name=dataset_name, model_type="embedding")
    preprocessor.fit(X_train=X_train)
    metadata = preprocessor.get_metadata()
    n_num = len(metadata["num_features"])
    cat_dims = metadata["cat_dims"]

    print("[2] Load the original model (teacher)...")
    teacher, best_cfg, decision_threshold_teacher = _load_embed_model(dataset_name, device)
    teacher_wrapper = EmbedMLPWrapper(model=teacher, preprocessor=preprocessor, device=device)

    print("[3] Generate soft labels (probabilities) from the teacher on the train + valid set...")
    teacher_probs_train = teacher_wrapper.predict_proba(X_train)
    teacher_probs_valid = teacher_wrapper.predict_proba(X_valid)
    teacher_labels_valid = (teacher_probs_valid >= decision_threshold_teacher).astype(int)

    X_train_t = preprocessor.transform(X_train)
    X_valid_t = preprocessor.transform(X_valid)
    x_num_train, x_cat_train = split_transformed(X_train_t, n_num)
    x_num_valid, x_cat_valid = split_transformed(X_valid_t, n_num)

    emb_dims = [min(args.max_emb_dim, max(2, (c + 1) // 2)) for c in cat_dims]
    print(f"[4] Initializing small surrogate: hidden=({args.hidden_h1},{args.hidden_h2}), emb_dims={emb_dims}")
    surrogate = EmbedMLP(
        input_num_dim=n_num,
        cat_dims=cat_dims,
        emb_dims=emb_dims,
        hidden_dims=(args.hidden_h1, args.hidden_h2),
        dropout=0.1,
    ).to(device)

    opt = torch.optim.Adam(surrogate.parameters(), lr=args.lr, weight_decay=1e-5)
    loss_fn = nn.BCELoss()

    t_num = torch.tensor(x_num_train, dtype=torch.float32).to(device)
    t_cat = torch.tensor(x_cat_train, dtype=torch.long).to(device)
    t_target = torch.tensor(teacher_probs_train, dtype=torch.float32).to(device).unsqueeze(1)

    v_num = torch.tensor(x_num_valid, dtype=torch.float32).to(device)
    v_cat = torch.tensor(x_cat_valid, dtype=torch.long).to(device)

    print("[5] Distillation training...")
    surrogate.train()
    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        pred = surrogate(t_num, t_cat)
        loss = loss_fn(pred, t_target)
        loss.backward()
        opt.step()

        if epoch % 20 == 0 or epoch == args.epochs:
            surrogate.eval()
            with torch.no_grad():
                v_pred = surrogate(v_num, v_cat).cpu().numpy().flatten()
            best_t, agree = find_best_threshold(v_pred, teacher_labels_valid)
            print(f"  epoch {epoch:4d}  train_loss={loss.item():.4f}  "
                  f"val_agreement_with_teacher={agree*100:.2f}%  best_threshold={best_t:.3f}")
            surrogate.train()

    surrogate.eval()
    with torch.no_grad():
        v_pred_final = surrogate(v_num, v_cat).cpu().numpy().flatten()
    final_threshold, final_agree = find_best_threshold(v_pred_final, teacher_labels_valid)

    print(f"\n[Final result] Fidelity (label agreement with teacher on validation): {final_agree*100:.2f}%")
    if final_agree < 0.90:
        print("  ⚠️ Fidelity below 90%: the surrogate does not yet follow the true boundary; consider increasing hidden_h1/h2 "
              "slightly (e.g. 24/12) or increasing epochs, then retry; this trades off boundary accuracy "
              "against SMT solving speed.")
    else:
        print("  ✅ Fidelity is good enough to use as the surrogate for the MACE baseline.")

    out_dir = OUTPUTS_DIR / dataset_name / "models" 
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(surrogate.state_dict(), out_dir / "mace_surrogate.pkl")
    with open(out_dir / "mace_surrogate_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "input_num_dim": n_num,
            "cat_dims": cat_dims,
            "emb_dims": emb_dims,
            "hidden_h1": args.hidden_h1,
            "hidden_h2": args.hidden_h2,
            "dropout": 0.1,
            "surrogate_threshold": final_threshold,
            "fidelity_agreement_with_teacher": final_agree,
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[Saved] {out_dir / 'mace_surrogate.pkl'}")
    print(f"[Saved] {out_dir / 'mace_surrogate_config.json'}")


if __name__ == "__main__":
    main()