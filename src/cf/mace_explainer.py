# usage:
#   python -m src.cf.mace_surrogate.train_surrogate --dataset german_credit (required, run once per dataset)
#   python -m src.cf.mace_explainer --dataset german_credit --n-tests 15 --timeout-ms 180000

#   python -m src.cf.mace_surrogate.train_surrogate --dataset gmsc
#   python -m src.cf.mace_explainer --dataset gmsc --n-tests 15 --timeout-ms 180000

#   python -m src.cf.mace_surrogate.train_surrogate --dataset lending_club
#   python -m src.cf.mace_explainer --dataset lending_club --n-tests 5 --timeout-ms 60000

"""
MACE-style SAT/SMT counterfactual baseline (Karimi et al., 2019).
Implemented from scratch with z3-solver, exactly matching the EmbedMLP + CreditPreprocessor architecture.

Because the original network (hidden_h1=128...) is too large for Z3 to solve exactly in reasonable time,
the SMT is solved on a smaller SURROGATE (which distills the boundary of the original model; see
src/cf/mace_surrogate/train_surrogate.py). Every generated CF is re-VERIFIED with
the original model (teacher) before being counted in the success rate; this is the reported figure.
"""

from __future__ import annotations
import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import z3

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.embed_mlp import EmbedMLP
from src.models.model_wrapper import EmbedMLPWrapper
from src.data_processing.preprocess import CreditPreprocessor
from src.cf.metric_evaluator import CFEvaluator
from src.cf.kd_moce.lof import PlausibilityLOF
from src.data_processing.utils import load_data, split_data, get_target_col

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


# =========================================================================== #
# 1. EXTRACT WEIGHTS FROM EmbedMLP
# =========================================================================== #
@dataclass
class LinearBlock:
    W: np.ndarray
    b: np.ndarray
    bn: dict | None = None
    relu: bool = False

@dataclass
class ExtractedWeights:
    embeddings: list[np.ndarray] = field(default_factory=list)
    blocks: list[LinearBlock] = field(default_factory=list)

def extract_weights(model: nn.Module) -> ExtractedWeights:
    embeddings = [e.weight.detach().cpu().numpy() for e in model.embeddings]

    blocks: list[LinearBlock] = []
    pending: LinearBlock | None = None
    for m in model.mlp:
        if isinstance(m, nn.Linear):
            if pending is not None:
                blocks.append(pending)
            pending = LinearBlock(
                W=m.weight.detach().cpu().numpy(),
                b=m.bias.detach().cpu().numpy(),
            )
        elif isinstance(m, nn.BatchNorm1d):
            assert pending is not None
            pending.bn = {
                "gamma": m.weight.detach().cpu().numpy(),
                "beta": m.bias.detach().cpu().numpy(),
                "mean": m.running_mean.detach().cpu().numpy(),
                "var": m.running_var.detach().cpu().numpy(),
                "eps": float(m.eps),
            }
        elif isinstance(m, nn.ReLU):
            assert pending is not None
            pending.relu = True
    if pending is not None:
        blocks.append(pending)

    if not blocks:
        raise RuntimeError("No Linear block could be extracted from model.mlp; check the architecture.")
    return ExtractedWeights(embeddings=embeddings, blocks=blocks)


# =========================================================================== #
# 2. SMT ENCODER (MACE ENCODER)
# =========================================================================== #
class MACEEncoder:
    def __init__(
        self,
        weights: ExtractedWeights,
        num_features: list[str],
        cat_features: list[str],
        cat_dims: list[int],
        num_bounds: dict[str, tuple[float, float]],
        decision_threshold: float,
        causal_rules: list[dict],
        immutable: list[str],
    ):
        self.w = weights
        self.num_features = num_features
        self.cat_features = cat_features
        self.cat_dims = dict(zip(cat_features, cat_dims))
        self.num_bounds = num_bounds

        p = np.clip(decision_threshold, 1e-7, 1 - 1e-7)
        self.logit_threshold = math.log(p / (1 - p))

        self.rule_map = {r["feature"]: r["type"] for r in causal_rules}
        self.immutable_fallback = set(immutable)

    def _forward_logit(self, x_vec: list[z3.ArithRef]) -> z3.ArithRef:
        h = x_vec
        for block in self.w.blocks:
            out_dim, in_dim = block.W.shape
            assert in_dim == len(h), f"Expect input dim {in_dim}, got {len(h)}"
            new_h = []
            for o in range(out_dim):
                y = z3.RealVal(float(block.b[o]))
                for i in range(in_dim):
                    wi = float(block.W[o, i])
                    if wi != 0.0:
                        y = y + z3.RealVal(wi) * h[i]
                if block.bn is not None:
                    gamma, beta = float(block.bn["gamma"][o]), float(block.bn["beta"][o])
                    mean, var, eps = float(block.bn["mean"][o]), float(block.bn["var"][o]), block.bn["eps"]
                    scale = gamma / math.sqrt(var + eps)
                    y = z3.RealVal(scale) * (y - z3.RealVal(mean)) + z3.RealVal(beta)
                if block.relu:
                    y = z3.If(y > 0, y, z3.RealVal(0))
                new_h.append(y)
            h = new_h
        assert len(h) == 1, "The final layer must be a single logit (binary classification)."
        return h[0]

    def _feature_constraint(self, opt: z3.Optimize, f: str, v: z3.ArithRef, orig_val):
        rule = self.rule_map.get(f)
        if rule == "==":
            opt.add(v == orig_val)
        elif rule == "<=":
            opt.add(v <= orig_val)
        elif rule == ">=":
            opt.add(v >= orig_val)
        elif rule is None and f in self.immutable_fallback:
            opt.add(v == orig_val)

    def build(self, x_orig: dict[str, float]):
        opt = z3.Optimize()
        num_vars: dict[str, z3.ArithRef] = {}
        cat_vars: dict[str, z3.ArithRef] = {}
        dist_terms = []

        for f in self.num_features:
            v = z3.Real(f"num_{f}")
            lo, hi = self.num_bounds[f]
            opt.add(v >= lo, v <= hi)
            orig_val = float(x_orig[f])
            self._feature_constraint(opt, f, v, orig_val)

            d = z3.Real(f"absdiff_{f}")
            opt.add(d >= v - orig_val, d >= orig_val - v)
            dist_terms.append(d)
            num_vars[f] = v

        emb_out_vecs: list[list[z3.ArithRef]] = []
        for j, f in enumerate(self.cat_features):
            k = self.cat_dims[f]
            c = z3.Int(f"cat_{f}")
            opt.add(c >= 0, c < k)
            orig_idx = int(round(x_orig[f]))
            self._feature_constraint(opt, f, c, orig_idx)

            changed = z3.If(c == orig_idx, z3.RealVal(0), z3.RealVal(1))
            dist_terms.append(changed)
            cat_vars[f] = c

            emb_table = self.w.embeddings[j]
            emb_dim = emb_table.shape[1]
            vec = []
            for d in range(emb_dim):
                expr = z3.RealVal(float(emb_table[k - 1, d]))
                for cat_idx in range(k - 2, -1, -1):
                    expr = z3.If(c == cat_idx, z3.RealVal(float(emb_table[cat_idx, d])), expr)
                vec.append(expr)
            emb_out_vecs.append(vec)

        input_vec: list[z3.ArithRef] = [num_vars[f] for f in self.num_features]
        for vec in emb_out_vecs:
            input_vec.extend(vec)

        logit = self._forward_logit(input_vec)
        opt.add(logit >= self.logit_threshold)

        distance_expr = z3.Sum(dist_terms) if dist_terms else z3.RealVal(0)
        return opt, num_vars, cat_vars, distance_expr


# =========================================================================== #
# 3. MACE GENERATOR
# =========================================================================== #
class MACEGenerator:
    def __init__(
        self,
        model_wrapper,
        df_train_raw: pd.DataFrame,
        target_col: str,
        decision_threshold: float = 0.5,
    ):
        self.wrapper = model_wrapper
        self.model = model_wrapper.model
        self.preprocessor = model_wrapper.preprocessor
        self.metadata = self.preprocessor.get_metadata()
        self.target_col = target_col
        self.decision_threshold = decision_threshold

        self.model.eval()
        self.weights = extract_weights(self.model)

        num_feats = self.metadata["num_features"]
        cat_feats = self.metadata["cat_features"]
        cat_dims = self.metadata["cat_dims"]

        X_train_feat = df_train_raw[num_feats + cat_feats]
        X_train_transformed = self.preprocessor.transform(X_train_feat)
        n_num = len(num_feats)
        self.num_bounds = {
            f: (float(X_train_transformed[:, i].min()), float(X_train_transformed[:, i].max()))
            for i, f in enumerate(num_feats)
        }

        self.encoder = MACEEncoder(
            weights=self.weights,
            num_features=num_feats,
            cat_features=cat_feats,
            cat_dims=cat_dims,
            num_bounds=self.num_bounds,
            decision_threshold=decision_threshold,
            causal_rules=self.metadata.get("causal_rules", []),
            immutable=self.metadata.get("immutable", []),
        )
        self.num_feats = num_feats
        self.cat_feats = cat_feats
        self.n_num = n_num

    def generate(
        self,
        x_req: pd.Series,
        num_cf: int = 3,
        timeout_ms: int = 60_000,
        refine_rounds: int = 5,
        shrink_factor: float = 0.7,
    ) -> pd.DataFrame:
        """
        Generate CFs in the spirit of the original MACE: progressively shrink the distance via MULTIPLE
        check() calls with a decreasing constraint distance <= D (instead of using Optimize.minimize
        of Z3, which can consume the entire time budget in a SINGLE call without
        any control). The time budget of each round is split evenly, and the total time per
        CF is at most ~ timeout_ms (accumulated across refine rounds).
        """
        x_row_df = x_req.to_frame().T[self.num_feats + self.cat_feats]
        x_transformed = self.preprocessor.transform(x_row_df)[0]

        x_orig = {}
        for i, f in enumerate(self.num_feats):
            x_orig[f] = float(x_transformed[i])
        for j, f in enumerate(self.cat_feats):
            x_orig[f] = int(round(x_transformed[self.n_num + j]))

        opt, num_vars, cat_vars, distance_expr = self.encoder.build(x_orig)

        def _eval_num(m, expr):
            v = m.eval(expr, model_completion=True)
            if z3.is_rational_value(v):
                return float(v.as_fraction())
            return float(v.as_decimal(10).replace('?', ''))

        raw_rows = []
        for cf_idx in range(num_cf):
            # --- Initial round: granted the ENTIRE timeout_ms if needed (this is the hardest step
            # - proving that a solution EXISTS - should not be cut short beforehand) ---
            t0 = time.time()
            opt.push()
            opt.set("timeout", timeout_ms)
            status = opt.check()
            elapsed_ms = int((time.time() - t0) * 1000)
            budget_left_ms = max(0, timeout_ms - elapsed_ms)

            if status != z3.sat:
                print(f"    [debug] CF#{cf_idx+1} initial round: z3 status = {status} "
                      f"(used {elapsed_ms}ms/{timeout_ms}ms)")
                opt.pop()
                break

            m = opt.model()
            best_sol = {f: _eval_num(m, num_vars[f]) for f in self.num_feats}
            best_sol.update({f: int(m.eval(cat_vars[f], model_completion=True).as_long()) for f in self.cat_feats})
            best_dist = _eval_num(m, distance_expr)
            opt.pop()
            print(f"    [debug] CF#{cf_idx+1} initial round: sat after {elapsed_ms}ms, "
                  f"distance={best_dist:.4f}, {budget_left_ms}ms left for refine")

            # --- Refine: use ONLY the remaining budget, divided dynamically among the remaining rounds ---
            current_bound = best_dist
            rounds_left = refine_rounds
            while rounds_left > 0 and budget_left_ms >= 2000:
                round_timeout = max(1000, budget_left_ms // rounds_left)
                target_bound = current_bound * shrink_factor
                tr = time.time()
                opt.push()
                opt.add(distance_expr <= target_bound)
                opt.set("timeout", round_timeout)
                status_r = opt.check()
                elapsed_r = int((time.time() - tr) * 1000)
                budget_left_ms = max(0, budget_left_ms - elapsed_r)
                rounds_left -= 1

                if status_r == z3.sat:
                    m_r = opt.model()
                    best_sol = {f: _eval_num(m_r, num_vars[f]) for f in self.num_feats}
                    best_sol.update({f: int(m_r.eval(cat_vars[f], model_completion=True).as_long()) for f in self.cat_feats})
                    best_dist = _eval_num(m_r, distance_expr)
                    current_bound = best_dist
                    opt.pop()
                    print(f"    [debug] CF#{cf_idx+1} refine: improved distance={best_dist:.4f} "
                          f"(used {elapsed_r}ms, {budget_left_ms}ms left)")
                else:
                    opt.pop()
                    print(f"    [debug] CF#{cf_idx+1} refine: status={status_r}, stopping, "
                          f"keeping solution with distance={best_dist:.4f}")
                    break

            # --- Finalize the best solution found for this CF ---
            row_transformed = np.zeros(self.n_num + len(self.cat_feats), dtype=np.float32)
            for i, f in enumerate(self.num_feats):
                row_transformed[i] = best_sol[f]
            for j, f in enumerate(self.cat_feats):
                row_transformed[self.n_num + j] = float(best_sol[f])
            raw_row = self.preprocessor.inverse_transform(row_transformed.reshape(1, -1))
            raw_rows.append(raw_row)

            # Permanent diversity cut for subsequent CF rounds
            diff_terms = [num_vars[f] != best_sol[f] for f in self.num_feats] + \
                         [cat_vars[f] != best_sol[f] for f in self.cat_feats]
            opt.add(z3.Or(diff_terms))

        if not raw_rows:
            return pd.DataFrame(columns=self.num_feats + self.cat_feats)
        return pd.concat(raw_rows, ignore_index=True)


# =========================================================================== #
# 4. LOAD ORIGINAL MODEL 
# =========================================================================== #
def _load_embed_model(dataset: str, device: torch.device) -> tuple[EmbedMLP, dict[str, Any], float]:
    cfg_path = OUTPUTS_DIR / dataset / "models" / "best_configs.json"
    model_path = OUTPUTS_DIR / dataset / "models" / "embed_mlp_best.pkl"
    eval_path = OUTPUTS_DIR / dataset / "models" / "eval_results.json"

    if not cfg_path.exists():
        raise FileNotFoundError(f"Best config not found at: {cfg_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"embed_mlp model not found at: {model_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        full_cfg = json.load(f)

    embed_mlp_cfg = full_cfg.get("embed_mlp", {})
    best_cfg = embed_mlp_cfg  # The actual JSON is flat: input_num_dim/cat_dims/hidden_h1... sit directly under "embed_mlp"

    decision_threshold = float(embed_mlp_cfg.get("best_threshold", 0.5) or 0.5)

    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_json = json.load(f)
        if "embed_mlp" in eval_json and "best_threshold" in eval_json["embed_mlp"]:
            decision_threshold = float(eval_json["embed_mlp"]["best_threshold"] or decision_threshold)

    model = EmbedMLP(
        input_num_dim=int(best_cfg["input_num_dim"]),
        cat_dims=list(best_cfg["cat_dims"]),
        emb_dims=best_cfg.get("emb_dims", None),
        hidden_dims=(int(best_cfg["hidden_h1"]), int(best_cfg["hidden_h2"])),
        dropout=float(best_cfg.get("dropout", 0.3)),
    )

    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(model_path, map_location=device)

    if isinstance(state, dict):
        model.load_state_dict(state)
    else:
        raise ValueError("embed_mlp_best.pkl is not a state_dict as expected.")

    model.to(device)
    model.eval()
    return model, best_cfg, decision_threshold


# =========================================================================== #
# 5. BENCHMARK RUNNER (uses the surrogate to solve SMT, re-verifies with the teacher)
# =========================================================================== #
def main():
    parser = argparse.ArgumentParser(description="Batch Evaluation for MACE (SAT/SMT) Baseline.")
    parser.add_argument("--dataset", type=str, default="german_credit", choices=["german_credit", "lending_club", "gmsc"])
    parser.add_argument("--n-tests", type=int, default=10)
    parser.add_argument("--timeout-ms", type=int, default=60_000)
    args = parser.parse_args()

    dataset_name = args.dataset
    target_col = get_target_col(dataset_name)

    print("=" * 70)
    print(f"Running MACE (SAT/SMT) Explainer Baseline on: {dataset_name.upper()}")
    print("=" * 70)

    print(f"\n[STEP 1] Loading {dataset_name} data...")
    df = load_data(dataset_name)
    print(f"✅ Loaded {len(df)} records, {len(df.columns)} features")

    print("\n[STEP 2] Splitting data...")
    X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(df=df, target_col=target_col)
    df_train_raw = pd.concat([X_train, y_train], axis=1)

    print("\n[STEP 3] Preprocessing with CreditPreprocessor...")
    preprocessor = CreditPreprocessor(dataset_name=dataset_name, model_type='embedding')
    preprocessor.fit(X_train=X_train)
    metadata = preprocessor.get_metadata()
    print(f"✅ Num features: {len(metadata['num_features'])}")
    print(f"✅ Cat features: {len(metadata['cat_features'])}")

    print("\n[STEP 4] Load the original model (teacher) + surrogate (used only for SMT)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher_model, best_cfg, decision_threshold = _load_embed_model(dataset_name, device)
    teacher_wrapper = EmbedMLPWrapper(model=teacher_model, preprocessor=preprocessor, device=device)

    surrogate_dir = OUTPUTS_DIR / dataset_name / "models" 
    surrogate_cfg_path = surrogate_dir / "mace_surrogate_config.json"
    if not surrogate_cfg_path.exists():
        raise FileNotFoundError(
            f"No surrogate found at {surrogate_cfg_path}. "
            f"Run first: python -m src.cf.mace_surrogate.train_surrogate --dataset {dataset_name}"
        )
    with open(surrogate_cfg_path, "r", encoding="utf-8") as f:
        surrogate_cfg = json.load(f)

    surrogate_model = EmbedMLP(
        input_num_dim=surrogate_cfg["input_num_dim"],
        cat_dims=surrogate_cfg["cat_dims"],
        emb_dims=surrogate_cfg["emb_dims"],
        hidden_dims=(surrogate_cfg["hidden_h1"], surrogate_cfg["hidden_h2"]),
        dropout=surrogate_cfg["dropout"],
    )
    surrogate_state = torch.load(surrogate_dir / "mace_surrogate.pkl", map_location=device, weights_only=True)
    surrogate_model.load_state_dict(surrogate_state)
    surrogate_model.to(device)
    surrogate_model.eval()
    surrogate_wrapper = EmbedMLPWrapper(model=surrogate_model, preprocessor=preprocessor, device=device)
    surrogate_threshold = surrogate_cfg["surrogate_threshold"]

    print(f"✅ Teacher threshold: {decision_threshold:.4f} | "
          f"Surrogate threshold: {surrogate_threshold:.4f} | "
          f"Fidelity (agreement with teacher): {surrogate_cfg['fidelity_agreement_with_teacher']*100:.2f}%")

    print("\n[STEP 5] Initialize MACE Generator (SMT solved on the SURROGATE)...")
    generator = MACEGenerator(
        model_wrapper=surrogate_wrapper,
        df_train_raw=df_train_raw,
        target_col=target_col,
        decision_threshold=surrogate_threshold,
    )

    print("\n[STEP 6] Initialize CF Evaluator...")
    X_train_scaled = preprocessor.transform(X_train)
    plausibility_module = PlausibilityLOF(n_neighbors=20)
    plausibility_module.fit(X_train_scaled)
    evaluator = CFEvaluator(
        preprocessor=preprocessor,
        plausibility_module=plausibility_module,
        df_train_raw=X_train
    )

    print("\n[STEP 7] BATCH EVALUATION (generate on the surrogate, re-verify on the teacher)...")
    valid_rejected_instances = []
    for count, (idx, row) in enumerate(X_test.iterrows()):
        actual_label = y_test.iloc[count]
        if int(actual_label) == 0:
            prob = teacher_wrapper.predict_proba(row.to_frame().T)[0]
            if prob < decision_threshold:
                valid_rejected_instances.append((row, prob))
        if len(valid_rejected_instances) == args.n_tests:
            break

    print(f"Found {len(valid_rejected_instances)} customers actually REJECTED (per teacher) to test.")

    all_metrics = []
    surrogate_success_count = 0
    verified_success_count = 0

    for i, (x_req, original_prob) in enumerate(valid_rejected_instances):
        print(f"\n--- Processing Profile #{i+1}/{len(valid_rejected_instances)} (Original prob - teacher: {original_prob:.4f}) ---")

        cf_results = generator.generate(x_req, num_cf=3, timeout_ms=args.timeout_ms)

        if cf_results is None or cf_results.empty:
            print(" [!] Failed: MACE (on the surrogate) found no CF (timeout or unsat).")
            continue

        surrogate_success_count += 1
        print(f" [*] Surrogate: found {len(cf_results)} CF(s). Re-verifying on the teacher...")

        verified_rows = []
        for _, cf_row in cf_results.iterrows():
            prob_teacher_cf = teacher_wrapper.predict_proba(cf_row.to_frame().T)[0]
            if prob_teacher_cf >= decision_threshold:
                verified_rows.append(cf_row)

        if not verified_rows:
            print(f"     ⚠️  0/{len(cf_results)} CF(s) flipped the label on the TEACHER "
                  f"(surrogate/teacher boundaries disagree in this region).")
            continue

        verified_success_count += 1
        verified_df = pd.DataFrame(verified_rows).reset_index(drop=True)
        print(f"     ✅ {len(verified_rows)}/{len(cf_results)} CF(s) verified successfully on the teacher.")

        metrics = evaluator.evaluate(x_original=x_req, cf_df=verified_df)
        all_metrics.append(metrics)

    print("\n" + "="*50)
    print(f" MACE BENCHMARK RESULTS ({dataset_name.upper()}) ")
    print("="*50)
    print(f"Total profiles tested: {len(valid_rejected_instances)}")
    print(f"Flipped on surrogate: {surrogate_success_count}/{len(valid_rejected_instances)} "
          f"({(surrogate_success_count/len(valid_rejected_instances))*100:.2f}%)")
    print(f"Flipped & VERIFIED on teacher (main reported figure): "
          f"{verified_success_count}/{len(valid_rejected_instances)} "
          f"({(verified_success_count/len(valid_rejected_instances))*100:.2f}%)")

    if all_metrics:
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
        for key, value in avg_metrics.items():
            if key == "Total CFs Found":
                print(f" * {key}: {value:.1f}")
            else:
                print(f" * {key}: {value:.4f}")
    else:
        print("No results to evaluate.")

if __name__ == "__main__":
    main()