import os
import random
import pickle
from itertools import combinations
from typing import List
import numpy as np
import torch
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from Detection.Neurons import Neuron
from Detection.Signatures import Signature
from Detection.ActivationExtractors import ActivationExtractor
from CustomDataset import MyCustomDataset


class Bank:
    """
    Static signature bank:
      - Individual RFs trained per Signature (subset of neurons).
      - Joint RFs trained on engineered pairwise features.

    This version contains:
      ✔ No continual-learning
      ✔ No refitting
      ✔ No FP removal
      ✔ No worst-RF tracking
    """

    def __init__(
        self,
        device: torch.device,
        num_joint_models=20,
        joint_group_size=20,
        joint_infer_ensemble=5,
        _ratio_eps=1e-6,
    ):
        # Core fields
        self.signatures: List[Signature] = []
        self.fp_indices: List[List[int]] = []
        self.device = device

        # Joint RF models
        self.joint_classifiers: List[RandomForestClassifier] = []
        self.joint_fp_id_groups: List[List[int]] = []
        self.num_joint_models = num_joint_models
        self.joint_group_size = joint_group_size
        self.joint_infer_ensemble = joint_infer_ensemble
        self._ratio_eps = _ratio_eps

        # MI cache used only for MI-based FP sampling
        self._mi_scores_full = None
        self._valid_neuron_indices = None

        # Simple seed for reproducibility
        self.seed = 42

    # ------------------------------------------------------------------
    # Static training API
    # ------------------------------------------------------------------

    def create_and_train_single_bank(
        self,
        model: torch.nn.Module,
        clean_train_set: MyCustomDataset,
        adv_train_set: MyCustomDataset,
        num_initial_sigs: int,
        num_sigs_per_iter: int,
        fp_size: int,
        target_class: int,
        batch_size: int,
        num_sampling_iters: int,
        n_last_layers: int,
        mi_file_path: str,
        device: torch.device,
    ) -> None:
        """
        Extract class-specific activations and train static bank.
        """
        extractor = ActivationExtractor(model, n_last_layers=n_last_layers)
        try:
            clean_train_acts = extractor.extract(
                clean_train_set,
                device=device,
                batch_size=batch_size,
                desc=f"[Bank] Extracting clean activations for class {target_class}...",
            )
            adv_train_acts = extractor.extract(
                adv_train_set,
                device=device,
                batch_size=batch_size,
                desc=f"[Bank] Extracting adversarial activations for class {target_class}...",
            )
        finally:
            extractor.remove_hooks()
            del extractor

        clean_cls_acts = torch.stack(clean_train_acts[target_class])
        adv_cls_acts = torch.stack(adv_train_acts[target_class])

        self.train(
            clean_activations=clean_cls_acts,
            adv_activations=adv_cls_acts,
            num_sampling_iters=num_sampling_iters,
            num_initial_sigs=num_initial_sigs,
            num_sigs_per_iter=num_sigs_per_iter,
            fp_size=fp_size,
            mi_file_path=mi_file_path,
            batch_size=num_initial_sigs,
        )

    def train(
        self,
        clean_activations: torch.Tensor,
        adv_activations: torch.Tensor,
        mi_file_path: str,
        num_sampling_iters: int = 10,
        num_initial_sigs: int = 100_000,
        num_sigs_per_iter: int = 20,
        fp_size: int = 50,
        batch_size: int = 100_000,
    ) -> None:
        """
        Train individual signatures using MI-based neuron selection,
        then train joint RFs.
        """

        # Load MI data
        with open(mi_file_path, "rb") as f:
            mi_data = pickle.load(f)
        mi_scores_file = np.asarray(mi_data["mi_scores"], dtype=np.float32)
        mi_neuron_ids = mi_data["neuron_ids"]

        clean_activations = clean_activations.to("cpu")
        adv_activations = adv_activations.to("cpu")

        D = clean_activations.shape[1]
        mi_scores_full = np.zeros(D, dtype=np.float32)

        # Build MI array aligned to neuron indices
        for nid, s in zip(mi_neuron_ids, mi_scores_file):
            try:
                idx = int(str(nid).split("_")[-1])
                if 0 <= idx < D:
                    mi_scores_full[idx] = float(s)
            except Exception:
                continue

        self._mi_scores_full = mi_scores_full
        self._valid_neuron_indices = np.arange(D, dtype=np.int64)

        # Train signatures
        for _ in tqdm(range(num_sampling_iters), desc="🔄 Training iterations"):
            candidates = []

            all_indices = np.random.choice(
                self._valid_neuron_indices,
                size=(num_initial_sigs, fp_size),
                replace=True,
            )
            num_batches = int(np.ceil(num_initial_sigs / batch_size))

            for batch_idx in range(num_batches):
                b0 = batch_idx * batch_size
                b1 = min((batch_idx + 1) * batch_size, num_initial_sigs)
                batch_indices = all_indices[b0:b1]

                batch_avg_mi = mi_scores_full[batch_indices].mean(axis=1)
                for avg_mi, idxs in zip(batch_avg_mi, batch_indices):
                    candidates.append((float(avg_mi), idxs))

            candidates.sort(key=lambda x: -x[0])
            selected = candidates[:num_sigs_per_iter]

            for _, indices in selected:
                idxs = indices.tolist()
                self.fp_indices.append(idxs)

                clean_fp_acts = clean_activations[:, idxs].numpy()
                adv_fp_acts = adv_activations[:, idxs].numpy()
                X = np.vstack([clean_fp_acts, adv_fp_acts])
                y = np.concatenate(
                    [
                        np.zeros(clean_fp_acts.shape[0], dtype=np.int32),
                        np.ones(adv_fp_acts.shape[0], dtype=np.int32),
                    ]
                )

                rf = RandomForestClassifier(
                    n_estimators=150,
                    n_jobs=-1,
                    max_depth=random.choice([8, 10, 12]),
                    max_features=random.choice(["sqrt", "log2", 0.3, 0.5]),
                    min_samples_leaf=4,
                    class_weight="balanced",
                    random_state=self.seed,
                )
                self.seed += 1
                rf.fit(X, y)

                neurons = [Neuron("multi-layer") for _ in idxs]
                fp = Signature(neurons, indices=idxs)
                fp.classifier = rf
                self.signatures.append(fp)

        # Train joint RFs
        self._train_joint_rfs_from_global_pool(clean_activations, adv_activations)

    # ------------------------------------------------------------------
    # Joint RF training
    # ------------------------------------------------------------------

    def _train_joint_rfs_from_global_pool(
        self,
        clean_activations: torch.Tensor,
        adv_activations: torch.Tensor,
    ) -> None:
        clean_np = clean_activations.numpy()
        adv_np = adv_activations.numpy()

        scores_clean = self._compute_all_fp_scores_matrix(clean_np)
        scores_adv = self._compute_all_fp_scores_matrix(adv_np)

        rng = random.Random(42)
        self.num_joint_models = 20

        for _ in range(self.num_joint_models):
            fp_id_list = rng.sample(
                range(len(self.signatures)), self.joint_group_size
            )

            Xc, Xa = self._build_pair_features_from_cache(
                scores_clean, scores_adv, fp_id_list
            )
            y = np.hstack([np.zeros(Xc.shape[0]), np.ones(Xa.shape[0])])
            X = np.vstack([Xc, Xa])

            rf = RandomForestClassifier(
                n_estimators=150,
                max_depth=random.choice([8, 10, 12]),
                min_samples_leaf=6,
                max_features=1,
                class_weight="balanced",
                random_state=self.seed,
                n_jobs=-1,
            )
            self.seed += 1
            rf.fit(X, y)

            self.joint_classifiers.append(rf)
            self.joint_fp_id_groups.append(fp_id_list)

        # ------------------------------------------------------------

    # 🔹 NEW: get exactly which FPs were used at inference
    # ------------------------------------------------------------
    def get_selected_fp_ids(
        self,
        n_used_individual_RFs: int,
        n_used_joint_RFs: int,
    ):
        """
        Return the exact signature indices that would be selected
        when randomize=False in confidence_scores().
        """
        rng = random.Random(0)

        active_ids = list(range(len(self.signatures)))
        n_pick = min(n_used_individual_RFs, len(active_ids))
        fp_ids = rng.sample(active_ids, n_pick)

        active_joint_ids = list(range(len(self.joint_classifiers)))
        k = min(n_used_joint_RFs, len(active_joint_ids))
        joint_ids = rng.sample(active_joint_ids, k)

        # Expand to actual neuron indices
        used_neurons = set()
        for fid in fp_ids:
            used_neurons.update(self.signatures[fid].indices)

        # Also include neurons used by joint RFs
        for j_id in joint_ids:
            for fid in self.joint_fp_id_groups[j_id]:
                used_neurons.update(self.signatures[fid].indices)

        return sorted(list(fp_ids)), sorted(list(used_neurons))

    # ------------------------------------------------------------------
    # Static Inference
    # ------------------------------------------------------------------

    def detect(
        self,
        test_matrix: torch.Tensor,
        n_used_individual_RFs: int,
        n_used_joint_RFs: int,
        alpha: float,
        threshold: float = 0.5,
    ) -> tuple[list[int], list[int], list[int]]:
        ind_conf, joint_conf, comb_conf = self.confidence_scores(
            test_matrix=test_matrix,
            n_used_individual_RFs=n_used_individual_RFs,
            n_used_joint_RFs=n_used_joint_RFs,
            alpha=alpha,
        )

        return (
            (ind_conf >= threshold).astype(int).tolist(),
            (joint_conf >= threshold).astype(int).tolist(),
            (comb_conf >= threshold).astype(int).tolist(),
        )

    def confidence_scores(
        self,
        test_matrix: torch.Tensor,
        n_used_individual_RFs: int,
        n_used_joint_RFs: int,
        alpha: float,
        randomize: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        test_np = test_matrix.cpu().numpy()
        n_samples = test_np.shape[0]

        rng = random.SystemRandom() if randomize else random.Random(0)

        # =========================================================
        # Individual RF voting
        # =========================================================

        active_ids = list(range(len(self.signatures)))
        n_total = len(active_ids)
        if n_total == 0:
            raise RuntimeError("Bank has no signatures.")

        n_pick = min(n_used_individual_RFs, n_total)

        # 🔹 RF selection (randomized or fixed)
        fp_ids = rng.sample(active_ids, n_pick)

        votes = np.zeros((n_samples, n_pick), dtype=np.float32)
        for j, fid in enumerate(fp_ids):
            fp = self.signatures[fid]
            probs = fp.classifier.predict_proba(test_np[:, fp.indices])[:, 1]
            votes[:, j] = (probs > 0.5).astype(np.float32)

        ind_conf = votes.mean(axis=1)

        # =========================================================
        # Joint RF voting
        # =========================================================

        joint_conf = np.zeros(n_samples, dtype=np.float32)
        active_joint_ids = list(range(len(self.joint_classifiers)))

        if active_joint_ids:
            k = min(n_used_joint_RFs, len(active_joint_ids))

            # 🔹 Joint RF selection (randomized or fixed)
            sel_ids = rng.sample(active_joint_ids, k)

            eps = self._ratio_eps

            for j_id in sel_ids:
                rf = self.joint_classifiers[j_id]
                fp_ids_joint = self.joint_fp_id_groups[j_id]

                if len(fp_ids_joint) < 2:
                    continue

                scores = np.stack(
                    [
                        self.signatures[fid].classifier.predict_proba(
                            test_np[:, self.signatures[fid].indices]
                        )[:, 1]
                        for fid in fp_ids_joint
                    ],
                    axis=1,
                )  # [B, n_fp]

                feats = []
                for a, b in combinations(range(scores.shape[1]), 2):
                    xi, xj = scores[:, a], scores[:, b]
                    feats.append(
                        np.stack(
                            [
                                xi,
                                xj,
                                xi + xj,
                                np.abs(xi - xj),
                                xi * xj,
                                np.minimum(xi, xj),
                                np.maximum(xi, xj),
                                xi / (xj + eps) + xj / (xi + eps),
                            ],
                            axis=1,
                        )
                    )

                if not feats:
                    continue

                pair_feats = np.concatenate(feats, axis=0)
                probs = rf.predict_proba(pair_feats)[:, 1]
                mean_scores = probs.reshape(len(feats), n_samples).mean(axis=0)
                joint_conf += mean_scores

            if len(sel_ids) > 0:
                joint_conf /= len(sel_ids)

        # =========================================================
        # Combined confidence
        # =========================================================

        comb_conf = alpha * joint_conf + (1.0 - alpha) * ind_conf
        return ind_conf, joint_conf, comb_conf

    # ------------------------------------------------------------------
    # Joint RF helpers
    # ------------------------------------------------------------------

    def _compute_all_fp_scores_matrix(self, activations_np: np.ndarray) -> np.ndarray:
        N, _ = activations_np.shape
        scores = np.zeros((N, len(self.signatures)), dtype=np.float32)

        for i, fp in enumerate(self.signatures):
            scores[:, i] = fp.classifier.predict_proba(activations_np[:, fp.indices])[
                :, 1
            ]

        return scores

    def _engineer_pair_features(self, xi: np.ndarray, xj: np.ndarray) -> np.ndarray:
        eps = self._ratio_eps
        return np.stack(
            [
                xi,
                xj,
                xi + xj,
                np.abs(xi - xj),
                xi * xj,
                np.minimum(xi, xj),
                np.maximum(xi, xj),
                xi / (xj + eps) + xj / (xi + eps),
            ],
            axis=1,
        ).astype(np.float32)

    def _build_pair_features_from_cache(
        self,
        scores_clean: np.ndarray,
        scores_adv: np.ndarray,
        fp_id_list: list[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        k = len(fp_id_list)
        pair_idx = list(combinations(range(k), 2))

        sub_c = scores_clean[:, fp_id_list]
        sub_a = scores_adv[:, fp_id_list]

        Xc, Xa = [], []
        for i, j in pair_idx:
            Xc.append(self._engineer_pair_features(sub_c[:, i], sub_c[:, j]))
            Xa.append(self._engineer_pair_features(sub_a[:, i], sub_a[:, j]))

        return np.vstack(Xc), np.vstack(Xa)

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Save signatures + joint RFs + metadata.
        """
        metadata = {
            "fp_indices": self.fp_indices,
            "seed": self.seed,
            "_valid_neuron_indices": self._valid_neuron_indices,
            "_mi_scores_full": self._mi_scores_full,
        }

        os.makedirs(path, exist_ok=True)

        # Save metadata
        with open(os.path.join(path, "fpbp_meta.pkl"), "wb") as f:
            pickle.dump(metadata, f)

        # Save signatures
        fps_dir = os.path.join(path, "fps")
        os.makedirs(fps_dir, exist_ok=True)
        for idx, fp in enumerate(self.signatures):
            fp_data = {"indices": fp.indices, "classifier": fp.classifier}
            with open(os.path.join(fps_dir, f"fp_{idx}.pkl"), "wb") as f_fp:
                pickle.dump(fp_data, f_fp)

        # Save joint RFs
        for j, (rf, fp_ids) in enumerate(
            zip(self.joint_classifiers, self.joint_fp_id_groups)
        ):
            with open(os.path.join(path, f"joint_rf_{j}.pkl"), "wb") as f:
                pickle.dump(rf, f)
            with open(os.path.join(path, f"joint_rf_fpids_{j}.pkl"), "wb") as f:
                pickle.dump(fp_ids, f)

    def load(self, path: str) -> None:
        meta_path = os.path.join(path, "fpbp_meta.pkl")
        if not os.path.exists(meta_path):
            print(f"⚠️ Metadata file not found at {meta_path}")
            return

        # Load metadata
        with open(meta_path, "rb") as f:
            metadata = pickle.load(f)
            self.fp_indices = metadata.get("fp_indices", [])
            self.seed = metadata.get("seed", 42)
            self._valid_neuron_indices = metadata.get("_valid_neuron_indices", None)
            self._mi_scores_full = metadata.get("_mi_scores_full", None)

        # Load signatures
        fps_dir = os.path.join(path, "fps")
        self.signatures = []
        for idx, indices in enumerate(self.fp_indices):
            fp_path = os.path.join(fps_dir, f"fp_{idx}.pkl")
            if not os.path.exists(fp_path):
                print(f"⚠️ Missing signature file: {fp_path}")
                continue
            with open(fp_path, "rb") as f_fp:
                fp_data = pickle.load(f_fp)
            fp = Signature(neurons=[], indices=fp_data["indices"])
            fp.classifier = fp_data["classifier"]
            self.signatures.append(fp)

        # Load joint RFs
        self.joint_classifiers = []
        self.joint_fp_id_groups = []
        j = 0
        while True:
            rf_path = os.path.join(path, f"joint_rf_{j}.pkl")
            fpids_path = os.path.join(path, f"joint_rf_fpids_{j}.pkl")
            if os.path.exists(rf_path) and os.path.exists(fpids_path):
                with open(rf_path, "rb") as f:
                    self.joint_classifiers.append(pickle.load(f))
                with open(fpids_path, "rb") as f:
                    self.joint_fp_id_groups.append(pickle.load(f))
                j += 1
                continue
            break

    # ------------------------------------------------------------------
    # Stats helpers
    # ------------------------------------------------------------------

    def count_unique_neurons(self) -> int:
        unique = set()
        for fp in self.signatures:
            if fp.indices is not None:
                unique.update(fp.indices)
        return len(unique)

    def count_all_neurons(self) -> int:
        return sum(fp.size() for fp in self.signatures)
