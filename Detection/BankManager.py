# Detection/BankManager.py (or same module as Bank)

import random
from Utils import release_memory
from typing import List, Tuple

import numpy as np
import torch

from sklearn.ensemble import RandomForestClassifier
import os
import pickle
from Detection.Bank import Bank  # adjust import path if needed
from Detection.Neurons import Neuron
from Detection.Signatures import Signature


class BankManager:
    """
    Manages up to `max_banks` signature Banks.
    - Performs detection by aggregating confidence from all banks.
    - Buffers high-confidence clean/adv activations.
    - When buffers reach thresholds, trains a new Bank and adds it.
    """

    def __init__(
        self,
        device: torch.device,
        n_used_individual_RFs: int,
        n_used_joint_RFs: int,
        alpha: float,
        max_banks: int = 4,
        buf_threshold: int = 500,
        replay_size: int = 1000,
        tau_clean: float = 0.2,
        tau_adv: float = 0.8,
    ):
        self.device = device

        # detection params (same semantics as your Bank.detect)
        self.n_used_individual_RFs = n_used_individual_RFs
        self.n_used_joint_RFs = n_used_joint_RFs
        self.alpha = alpha

        # continual-learning params
        self.max_banks = max_banks
        self.buf_threshold = buf_threshold
        self.replay_size = replay_size
        self.tau_clean = tau_clean
        self.tau_adv = tau_adv

        # list of Bank instances (newest at end)
        self.banks: List[Bank] = []

        # buffers store activation vectors (np.ndarray 1D)
        self.buffer_clean: List[np.ndarray] = []
        self.buffer_adv: List[np.ndarray] = []

        # replay memory, same format as buffer
        self.replay_clean: List[np.ndarray] = []
        self.replay_adv: List[np.ndarray] = []

        self._rng = random.Random(42)

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)

        # -----------------------------
        # 1) Save metadata
        # -----------------------------
        meta = {
            "n_used_individual_RFs": self.n_used_individual_RFs,
            "n_used_joint_RFs": self.n_used_joint_RFs,
            "alpha": self.alpha,
            "max_banks": self.max_banks,
            "buf_threshold": self.buf_threshold,
            "replay_size": self.replay_size,
            "tau_clean": self.tau_clean,
            "tau_adv": self.tau_adv,
            "num_banks": len(self.banks),
            "replay_clean": self.replay_clean,
            "replay_adv": self.replay_adv,
        }

        with open(os.path.join(path, "manager_meta.pkl"), "wb") as f:
            pickle.dump(meta, f)

        # -----------------------------
        # 2) Save each bank
        # -----------------------------
        for i, bank in enumerate(self.banks):
            bank_dir = os.path.join(path, f"bank_{i}")
            bank.save(bank_dir)

        print(f"Saved a bankManager to {path}")

    def load(self, path: str, device: torch.device) -> None:
        meta_path = os.path.join(path, "manager_meta.pkl")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing manager_meta.pkl in {path}")

        # -----------------------------
        # 1) Load metadata
        # -----------------------------
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)

        self.n_used_individual_RFs = meta["n_used_individual_RFs"]
        self.n_used_joint_RFs = meta["n_used_joint_RFs"]
        self.alpha = meta["alpha"]
        self.max_banks = meta["max_banks"]
        self.buf_threshold = meta["buf_threshold"]
        self.replay_size = meta["replay_size"]
        self.tau_clean = meta["tau_clean"]
        self.tau_adv = meta["tau_adv"]

        self.replay_clean = meta.get("replay_clean", [])
        self.replay_adv = meta.get("replay_adv", [])

        # -----------------------------
        # 2) Load banks (ORDER MATTERS)
        # -----------------------------
        self.banks = []
        num_banks = meta["num_banks"]

        for i in range(num_banks):
            bank_dir = os.path.join(path, f"bank_{i}")
            if not os.path.isdir(bank_dir):
                raise FileNotFoundError(f"Missing bank folder: {bank_dir}")

            bank = Bank(device=device)
            bank.load(bank_dir)
            self.banks.append(bank)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def add_initial_bank(self, bank: Bank) -> None:
        """
        Call this once after you have trained the base Bank for a class.
        """
        self.banks.append(bank)

    def _check_has_banks(self):
        if not self.banks:
            raise RuntimeError("BankManager has no banks. Call add_initial_bank().")

    # ------------------------------------------------------------------
    # Multi-bank confidence / detection
    # ------------------------------------------------------------------
    def confidence_scores(
        self,
        test_matrix: torch.Tensor,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Aggregate confidence from all active banks (uniform weighting).
        Returns (ind_conf, joint_conf, comb_conf) arrays of shape [B].
        """
        self._check_has_banks()

        test_np = test_matrix.cpu().numpy()
        n_samples = test_np.shape[0]
        K = len(self.banks)

        # how many RFs per bank (uniform)
        per_ind = max(1, self.n_used_individual_RFs // K)
        per_joint = max(0, self.n_used_joint_RFs // K)

        all_ind = []
        all_joint = []
        all_comb = []

        for bank in self.banks:
            ind, joint, comb = bank.confidence_scores(
                test_matrix=test_matrix,
                n_used_individual_RFs=per_ind,
                n_used_joint_RFs=per_joint,
                alpha=self.alpha,
            )
            all_ind.append(ind)
            all_joint.append(joint)
            all_comb.append(comb)

        # stacks: [K, B]
        ind_stack = np.stack(all_ind, axis=0)
        joint_stack = np.stack(all_joint, axis=0)
        comb_stack = np.stack(all_comb, axis=0)

        ind_mean = ind_stack.mean(axis=0)
        joint_mean = joint_stack.mean(axis=0)
        comb_mean = comb_stack.mean(axis=0)
        return ind_mean, joint_mean, comb_mean

    def detect(
        self,
        test_matrix: torch.Tensor,
        threshold: float = 0.5,
    ) -> List[int]:
        """
        Multi-bank detection based on combined confidence.
        Returns 0(clean)/1(adv) predictions.
        """
        _, _, comb_conf = self.confidence_scores(test_matrix)
        return (comb_conf >= threshold).astype(int).tolist()

    # ------------------------------------------------------------------
    # Continual step
    # ------------------------------------------------------------------
    def continual_step(
        self,
        *,
        test_matrix: torch.Tensor,  # [B, D]
        true_is_adv: np.ndarray,  # [B] ∈ {0,1}
        verbose: bool = True,
    ) -> None:
        """
        Conservative continual update:
        - anchor + latest bank agreement
        - confidence + correctness gating
        - streak-based buffering
        - balanced triggering
        """

        self._check_has_banks()

        test_np = test_matrix.cpu().numpy()
        true_is_adv = true_is_adv.astype(np.int32)

        # --------------------------------------------------
        # 1) Banks used for buffering (anchor + latest)
        # --------------------------------------------------
        if len(self.banks) == 1:
            banks_for_buffering = [self.banks[0]]
        else:
            banks_for_buffering = [self.banks[0], self.banks[-1]]

        # --------------------------------------------------
        # 2) Combined confidence from selected banks
        # --------------------------------------------------
        per_ind = max(1, self.n_used_individual_RFs // len(banks_for_buffering))
        per_joint = max(0, self.n_used_joint_RFs // len(banks_for_buffering))

        comb_list = []
        for bank in banks_for_buffering:
            _, _, comb = bank.confidence_scores(
                test_matrix=test_matrix,
                n_used_individual_RFs=per_ind,
                n_used_joint_RFs=per_joint,
                alpha=self.alpha,
            )
            comb_list.append(comb)

        comb_conf = np.mean(np.stack(comb_list, axis=0), axis=0)

        # --------------------------------------------------
        # 3) Predictions
        # --------------------------------------------------
        pred_is_adv = (comb_conf >= 0.5).astype(np.int32)

        # --------------------------------------------------
        # 4) Correct + extreme-confidence masks
        # --------------------------------------------------
        mask_clean = (
            (true_is_adv == 0) & (pred_is_adv == 0) & (comb_conf <= self.tau_clean)
        )

        mask_adv = (true_is_adv == 1) & (pred_is_adv == 1) & (comb_conf >= self.tau_adv)

        # --------------------------------------------------
        # 5) Confidence streak gating
        # --------------------------------------------------
        if not hasattr(self, "_clean_streak"):
            self._clean_streak = 0
        if not hasattr(self, "_adv_streak"):
            self._adv_streak = 0

        self._clean_streak = self._clean_streak + 1 if mask_clean.any() else 0
        self._adv_streak = self._adv_streak + 1 if mask_adv.any() else 0

        # --------------------------------------------------
        # 6) Buffer only after streak >= 3
        # --------------------------------------------------
        n_added_clean = 0
        n_added_adv = 0

        if self._clean_streak >= 3 and mask_clean.any():
            clean_vecs = test_np[mask_clean]
            self.buffer_clean.extend(clean_vecs.copy())
            n_added_clean = len(clean_vecs)

        if self._adv_streak >= 3 and mask_adv.any():
            adv_vecs = test_np[mask_adv]
            self.buffer_adv.extend(adv_vecs.copy())
            n_added_adv = len(adv_vecs)

        if verbose and (n_added_clean > 0 or n_added_adv > 0):
            print(
                f"[BankManager] Buffered (correct + confident) | "
                f"clean +{n_added_clean}, adv +{n_added_adv} | "
                f"tot clean={len(self.buffer_clean)}, adv={len(self.buffer_adv)}"
            )

        # --------------------------------------------------
        # 7) Trigger new bank training
        # --------------------------------------------------
        if (
            len(self.buffer_clean) >= self.buf_threshold
            and len(self.buffer_adv) >= self.buf_threshold
        ):
            if verbose:
                print(
                    f"[BankManager] Triggering new bank training | "
                    f"clean={len(self.buffer_clean)}, adv={len(self.buffer_adv)}"
                )

            max_bank_is_reached = self._train_new_bank_from_buffers(verbose=verbose)

            self._clean_streak = 0
            self._adv_streak = 0

        # --------------------------------------------------
        # 8) Housekeeping
        # --------------------------------------------------
        release_memory()
        return max_bank_is_reached

    # ------------------------------------------------------------------
    # Internal: training new bank
    # ------------------------------------------------------------------
    def _train_new_bank_from_buffers(self, verbose: bool = False) -> bool:
        """
        Uses:
          - first `buf_threshold` clean activations
          - first `buf_threshold` adv activations
          - plus replay (if available)
        to train a new Bank with:
          - same FP count as most recent bank
          - same FP size as most recent bank
        """

        # --- 1) select buffer subset
        k = self.buf_threshold

        clean_buf = self.buffer_clean[:k]
        adv_buf = self.buffer_adv[:k]

        # remove them from buffers
        del self.buffer_clean[:k]
        del self.buffer_adv[:k]

        # --- 2) include replay
        # sample up to min(100, len(replay))
        def sample_replay(rep_list: List[np.ndarray], max_n: int) -> List[np.ndarray]:
            if not rep_list:
                return []
            n = min(max_n, len(rep_list))
            return self._rng.sample(rep_list, n)

        clean_rep = sample_replay(self.replay_clean, 100)
        adv_rep = sample_replay(self.replay_adv, 100)

        clean_all = clean_buf + clean_rep
        adv_all = adv_buf + adv_rep

        clean_np = np.stack(clean_all, axis=0).astype(np.float32)
        adv_np = np.stack(adv_all, axis=0).astype(np.float32)

        # --- 3) determine FP size and count from latest bank
        base_bank = self.banks[-1]
        if not base_bank.signatures:
            raise RuntimeError("Base bank has no signatures; cannot clone settings.")

        fp_size = len(base_bank.signatures[0].indices)
        num_sigs = len(base_bank.signatures)

        D = clean_np.shape[1]

        if verbose:
            print(
                f"[BankManager] Training new bank: num_sigs={num_sigs}, "
                f"fp_size={fp_size}, D={D}, clean={clean_np.shape[0]}, adv={adv_np.shape[0]}"
            )

        # --- 4) build new Bank using simple random neuron subsets
        new_bank = Bank(device=self.device)

        new_bank.signatures = []
        new_bank.fp_indices = []

        # individual RFs
        for _ in range(num_sigs):
            idxs = np.random.choice(D, size=fp_size, replace=False)
            idxs_list = idxs.tolist()
            new_bank.fp_indices.append(idxs_list)

            clean_fp = clean_np[:, idxs]
            adv_fp = adv_np[:, idxs]
            X = np.vstack([clean_fp, adv_fp])
            y = np.concatenate(
                [
                    np.zeros(clean_fp.shape[0], dtype=np.int32),
                    np.ones(adv_fp.shape[0], dtype=np.int32),
                ]
            )

            rf = RandomForestClassifier(
                n_estimators=150,
                n_jobs=-1,
                max_depth=random.choice([8, 10, 12]),
                max_features=random.choice(["sqrt", "log2", 0.3, 0.5]),
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=self._rng.randint(0, 10_000),
            )
            rf.fit(X, y)

            neurons = [Neuron("multi-layer") for _ in idxs_list]
            fp = Signature(neurons, indices=idxs_list)
            fp.classifier = rf
            new_bank.signatures.append(fp)

        # init bookkeeping fields expected by Bank.detect / train
        n_ind = len(new_bank.signatures)
        new_bank.ind_refit_counts = [0] * n_ind
        new_bank._ind_worst_count = [0] * n_ind
        new_bank._ind_worst_streak = [0] * n_ind
        new_bank._ind_removed = [False] * n_ind
        new_bank._ind_initial = n_ind

        # joint RFs: reuse helper from Bank
        clean_t = torch.from_numpy(clean_np)
        adv_t = torch.from_numpy(adv_np)
        new_bank.joint_classifiers = []
        new_bank.joint_fp_id_groups = []
        new_bank._ratio_eps = getattr(base_bank, "_ratio_eps", 1e-6)
        new_bank.num_joint_models = base_bank.num_joint_models
        new_bank.joint_group_size = base_bank.joint_group_size
        new_bank.joint_infer_ensemble = base_bank.joint_infer_ensemble

        new_bank._train_joint_rfs_from_global_pool(clean_t, adv_t)

        n_joint = len(new_bank.joint_classifiers)
        new_bank.joint_refit_counts = [0] * n_joint
        new_bank._joint_worst_count = [0] * n_joint
        new_bank._joint_worst_streak = [0] * n_joint
        new_bank._joint_removed = [False] * n_joint
        new_bank._joint_initial = n_joint

        # --- 5) insert new bank & enforce max_banks
        self.banks.append(new_bank)

        # if more than max_banks, drop SECOND bank (index 1), not bank[0]
        if len(self.banks) > self.max_banks:
            # Protect the initial bank at index 0
            self.banks.pop(1)
            if verbose:
                print(
                    f"[BankManager] Dropped oldest *non-initial* bank to keep max_banks={self.max_banks}.",
                    "Preserved initial bank.",
                )
        if len(self.banks) == self.max_banks:
            return True

        # --- 6) update replay memory
        # keep only activations we actually used for this bank (clean_buf + adv_buf)
        self.replay_clean.extend(clean_buf)
        self.replay_adv.extend(adv_buf)

        # cap replay size
        if len(self.replay_clean) > self.replay_size:
            self.replay_clean = self.replay_clean[-self.replay_size :]
        if len(self.replay_adv) > self.replay_size:
            self.replay_adv = self.replay_adv[-self.replay_size :]

        if verbose:
            print(
                f"[BankManager] New bank added. "
                f"Total banks={len(self.banks)}, "
                f"replay_clean={len(self.replay_clean)}, replay_adv={len(self.replay_adv)}"
            )

        return False
