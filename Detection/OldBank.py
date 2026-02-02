from __future__ import annotations

import os
import math
import pickle
import random
from dataclasses import dataclass
from typing import List, Literal, Optional

import numpy as np
import torch
from tqdm import tqdm
from scipy.stats import ttest_ind

from Detection.Neurons import Neuron
from Detection.Signatures import Signature


DecisionRule = Literal["likelihood_ratio", "vote", "anomaly"]


# ------------------------------------------------------------
# Signature statistics (persisted)
# ------------------------------------------------------------


@dataclass
class _FPStats:
    indices: List[int]
    mu_clean: float
    std_clean: float
    mu_attack: float
    std_attack: float
    cohens_d: float
    p_value: float


# ------------------------------------------------------------
# PaperBank (strict author behavior)
# ------------------------------------------------------------


class PaperBank:
    """
    Single-shot Neural Signatures bank (author-faithful).

    Training:
      - Sample 100k signatures once
      - Filter by p-value & Cohen's d
      - Keep 25–300 signatures

    Inference:
      - Randomly sample 25 signatures
    """

    def __init__(
        self,
        device: torch.device,
        seed: int = 42,
        gaussian_std_eps: float = 1e-6,
    ) -> None:
        self.device = device
        self.gaussian_std_eps = gaussian_std_eps
        self._rng = np.random.default_rng(seed)
        self._py_rng = random.Random(seed)

        self.fp_stats: List[_FPStats] = []
        self.signatures: List[Signature] = []

    # ------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------

    @staticmethod
    def _cohens_d(
        mu_c: float,
        std_c: float,
        n_c: int,
        mu_a: float,
        std_a: float,
        n_a: int,
        eps: float,
    ) -> float:
        pooled_std = np.sqrt(
            ((n_c - 1) * std_c**2 + (n_a - 1) * std_a**2) / max(n_c + n_a - 2, 1)
        )
        pooled_std = max(pooled_std, eps)
        return abs(mu_c - mu_a) / pooled_std

    # ------------------------------------------------------------
    # Training (single shot)
    # ------------------------------------------------------------

    def train(
        self,
        clean_activations: torch.Tensor,  # [Nc, N]
        adv_activations: torch.Tensor,  # [Na, N]
        *,
        fp_size: int = 50,
        num_samples: int = 100_000,
        min_sigs: int = 25,
        max_sigs: int = 300,
        p_value_init: float = 0.01,
        effect_size_init: float = 0.1,
    ) -> None:

        clean_np = clean_activations.cpu().numpy().astype(np.float32)
        adv_np = adv_activations.cpu().numpy().astype(np.float32)

        n_c, N = clean_np.shape
        n_a, _ = adv_np.shape

        # --------------------------------------------------------
        # Sample signatures ONCE
        # --------------------------------------------------------
        candidates = np.array(
            [
                self._rng.choice(N, size=fp_size, replace=False)
                for _ in range(num_samples)
            ],
            dtype=np.int64,
        )

        stats = []

        for idxs in candidates:
            vals_c = clean_np[:, idxs].mean(axis=1)
            vals_a = adv_np[:, idxs].mean(axis=1)

            mu_c, std_c = vals_c.mean(), vals_c.std(ddof=1)
            mu_a, std_a = vals_a.mean(), vals_a.std(ddof=1)

            p_val = ttest_ind(vals_c, vals_a, equal_var=False)[1]
            d_val = self._cohens_d(
                mu_c,
                std_c,
                n_c,
                mu_a,
                std_a,
                n_a,
                self.gaussian_std_eps,
            )

            stats.append((idxs, mu_c, std_c, mu_a, std_a, d_val, p_val))

        # --------------------------------------------------------
        # Adaptive filtering (until ≥ min_sigs)
        # --------------------------------------------------------
        p_thr = p_value_init
        d_thr = effect_size_init

        while True:
            filtered = [s for s in stats if s[5] >= d_thr and s[6] < p_thr]

            if len(filtered) >= min_sigs or (p_thr >= 0.2 and d_thr <= 0.01):
                break

            # Relax thresholds slightly
            
            p_thr *= 1.25
            d_thr *= 0.85
            print('p_thr:', p_thr)
            print('d_thr:', d_thr)

        # --------------------------------------------------------
        # Keep top-K by effect size
        # --------------------------------------------------------
        filtered.sort(key=lambda x: -x[5])
        filtered = filtered[:max_sigs]

        # --------------------------------------------------------
        # Save bank
        # --------------------------------------------------------
        for idxs, mc, sc, ma, sa, d, p in filtered:
            self.fp_stats.append(
                _FPStats(
                    indices=idxs.tolist(),
                    mu_clean=mc,
                    std_clean=max(sc, self.gaussian_std_eps),
                    mu_attack=ma,
                    std_attack=max(sa, self.gaussian_std_eps),
                    cohens_d=d,
                    p_value=p,
                )
            )
            self.signatures.append(
                Signature(
                    [Neuron("multi-layer") for _ in idxs],
                    indices=idxs.tolist(),
                )
            )

    # ------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------

    def _sample_fp_ids(self, k: int = 25) -> List[int]:
        return self._py_rng.sample(
            range(len(self.fp_stats)),
            min(k, len(self.fp_stats)),
        )

    @staticmethod
    def _logpdf(x: np.ndarray, mu: float, std: float) -> np.ndarray:
        var = std**2
        return -0.5 * (np.log(2 * np.pi * var) + (x - mu) ** 2 / var)

    def scores(
        self,
        test_matrix: torch.Tensor,
        *,
        k_signatures: int = 25,
        rule: DecisionRule = "likelihood_ratio",
    ) -> np.ndarray:

        X = test_matrix.cpu().numpy().astype(np.float32)
        fp_ids = self._sample_fp_ids(k_signatures)
        B = X.shape[0]

        scores = np.zeros(B, dtype=np.float32)

        for fid in fp_ids:
            st = self.fp_stats[fid]
            vals = X[:, st.indices].mean(axis=1)

            if rule == "likelihood_ratio":
                scores += self._logpdf(vals, st.mu_clean, st.std_clean) - self._logpdf(
                    vals, st.mu_attack, st.std_attack
                )

            elif rule == "vote":
                dist_c = abs((vals - st.mu_clean) / st.std_clean)
                dist_a = abs((vals - st.mu_attack) / st.std_attack)
                scores += dist_c <= dist_a

            elif rule == "anomaly":
                scores += self._logpdf(vals, st.mu_clean, st.std_clean)

        return scores

    # ------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "nf_bank.pkl"), "wb") as f:
            pickle.dump(self.fp_stats, f)

    def load(self, path: str) -> None:
        with open(os.path.join(path, "nf_bank.pkl"), "rb") as f:
            self.fp_stats = pickle.load(f)

        self.signatures = [
            Signature(
                [Neuron("multi-layer") for _ in st.indices],
                indices=st.indices,
            )
            for st in self.fp_stats
        ]

    @staticmethod
    def _gaussian_logpdf(x: np.ndarray, mu: float, std: float) -> np.ndarray:
        var = std**2
        return -0.5 * (np.log(2.0 * np.pi * var) + ((x - mu) ** 2) / var)

    def detect(
        self,
        test_matrix: torch.Tensor,  # [B, N]
        *,
        k_signatures: int = 25,
    ) -> List[int]:
        """
        Paper-faithful detection using likelihood-ratio test.

        Returns:
            1 -> adversarial
            0 -> clean
        """

        X = test_matrix.detach().cpu().numpy().astype(np.float32)
        B = X.shape[0]

        # Randomly sample signatures
        fp_ids = self._sample_fp_ids(k_signatures)

        # Likelihood-ratio score
        score = np.zeros(B, dtype=np.float32)

        for fid in fp_ids:
            st = self.fp_stats[fid]

            fp_vals = X[:, st.indices].mean(axis=1)

            score += self._gaussian_logpdf(
                fp_vals, st.mu_clean, st.std_clean
            ) - self._gaussian_logpdf(fp_vals, st.mu_attack, st.std_attack)

        # Paper decision rule:
        # score <= 0  => adversarial
        return (score <= 0.0).astype(int).tolist()

    # ------------------------------------------------------------------
    # Stats helpers
    # ------------------------------------------------------------------

    def count_unique_neurons(self) -> int:
        unique = set()
        for fp in self.signatures:
            unique.update(fp.indices)
        return len(unique)

    def count_all_neurons(self) -> int:
        return sum(len(fp.indices) for fp in self.signatures)
