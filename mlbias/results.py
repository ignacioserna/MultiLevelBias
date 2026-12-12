"""Result containers shared by the statistical detectors (Levels 2 and 3)."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PairTest:
    """Comparison of two groups.

    Attributes:
        group_a, group_b: names of the groups compared.
        statistic: KS statistic (SpaceBias) or Lambda = |1 - 2 theta|
            (ActivationBias).
        pvalue: p-value of the test.
        reject: whether the null hypothesis of equal distributions is rejected
            at the chosen significance level.
        extra: method-specific values (critical value, theta, favoured group).
    """

    group_a: str
    group_b: str
    statistic: float
    pvalue: float
    reject: bool
    extra: dict = field(default_factory=dict)


@dataclass
class BiasResult:
    """Outcome of a bias test on one model.

    Attributes:
        method: ``"SpaceBias"`` or ``"ActivationBias"``.
        indicator: largest pairwise statistic (Gamma or Lambda).
        threshold: decision threshold; the model is biased if
            ``indicator > threshold``.
        pairs: list of :class:`PairTest`.
        group_means: mean of the per-sample measure (``p_i`` or lambda) of
            every group.
        params: settings and per-sample values of the test.
    """

    method: str
    indicator: float
    threshold: float
    pairs: list
    group_means: dict
    params: dict = field(default_factory=dict)

    @property
    def biased(self):
        """``True`` when the indicator exceeds the threshold."""
        return bool(self.indicator > self.threshold)

    def __str__(self):
        symbol = "Gamma" if self.method == "SpaceBias" else "Lambda"
        verdict = "BIASED" if self.biased else "not biased"
        lines = [f"{self.method}: {symbol} = {self.indicator:.4f} "
                 f"(threshold {self.threshold}) -> {verdict}"]
        for p in self.pairs:
            flag = "  reject H0" if p.reject else ""
            lines.append(f"  {p.group_a:>16} vs {p.group_b:<16} statistic = {p.statistic:.4f}"
                         f"   p = {p.pvalue:.2e}{flag}")
        means = ", ".join(f"{g}: {m:.4f}" for g, m in self.group_means.items())
        lines.append(f"  group means -> {means}")
        return "\n".join(lines)


def group_values_and_names(groups, compare_groups=None, group_names=None):
    """Group values to compare and their display names.

    Args:
        groups: group of every sample.
        compare_groups: values to compare (default: all values present).
        group_names: list aligned with the values, or dict ``{value: name}``.
    """
    values = list(np.unique(groups)) if compare_groups is None else list(compare_groups)
    if group_names is None:
        names = [str(v) for v in values]
    elif isinstance(group_names, dict):
        names = [str(group_names[v]) for v in values]
    else:
        names = [str(group_names[i]) for i in range(len(values))]
    return values, names
