"""Metrics on the DGA/legitimate decision, shared by every model.

y_true is 1 for DGA and 0 for legitimate; p_dga is the predicted P(DGA).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def binary_metrics(y_true, p_dga, threshold=0.5):
    y_pred = (p_dga >= threshold).astype(int)
    auc = roc_auc_score(y_true, p_dga) if len(np.unique(p_dga)) > 1 else 0.5
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "dga_precision": precision_score(y_true, y_pred, zero_division=0),
        "dga_recall": recall_score(y_true, y_pred),
        "roc_auc": auc,
    }


def recall_per_family(families, y_true, y_pred):
    dga = y_true == 1
    hit = pd.Series(y_pred[dga] == 1, index=families.to_numpy()[dga])
    return hit.groupby(level=0).mean()


def confusion_counts(y_true, y_pred):
    """The four counts of the DGA/legitimate decision."""
    dga, called = np.asarray(y_true) == 1, np.asarray(y_pred) == 1
    return {"DGA caught (TP)": int((dga & called).sum()),
            "DGA missed (FN)": int((dga & ~called).sum()),
            "false alarms (FP)": int((~dga & called).sum()),
            "legitimate passed (TN)": int((~dga & ~called).sum())}


def _macro_f1(counts):
    """Macro-F1 from counts [..., TN, FP, FN, TP] (last axis) of the DGA/legitimate decision."""
    tn, fp, fn, tp = np.moveaxis(np.asarray(counts, dtype=float), -1, 0)
    return (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2


def macro_f1_difference(y_true, y_pred_a, y_pred_b, n_boot=10_000, seed=0):
    """Macro-F1 of b minus macro-F1 of a on the same domains, with a paired bootstrap.

    The domains are drawn again with replacement `n_boot` times, the same draw for both
    models, so the spread of the difference over the draws says how much it depends on
    which domains the evaluation set happens to hold. It does not include the variation
    from one training to another (another seed): that needs more trainings.
    Returns the difference, its standard deviation over the draws and its 95% interval.
    """
    y = np.asarray(y_true) == 1
    codes = [2 * y + (np.asarray(p) == 1) for p in (y_pred_a, y_pred_b)]   # 0 TN 1 FP 2 FN 3 TP
    cells = np.bincount(4 * codes[0] + codes[1], minlength=16)
    # Macro-F1 depends only on how many domains fall in each of the 16 cells (result
    # under a x result under b), so a draw of the domains is a multinomial draw of the cells.
    draws = np.random.default_rng(seed).multinomial(len(y), cells / len(y), size=n_boot)
    draws = draws.reshape(n_boot, 4, 4)                     # [draw, result under a, under b]
    diff = _macro_f1(draws.sum(1)) - _macro_f1(draws.sum(2))
    cells = cells.reshape(4, 4)
    return {"difference": _macro_f1(cells.sum(0)) - _macro_f1(cells.sum(1)),
            "std": diff.std(), "low": np.percentile(diff, 2.5),
            "high": np.percentile(diff, 97.5)}


def family_attribution(families, predicted):
    """How a family-first model attributes the DGA domains, per DGA family.

    families: the true family of each domain ('legit' for legitimate ones). predicted:
    the class given to each domain ('legit' or a DGA family, as predicted_class() in
    evaluate.py returns it). Returns one row per DGA family: its number of domains and
    the share of them given their own family, another DGA family, or called legitimate
    (missed); the three shares add up to 1. Sorted from the lowest own-family share.
    """
    families, predicted = np.asarray(families), np.asarray(predicted)
    dga = families != "legit"
    own, missed = predicted[dga] == families[dga], predicted[dga] == "legit"
    table = pd.DataFrame({"own_family": own, "other_family": ~own & ~missed, "missed": missed},
                         index=pd.Index(families[dga], name="family")).groupby(level=0).mean()
    table.insert(0, "n", pd.Series(families[dga]).value_counts())
    return table.sort_values("own_family")


def family_confusions(families, predicted, top=10):
    """The DGA families most often given another DGA family: one row per (family, given)
    pair, with the number of its domains given that family and their share of the
    family, most first."""
    families, predicted = np.asarray(families), np.asarray(predicted)
    wrong = (families != "legit") & (predicted != "legit") & (predicted != families)
    pairs = (pd.DataFrame({"family": families[wrong], "given": predicted[wrong]})
             .value_counts().rename("domains").reset_index())
    pairs["share_of_family"] = pairs["domains"] / pairs["family"].map(
        pd.Series(families).value_counts())
    return pairs.head(top)


def errors_by_group(groups, y_true, predictions):
    """Missed DGA domains (false negatives) and false alarms (false positives) per group.

    groups: one value per domain (e.g. a band of name length; a categorical keeps its
    order). predictions: {model name: its 0/1 predictions}. Returns one row per group,
    plus the total: the number of DGA and of legitimate domains, then for each model
    the DGA domains it misses, then for each model the legitimate domains it calls DGA.
    """
    groups = pd.Series(groups).reset_index(drop=True)
    dga = pd.Series(np.asarray(y_true) == 1)

    def count(mask):
        return mask.groupby(groups, observed=False, sort=True).sum()

    called = {name: pd.Series(np.asarray(y_pred) == 1) for name, y_pred in predictions.items()}
    table = pd.concat({
        "domains": pd.DataFrame({"DGA": count(dga), "legitimate": count(~dga)}),
        "missed DGA (FN)": pd.DataFrame({n: count(dga & ~c) for n, c in called.items()}),
        "false alarms (FP)": pd.DataFrame({n: count(~dga & c) for n, c in called.items()}),
    }, axis=1)
    table.loc["total"] = table.sum()
    return table
