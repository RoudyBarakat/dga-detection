"""Turn a model's class probabilities into P(DGA), and into the class it gives each domain.

The metrics themselves (binary_metrics, recall_per_family) are in
src/models/metrics.py, shared by every model.
"""
import numpy as np


def p_dga_from_proba(proba, classes):
    """Collapse class probabilities to P(DGA) = 1 - P(legit).

    Works for both setups: binary (classes 'dga', 'legit') and family-first
    (classes 'legit' + one per DGA family).
    """
    return 1 - proba[:, list(classes).index("legit")]


def predicted_class(proba, classes, threshold=0.5):
    """The class given to each domain: 'legit' if P(DGA) < threshold, else its most
    probable DGA class ('dga' in the binary setup, a DGA family in the family-first one).

    The DGA/legitimate decision is the one every metric scores (P(DGA) >= threshold), so
    a domain called DGA always gets a DGA class here, even when 'legit' is its single
    most probable class: P(legit) 0.4 against 0.3 and 0.3 for two families is P(DGA) 0.6.
    """
    classes = np.asarray(classes)
    legit = list(classes).index("legit")
    best_dga = np.delete(classes, legit)[np.delete(proba, legit, axis=1).argmax(1)]
    return np.where(p_dga_from_proba(proba, classes) >= threshold, best_dga, "legit")
