"""One validation-only ordering shared by epochs, tuning and model export."""

SELECTION_POLICY = "validation_mean_macro_f1_recall_then_recall_then_loss"


def selection_score(f1, recall=None):
    """Equal-weight validation F1/recall; legacy F1-only callers retain F1."""
    return float(f1) if recall is None else (float(f1) + float(recall)) / 2


def validation_key(f1, recall=None, loss=float("inf")):
    """Higher combined score wins; ties prefer recall, then lower loss.

    No test metric belongs in this key. Missing legacy recall is not invented.
    """
    return selection_score(f1, recall), float(recall) if recall is not None else -1., -float(loss)
