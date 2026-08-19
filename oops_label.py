"""Accidentally committed. Carries an obvious, findable defect so the reviewer comments on it."""


def truncate_label(text, width=20):
    # BUG: slices before checking, so a short label gets no ellipsis but a long one loses a char.
    out = text[:width]
    if len(text) > width:
        out = out[: width - 1] + "…"
    return out


def render(labels):
    # BUG: mutates the caller's list.
    for i in range(len(labels)):
        labels[i] = truncate_label(labels[i])
    return labels
