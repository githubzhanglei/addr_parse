"""Remove nominated negative spans before the log-sum-exp reduction. Positive labels remain supervised."""
import torch

BIG = 1e12  # same constant as the original loss


def masked_multilabel_categorical_crossentropy(y_true, y_pred, ignore):
    """y_true, y_pred, ignore: tensors of the same shape (..., N). Returns per-row loss (...)."""
    ignore = ignore * (1 - y_true)                     # a positive is never ignored
    s = (1 - 2 * y_true) * y_pred                      # positives -> -s, negatives -> +s (original)
    neg_out = (y_true + ignore).clamp(max=1)           # positives + ignored: leave the negative partition
    pos_out = ((1 - y_true) + ignore).clamp(max=1)     # negatives + ignored: leave the positive partition
    zeros = torch.zeros_like(s[..., :1])
    neg_loss = torch.logsumexp(torch.cat([s - neg_out * BIG, zeros], dim=-1), dim=-1)
    pos_loss = torch.logsumexp(torch.cat([s - pos_out * BIG, zeros], dim=-1), dim=-1)
    return neg_loss + pos_loss


def masked_global_pointer_crossentropy(y_true, y_pred, ignore):
    """Same reduction as loss_fun.global_pointer_crossentropy: mean over (batch x type) blocks."""
    bh = y_pred.shape[0] * y_pred.shape[1]
    y_pred = torch.reshape(y_pred, (bh, -1))
    y_true = torch.reshape(y_true, (bh, -1))
    ignore = torch.reshape(ignore, (bh, -1))
    return torch.mean(masked_multilabel_categorical_crossentropy(y_true, y_pred, ignore))
