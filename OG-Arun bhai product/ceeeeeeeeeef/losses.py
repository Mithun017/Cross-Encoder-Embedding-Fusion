import torch
import torch.nn.functional as F


def cross_entropy_loss(logits, targets):
    """
    L_CE : Standard ASR loss
    """
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=-100
    )


def agreement_loss(logits, hint_priors, alpha=1.0):
    """
    L_agree : Align Whisper predictions with Deepgram confidence priors
    """
    probs = F.log_softmax(logits, dim=-1)
    return alpha * F.kl_div(probs, hint_priors, reduction="batchmean")


def time_alignment_loss(attn_weights, time_bias, beta=1.0):
    """
    L_time : Encourage temporal alignment (Gaussian prior)
    """
    return beta * F.mse_loss(attn_weights, time_bias)


def total_loss(logits, targets, hint_priors, attn_weights, time_bias,
               alpha=0.3, beta=0.2):
    return (
        cross_entropy_loss(logits, targets)
        + agreement_loss(logits, hint_priors, alpha)
        + time_alignment_loss(attn_weights, time_bias, beta)
    )
