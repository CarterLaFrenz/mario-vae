import torch
import torch.nn.functional as F
# Loss
def _negative_log_likelihood(target, logits):
    # target holds (B, 14, 28) tile ids and logits has shape (B, C, 14, 28)
    # The categorical NLL for each cell is just cross entropy, like the character level loss in HW1
    nll = F.cross_entropy(logits, target, reduction="none")  # (B, 14, 28)

    # Sum over cells instead of taking the mean, so beta of 1 gives a true ELBO
    return nll.flatten(1).sum(dim=1)


def _kl_diag_normal(mu, logvar):
    # KL between N(mu, var) and N(0, 1), same as before
    kl = -0.5 * (1 + logvar - (mu ** 2) - torch.exp(logvar)).sum(dim=1)
    return kl


def ELBO(target, logits, mu, logvar, beta=1.0):
    nll = _negative_log_likelihood(target, logits)
    kl = _kl_diag_normal(mu, logvar)

    # Negative ELBO with beta on the KL, averaged over the batch
    loss = (nll + beta * kl).mean()

    # Also return the two parts for logging. A KL near zero means posterior collapse.
    return loss, nll.mean(), kl.mean()
