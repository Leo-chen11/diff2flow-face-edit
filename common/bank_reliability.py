"""Training-only supervision of the bank's proposed displacement (no flow residual)."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def reliability_scores(source, edited, id_cos, local_idx, change):
    """Teacher probabilities [teachers, batch, selected attrs]. One edit per face.

    Signed gain as a fraction of remaining probability, with a 0.1 floor
    to avoid amplifying tiny changes at saturation. Require teacher consensus.
    """
    selected = F.one_hot(local_idx, source.size(-1)).bool()
    batch = torch.arange(len(local_idx), device=local_idx.device)
    before = source[:, batch, local_idx]
    after = edited[:, batch, local_idx]
    room = torch.where(change > 0, 1 - before, before).clamp_min(.1)
    progress = ((after - before) * change.sign() / room).clamp(0, 1).min(dim=0).values
    drift = (edited - source).abs().masked_fill(selected.unsqueeze(0), 0.)
    preservation = 1 - drift.sum(-1).mean(0) / max(source.size(-1) - 1, 1)
    identity = id_cos.clamp(0, 1)
    return dict(target=progress, identity=identity, preserve=preservation,
                reliability=progress * identity * preservation)


@torch.no_grad()
def measure_bank(G, id_model, teachers, latent, source, direction, attr_ids, local_idx, change, resize):
    """Same resize for the pure bank image and the source reconstruction."""
    edited = G([latent + direction.detach()], input_is_latent=True, randomize_noise=False)[0]
    edited = F.interpolate(edited.clamp(-1, 1), source.shape[-2:], mode=resize)

    def probs(images):
        x = F.interpolate(images, (256, 256), mode='area')
        return torch.stack([t(x)[0][:, attr_ids].sigmoid() for t in teachers])

    similarity = F.cosine_similarity(id_model.extract_features(source), id_model.extract_features(edited))
    return reliability_scores(probs(source), probs(edited), similarity, local_idx, change)
