"""AttDiff-GAN (Huang et al., arXiv 2604.21289): an independent re-implementation.

The official repository (github.com/WeMiHuang/AttDiff-GAN) ships only inference code, and even that misses the
files that define the new networks (model/e_and_f.py, model/unet.py) and the training code, plus all weights.
Everything here is written from the paper; where the paper is silent, the choice is the one the released code
shows, and where neither says, it is an assumption marked ASSUMPTION (docs/attdiff_gan_reproduction.md lists them).

The pieces (paper Fig. 2, Sec. III):
  M  PriorMapper      z (4 tokens x 32) + CNN facial prior of the input -> Transformer (one per tag i)
                      -> concat -> Linear (one per attribute j')                       -> style code s_ij'
  E  RefineExtractor  CNN feature patches + a learnable token (per tag) -> Transformer -> Linear (per tag) -> s_ij
                      The CNN is shared by E and M's prior (the released code takes the prior from
                      `extractors.image`, i.e. E's CNN).
  F  AttributeEditor  frozen DiffAE semantic encoder split in two: Input Blocks -> f (512 x 4 x 4)
                      -> Translator T_i (HiSD AdaIN blocks; trainable) -> Middle Blocks -> Output Layer -> c (512)
  D  feature discriminator on f: Conv -> 2 x Down Block (LReLU-Conv-AvgPool-LReLU-Conv) -> Linear branch (i, j)
  C  DiffAE's own attribute classifier on c (frozen; ffhq256_autoenc_cls) for L_cls
  eps_theta  the frozen DiffAE UNet; inversion and generation with conditional DDIM (eq. 1, 2)

DiffAE (MIT, github.com/phizaz/diffae) is not copied: its modules are imported from the user's clone at run time
(`load_diffae`), the networks built from the ffhq256_autoenc settings without its pytorch-lightning experiment file.
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

TAGS = ['Male', 'Young', 'Smiling']            # tag order of the released code (Male:0, Young:1, Smile:2)
TAG_TO_CELEBA = {'Male': 20, 'Young': 39, 'Smiling': 31}   # index in the 40 CelebA attributes (DiffAE's order too)
N_ATTR = 2                                     # j in {0: without, 1: with}
# CelebAMask-HQ label ids that the released code keeps as "face" for the masked generation
# (skin, nose, eyes, brows, ears, mouth, lips, hair, neck); the rest (background, eyeglasses, hat, earring,
# necklace, cloth) is taken from the input at the last steps
FACE_LABELS = (1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17)
MASK_PARTS = ['skin', 'nose', 'eye_g', 'l_eye', 'r_eye', 'l_brow', 'r_brow', 'l_ear', 'r_ear', 'mouth', 'u_lip',
              'l_lip', 'hair', 'hat', 'ear_r', 'neck_l', 'neck', 'cloth']   # label = index + 1 (CelebAMask-HQ g_mask)


# ----------------------------------------------------------------------------------------------------------------
# DiffAE (imported from the user's clone)
# ----------------------------------------------------------------------------------------------------------------
def _import_diffae(diffae_dir):
    diffae_dir = os.path.abspath(os.path.expanduser(diffae_dir))
    if not os.path.isfile(os.path.join(diffae_dir, 'model', 'unet_autoenc.py')):
        raise SystemExit(f'no DiffAE clone at {diffae_dir} (git clone https://github.com/phizaz/diffae)')
    if diffae_dir not in sys.path:
        sys.path.insert(0, diffae_dir)
    from model.unet_autoenc import BeatGANsAutoencConfig
    from diffusion.diffusion import SpacedDiffusionBeatGansConfig, space_timesteps
    from diffusion.base import GenerativeType, LossType, ModelMeanType, ModelVarType, get_named_beta_schedule
    from choices import ModelType
    return dict(BeatGANsAutoencConfig=BeatGANsAutoencConfig, SpacedDiffusionBeatGansConfig=SpacedDiffusionBeatGansConfig,
                space_timesteps=space_timesteps, GenerativeType=GenerativeType, LossType=LossType,
                ModelMeanType=ModelMeanType, ModelVarType=ModelVarType, get_named_beta_schedule=get_named_beta_schedule,
                ModelType=ModelType)


def diffae_model_conf(d, img_size=256):
    """DiffAE's ffhq256_autoenc (templates.py: autoenc_base -> ffhq128_autoenc_base -> ffhq256_autoenc) written out."""
    if img_size == 256:
        ch_mult, enc_mult = (1, 1, 2, 2, 4, 4), (1, 1, 2, 2, 4, 4, 4)
    elif img_size == 64:     # tiny test configuration only (no released weights)
        ch_mult, enc_mult = (1, 2, 2), (1, 2, 2, 2, 2)
    else:
        raise ValueError(img_size)
    return d['BeatGANsAutoencConfig'](
        attention_resolutions=(16,), channel_mult=ch_mult, conv_resample=True, dims=2, dropout=0.1,
        embed_channels=512, enc_out_channels=512, enc_pool='adaptivenonzero', enc_num_res_block=2,
        enc_channel_mult=enc_mult, enc_grad_checkpoint=False, enc_attn_resolutions=None, image_size=img_size,
        in_channels=3, model_channels=128 if img_size == 256 else 32, num_classes=None, num_head_channels=-1,
        num_heads_upsample=-1, num_heads=1, num_res_blocks=2, num_input_res_blocks=None, out_channels=3,
        resblock_updown=True, use_checkpoint=False, use_new_attention_order=False, resnet_two_cond=True,
        resnet_use_zero_module=True, latent_net_conf=None, resnet_cond_channels=None)


def make_sampler(d, steps):
    """cDDIM with `steps` evenly spaced steps of DiffAE's 1000-step linear schedule (eps prediction)."""
    return d['SpacedDiffusionBeatGansConfig'](
        gen_type=d['GenerativeType'].ddim, model_type=d['ModelType'].autoencoder,
        betas=d['get_named_beta_schedule']('linear', 1000), model_mean_type=d['ModelMeanType'].eps,
        model_var_type=d['ModelVarType'].fixed_large, loss_type=d['LossType'].mse, rescale_timesteps=False,
        use_timesteps=d['space_timesteps'](num_timesteps=1000, section_counts=f'ddim{steps}'), fp16=False,
    ).make_sampler()


class _Placeholder(dict):
    """stands in for an object whose class cannot be imported (pytorch-lightning's hyper-parameter dicts, callback
    states ... stored next to the weights in DiffAE's checkpoints); only the tensors are used"""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.update(state)


def _lenient_pickle():
    import pickle
    import types
    stubbed = set()

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except (ImportError, AttributeError):
                if module.split('.')[0] in ('torch', 'numpy', 'collections', 'builtins', 'copyreg'):
                    raise
                stubbed.add(f'{module}.{name}')
                return _Placeholder

    return types.SimpleNamespace(__name__='pickle', Unpickler=Unpickler, load=pickle.load), stubbed


def _state_dict(path):
    """the state dict of a checkpoint, readable without pytorch-lightning installed (DiffAE saved its checkpoints
    with it; the classes it pickled next to the weights are replaced by placeholders)"""
    mod, stubbed = _lenient_pickle()
    sd = torch.load(path, map_location='cpu', weights_only=False, pickle_module=mod)
    if stubbed:
        print(f'{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}: not needed and not importable, '
              f'read as placeholders: {", ".join(sorted(stubbed))}')
    return sd.get('state_dict', sd)


def load_diffae(diffae_dir, ckpt=None, weights='ema', img_size=256):
    """The pretrained DiffAE autoencoder (UNet + semantic encoder), frozen, in eval mode.
    weights: 'ema' (what DiffAE's own notebooks use) or 'model' (the non-EMA copy). ckpt None = random (tests)."""
    d = _import_diffae(diffae_dir)
    net = diffae_model_conf(d, img_size).make_model()
    if ckpt is not None:
        sd = _state_dict(ckpt)
        pre = f'{"ema_model" if weights == "ema" else "model"}.'
        sub = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        if not sub:
            raise SystemExit(f'{ckpt}: no "{pre}*" weights (is it DiffAE\'s ffhq256_autoenc/last.ckpt?)')
        missing, unexpected = net.load_state_dict(sub, strict=False)
        missing = [k for k in missing if not k.startswith('latent_net')]
        if missing or unexpected:
            raise SystemExit(f'{ckpt}: {len(missing)} missing / {len(unexpected)} unexpected keys, e.g. '
                             f'{(missing + unexpected)[:4]}')
    net.requires_grad_(False).eval()
    return net, d


class DiffAEAttrClassifier(nn.Module):
    """DiffAE's linear attribute classifier on the z-normalised semantic code (ffhq256_autoenc_cls), frozen.
    Returns the logits of the requested CelebA attributes."""

    def __init__(self, cls_ckpt=None, latent_pkl=None, attr_idx=tuple(TAG_TO_CELEBA[t] for t in TAGS)):
        super().__init__()
        self.linear = nn.Linear(512, 40)
        self.register_buffer('mean', torch.zeros(1, 512))
        self.register_buffer('std', torch.ones(1, 512))
        self.register_buffer('idx', torch.tensor(attr_idx, dtype=torch.long))
        if cls_ckpt is not None:
            sd = _state_dict(cls_ckpt)
            pre = 'classifier.' if 'classifier.weight' in sd else 'ema_classifier.'   # DiffAE's manipulation uses .classifier
            self.linear.load_state_dict({'weight': sd[pre + 'weight'], 'bias': sd[pre + 'bias']})
            if 'conds_mean' in sd:
                self.mean.copy_(sd['conds_mean'].view(1, -1)); self.std.copy_(sd['conds_std'].view(1, -1))
            elif latent_pkl is not None and os.path.exists(latent_pkl):
                st = _state_dict(latent_pkl)
                self.mean.copy_(st['conds_mean'].view(1, -1)); self.std.copy_(st['conds_std'].view(1, -1))
            else:
                raise SystemExit(f'{cls_ckpt} has no conds_mean / conds_std: pass ffhq256_autoenc/latent.pkl')
        self.requires_grad_(False).eval()

    def forward(self, c):
        return self.linear((c - self.mean) / self.std)[:, self.idx]


# ----------------------------------------------------------------------------------------------------------------
# the new networks
# ----------------------------------------------------------------------------------------------------------------
def kaiming_init(m):
    """HiSD's weights_init('kaiming'), which the released code applies to the whole model."""
    name = m.__class__.__name__
    if (name.find('Conv') == 0 or name.find('Linear') == 0) and hasattr(m, 'weight'):
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if getattr(m, 'bias', None) is not None:
            nn.init.zeros_(m.bias)


class ResBlk(nn.Module):
    """StarGAN v2 / HiSD residual down block (instance norm)."""

    def __init__(self, cin, cout, down=True):
        super().__init__()
        self.down = down
        self.n1, self.n2 = nn.InstanceNorm2d(cin, affine=True), nn.InstanceNorm2d(cin, affine=True)
        self.c1, self.c2 = nn.Conv2d(cin, cin, 3, 1, 1), nn.Conv2d(cin, cout, 3, 1, 1)
        self.sc = nn.Conv2d(cin, cout, 1, 1, 0, bias=False) if cin != cout else None

    def forward(self, x):
        s = self.sc(x) if self.sc is not None else x
        if self.down:
            s = F.avg_pool2d(s, 2)
        h = self.c1(F.leaky_relu(self.n1(x), 0.2))
        if self.down:
            h = F.avg_pool2d(h, 2)
        h = self.c2(F.leaky_relu(self.n2(h), 0.2))
        return (s + h) / math.sqrt(2)


class PriorCNN(nn.Module):
    """The CNN of RefineExtractor (shared with PriorMapper's facial prior): 256 x 256 image -> C x 8 x 8 tokens.
    ASSUMPTION: StarGAN v2-style residual stack (the released code does not include it)."""

    def __init__(self, img_size=256, ch=64, max_ch=512, out_res=8):
        super().__init__()
        layers = [nn.Conv2d(3, ch, 3, 1, 1)]
        c, res = ch, img_size
        while res > out_res:
            cn = min(c * 2, max_ch)
            layers.append(ResBlk(c, cn))
            c, res = cn, res // 2
        layers += [nn.LeakyReLU(0.2)]
        self.net = nn.Sequential(*layers)
        self.out_ch = c

    def forward(self, x):
        return self.net(x)


def _encoder(d, heads, layers, ff):
    lay = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, activation='gelu', batch_first=True, norm_first=True)
    return nn.TransformerEncoder(lay, layers, enable_nested_tensor=False)


class PriorMapper(nn.Module):
    """M_{i,j'}(z, x): Token Embed(z) + CNN prior tokens of x -> Transformer_i -> concat (z tokens) -> Linear_{i,j'}."""

    def __init__(self, prior_ch, n_tags=3, n_attr=N_ATTR, z_tokens=4, z_dim=32, d=512, heads=8, layers=4, ff=2048,
                 style_dim=256, n_prior=64):
        super().__init__()
        self.z_tokens, self.z_dim = z_tokens, z_dim
        self.n_attr = n_attr
        self.embed = nn.ModuleList([nn.Linear(z_dim, d) for _ in range(n_tags)])           # Token Embed
        self.prior_proj = nn.ModuleList([nn.Linear(prior_ch, d) for _ in range(n_tags)])
        self.pos = nn.Parameter(torch.zeros(n_tags, z_tokens + n_prior, d))
        self.tf = nn.ModuleList([_encoder(d, heads, layers, ff) for _ in range(n_tags)])   # indexed by tag i
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_tags)])
        self.out = nn.ModuleList([nn.Linear(z_tokens * d, style_dim) for _ in range(n_tags * n_attr)])  # by (i, j')

    def sample_z(self, n, device):
        return torch.randn(n, self.z_tokens, self.z_dim, device=device)

    def forward(self, z, prior, i, j):
        """z (B, 4, 32); prior (B, C, h, w) from PriorCNN; i: tag (int); j: target attribute (int or (B,) long)."""
        p = self.prior_proj[i](prior.flatten(2).transpose(1, 2))
        h = torch.cat([self.embed[i](z), p], 1) + self.pos[i, :self.z_tokens + p.size(1)]
        h = self.norm[i](self.tf[i](h))[:, :self.z_tokens].flatten(1)
        if isinstance(j, int):
            return self.out[i * self.n_attr + j](h)
        outs = torch.stack([self.out[i * self.n_attr + a](h) for a in range(self.n_attr)], 1)
        return outs[torch.arange(h.size(0), device=h.device), j]


class RefineExtractor(nn.Module):
    """E_i(y): CNN feature patches + learnable token_i -> Transformer -> Linear_i on the token -> s.
    cnn None: the patches are a given feature map (v2: the frozen DiffAE encoder's 512 x 4 x 4 feature, as the
    released code feeds the reference through `encoder2`), so E can also read EDITED features during training."""

    def __init__(self, cnn, n_tags=3, d=512, heads=8, layers=4, ff=2048, style_dim=256, n_patch=64, in_ch=None):
        super().__init__()
        self.cnn = cnn
        self.proj = nn.Linear(cnn.out_ch if cnn is not None else in_ch, d)
        self.token = nn.Parameter(torch.zeros(n_tags, 1, d))       # retrieved by tag i
        self.pos = nn.Parameter(torch.zeros(1, n_patch + 1, d))
        self.tf = _encoder(d, heads, layers, ff)
        self.norm = nn.LayerNorm(d)
        self.out = nn.ModuleList([nn.Linear(d, style_dim) for _ in range(n_tags)])   # retrieved by tag i

    def forward(self, y, i, feat=None):
        feat = self.cnn(y) if feat is None else feat
        t = self.proj(feat.flatten(2).transpose(1, 2))
        h = torch.cat([self.token[i].expand(t.size(0), -1, -1), t], 1) + self.pos[:, :t.size(1) + 1]
        return self.out[i](self.norm(self.tf(h))[:, 0])


class AdaIN(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.ch = ch
        self.norm = nn.InstanceNorm2d(ch, affine=False)

    def forward(self, x, gamma, beta):
        return self.norm(x) * (1 + gamma[..., None, None]) + beta[..., None, None]


class AdaINBlock(nn.Module):
    """HiSD's translator block: two 3x3 convs, each after AdaIN + LReLU, residual."""

    def __init__(self, ch):
        super().__init__()
        self.a1, self.a2 = AdaIN(ch), AdaIN(ch)
        self.c1, self.c2 = nn.Conv2d(ch, ch, 3, 1, 1), nn.Conv2d(ch, ch, 3, 1, 1)

    def forward(self, x, p):
        g1, b1, g2, b2 = p.chunk(4, 1)
        h = self.c1(F.leaky_relu(self.a1(x, g1, b1), 0.2))
        h = self.c2(F.leaky_relu(self.a2(h, g2, b2), 0.2))
        return (x + h) / math.sqrt(2)


class Translator(nn.Module):
    """T_i (HiSD design): 1x1 in -> AdaIN blocks driven by s -> features and a soft mask; output
    f' = feat * m + f * (1 - m), so only the attribute-relevant part of f changes."""

    def __init__(self, f_ch=512, ch=512, n_blocks=6, style_dim=256):
        super().__init__()
        self.inp = nn.Conv2d(f_ch, ch, 1)
        self.blocks = nn.ModuleList([AdaINBlock(ch) for _ in range(n_blocks)])
        self.style = nn.Linear(style_dim, n_blocks * 4 * ch)
        self.feat = nn.Conv2d(ch, f_ch, 1)
        self.mask = nn.Conv2d(ch, f_ch, 1)

    def forward(self, f, s):
        ps = self.style(s).chunk(len(self.blocks), 1)
        h = self.inp(f)
        for blk, p in zip(self.blocks, ps):
            h = blk(h, p)
        m = torch.sigmoid(self.mask(h))
        return self.feat(h) * m + f * (1 - m)


class DownBlock(nn.Module):
    """LReLU-Conv-AvgPool-LReLU-Conv (paper Fig. 2 d), with a pooled 1x1 shortcut (ASSUMPTION, as in HiSD)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(cin, cin, 3, 1, 1), nn.Conv2d(cin, cout, 3, 1, 1)
        self.sc = nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x):
        h = self.c2(F.leaky_relu(F.avg_pool2d(self.c1(F.leaky_relu(x, 0.2)), 2), 0.2))
        return (self.sc(F.avg_pool2d(x, 2)) + h) / math.sqrt(2)


class FeatureDiscriminator(nn.Module):
    """D on the 512 x 4 x 4 encoder feature: Conv -> 2 Down Blocks -> one Linear output per (tag i, attribute j)."""

    def __init__(self, f_ch=512, ch=512, n_tags=3, n_attr=N_ATTR):
        super().__init__()
        self.n_attr = n_attr
        self.net = nn.Sequential(nn.Conv2d(f_ch, ch, 3, 1, 1), DownBlock(ch, ch), DownBlock(ch, ch),
                                 nn.LeakyReLU(0.2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out = nn.Linear(ch, n_tags * n_attr)

    def forward(self, f, i, j):
        """logit of branch (i, j); j int or (B,) long."""
        o = self.out(self.net(f))
        if isinstance(j, int):
            return o[:, i * self.n_attr + j]
        return o.gather(1, (i * self.n_attr + j).view(-1, 1)).squeeze(1)


class AttributeEditor(nn.Module):
    """F_i(x, s) = Output(Middle(T_i(InputBlocks(x), s))). The three DiffAE parts are frozen references to the
    semantic encoder; only the translators train."""

    def __init__(self, diffae_encoder, n_tags=3, t_ch=512, t_blocks=6, style_dim=256):
        super().__init__()
        enc = diffae_encoder
        self.enc_forward = enc.forward          # DiffAE's own encoder pass (a bound method, not a submodule)
        self.input_blocks, self.middle_block, self.out_layer = enc.input_blocks, enc.middle_block, enc.out
        for m in (self.input_blocks, self.middle_block, self.out_layer):
            m.requires_grad_(False)
        f_ch = self._feat_ch()
        self.translators = nn.ModuleList([Translator(f_ch, t_ch, t_blocks, style_dim) for _ in range(n_tags)])

    def _feat_ch(self):
        for m in reversed(list(self.input_blocks.modules())):
            if isinstance(m, nn.Conv2d):
                return m.out_channels
        raise RuntimeError('no conv in the input blocks')

    def train(self, mode=True):           # the frozen DiffAE parts always stay in eval mode
        super().train(mode)
        for m in (self.input_blocks, self.middle_block, self.out_layer):
            m.eval()
        return self

    def features(self, x):
        h = x
        for m in self.input_blocks:
            h = m(h, emb=None)
        return h

    def head(self, f):
        return self.out_layer(self.middle_block(f, emb=None))

    def forward(self, x, s, i, f=None):
        f = self.features(x) if f is None else f
        return self.head(self.translators[i](f, s))


class AttDiffGAN(nn.Module):
    """The trainable part (M, E, the prior CNN, T inside F) around a frozen DiffAE encoder; D is separate.
    e_input 'image' (v1, the paper's text): E reads the image through the CNN that also gives M its prior.
    e_input 'feat' (v2): E reads the frozen encoder's feature f (the released code's encoder2 route); the CNN
    ('P') only gives M its prior."""

    def __init__(self, diffae_encoder, img_size=256, style_dim=256, d=512, heads=8, m_layers=4, e_layers=4, ff=2048,
                 t_ch=512, t_blocks=6, cnn_ch=64, n_tags=len(TAGS), e_input='image'):
        super().__init__()
        self.cfg = dict(img_size=img_size, style_dim=style_dim, d=d, heads=heads, m_layers=m_layers,
                        e_layers=e_layers, ff=ff, t_ch=t_ch, t_blocks=t_blocks, cnn_ch=cnn_ch, n_tags=n_tags,
                        e_input=e_input)
        self.e_input = e_input
        out_res = 8 if img_size >= 128 else 4
        cnn = PriorCNN(img_size, cnn_ch, 512, out_res)
        n_tok = out_res * out_res
        self.F = AttributeEditor(diffae_encoder, n_tags, t_ch, t_blocks, style_dim)
        if e_input == 'image':
            self.E = RefineExtractor(cnn, n_tags, d, heads, e_layers, ff, style_dim, n_tok)
            self.P = None
        elif e_input == 'feat':
            with torch.no_grad():
                dev = next(self.F.input_blocks.parameters()).device      # the encoder may already be on the GPU
                fres = self.F.features(torch.zeros(1, 3, img_size, img_size, device=dev)).shape[-1]
            self.E = RefineExtractor(None, n_tags, d, heads, e_layers, ff, style_dim, fres * fres, in_ch=self.F._feat_ch())
            self.P = cnn
        else:
            raise ValueError(e_input)
        self.M = PriorMapper(cnn.out_ch, n_tags, N_ATTR, 4, 32, d, heads, m_layers, ff, style_dim, n_tok)
        for mod in (self.E, self.M, self.F.translators) + ((self.P,) if self.P is not None else ()):
            mod.apply(kaiming_init)

    @classmethod
    def from_cfg(cls, diffae_encoder, mc):
        """rebuild from a saved model_cfg (runs before v2 have no e_input: 'image')"""
        keys = ('img_size', 'style_dim', 'd', 'heads', 'm_layers', 'e_layers', 'ff', 't_ch', 't_blocks', 'cnn_ch')
        return cls(diffae_encoder, **{k: mc[k] for k in keys}, e_input=mc.get('e_input', 'image'))

    def new_modules(self):
        """the parameters the optimisers see (the DiffAE encoder parts are frozen and excluded)"""
        mods = {'E': self.E, 'M': self.M, 'T': self.F.translators}
        if self.P is not None:
            mods['P'] = self.P
        return mods

    def trainable_state_dict(self):
        return {k: m.state_dict() for k, m in self.new_modules().items()}

    def load_trainable(self, sd):
        for k, m in self.new_modules().items():
            m.load_state_dict(sd[k])

    def prior(self, x):
        return self.E.cnn(x) if self.P is None else self.P(x)

    def style_latent(self, x, i, j, z=None, prior=None):
        prior = self.prior(x) if prior is None else prior
        z = self.M.sample_z(x.size(0), x.device) if z is None else z
        return self.M(z, prior, i, j)

    def style_ref(self, y, i, feat=None):
        """s from a reference image y (v2: from its encoder feature; pass feat to reuse one already computed)"""
        if self.e_input == 'feat':
            return self.E(None, i, self.F.features(y) if feat is None else feat)
        return self.E(y, i, feat)

    def style_feat(self, f, i):
        """v2 only: s read off an encoder feature, also an edited one (the style reconstruction)"""
        assert self.e_input == 'feat'
        return self.E(None, i, f)


# ----------------------------------------------------------------------------------------------------------------
# inference (Algorithm 1)
# ----------------------------------------------------------------------------------------------------------------
def blend(c_edit, c0, alpha):
    """The released code conditions on c0 + 0.9 (c - c0), c0 = DiffAE's unedited code; the paper writes c (alpha 1)."""
    return c_edit if alpha == 1 else c0 + alpha * (c_edit - c0)


@torch.no_grad()
def semantic_codes(net, x, i, s_inv, s_trg, alpha):
    """c_ij (inversion, self style) and c_ij' (target style), both blended toward c0 with alpha."""
    f = net.F.features(x)
    c0 = net.F.head(f)
    c_inv = net.F.head(net.F.translators[i](f, s_inv))
    c_trg = net.F.head(net.F.translators[i](f, s_trg))
    return blend(c_inv, c0, alpha), blend(c_trg, c0, alpha)


@torch.no_grad()
def ddim_invert(sampler, unet, x, c):
    """eq. (1): x_0 = x -> x_T, deterministic cDDIM inversion conditioned on c."""
    return sampler.ddim_reverse_sample_loop(unet, x, model_kwargs={'cond': c})['sample']


def face_mask_from_labels(labels, size=256, dilate=2):
    """(B, 512, 512) CelebAMask-HQ label maps -> (B, 1, size, size) {0,1}: the released code's face region
    (FACE_LABELS), resized, binarised, dilated by `dilate` 3x3 max-pools; an empty face -> all ones."""
    m = torch.zeros_like(labels, dtype=torch.float32)
    for v in FACE_LABELS:
        m += (labels == v).float()
    m = (F.interpolate(m[:, None], size=(size, size), mode='bilinear', align_corners=False) > 0).float()
    empty = m.flatten(1).sum(1) == 0
    m[empty] = 1.0
    for _ in range(dilate):
        m = F.max_pool2d(m, 3, 1, 1)
    return m


@torch.no_grad()
def ddim_generate(sampler, unet, xT, c, x0=None, mask=None, mask_steps=(3, 4)):
    """eq. (2): x_T -> x_0 conditioned on c. With a mask (released code, sample_mask): at the DDIM step indices in
    mask_steps (counted from the end, 0 = last), the region outside the mask is reset to the input noised to
    that step, so background, eyeglasses, hat, clothing ... come from the input."""
    if mask is None:
        return sampler.ddim_sample_loop(unet, noise=xT, model_kwargs={'cond': c})
    img = xT
    for k in reversed(range(sampler.num_timesteps)):
        t = torch.full((img.size(0),), k, device=img.device, dtype=torch.long)
        if k in mask_steps:
            img = sampler.q_sample(x0, t, torch.randn_like(x0)) * (1 - mask) + img * mask
        img = sampler.ddim_sample(unet, img, t, clip_denoised=True, model_kwargs={'cond': c})['sample']
    return img


def mask_labels_from_parts(mask_root, hq_index):
    """compose the 512 x 512 label map of CelebA-HQ image `hq_index` from CelebAMask-HQ-mask-anno part files
    (the dataset's own g_mask.py rule: later parts overwrite earlier ones). Returns a uint8 numpy array."""
    import numpy as np
    from PIL import Image
    lab = np.zeros((512, 512), dtype=np.uint8)
    folder = os.path.join(mask_root, str(hq_index // 2000))
    for k, part in enumerate(MASK_PARTS):
        p = os.path.join(folder, f'{hq_index:05d}_{part}.png')
        if os.path.exists(p):
            a = np.array(Image.open(p).convert('L').resize((512, 512), Image.NEAREST))
            lab[a > 0] = k + 1
    return lab
