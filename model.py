"""4x RGB pixelation with learned color candidates and structured allocation."""

import math

import torch
from torch import nn
import torch.nn.functional as F

KIND = "joint4x_learned9_regional_group_match"
MODEL_KINDS = {"gelu": KIND, "silu": f"{KIND}_silu"}
GLOBAL_CONTEXTS = ("legacy", "qk", "mean")
LEGACY_MODEL_OPTIONS = dict(global_context="legacy", color_query_pre_norm=True, flank_temperature=1.0, enhanced=False)
BASE_MODEL_OPTIONS = dict(global_context="qk", color_query_pre_norm=False, flank_temperature=1.5, enhanced=True)
BASE_ACTIVATION = "silu"
SCALE = 4
COMPASS = ((0, 1), (1, 1), (1, 0), (1, -1))
CARDINAL = ((-1, 0), (0, 1), (1, 0), (0, -1))
TRIPLES = tuple(((-y, -x), (y, x)) for y, x in COMPASS) + tuple(
    (CARDINAL[i], CARDINAL[(i+1) % 4]) for i in range(4))
MODES = 9


def padding(height, width):
    dh, dw = (-height) % SCALE, (-width) % SCALE
    return dw//2, dw-dw//2, dh//2, dh-dh//2


def split_cells(image):
    return F.pixel_unshuffle(image, SCALE).movedim(1, -1).unflatten(-1, (image.shape[1], SCALE**2)).transpose(-2, -1)


def rgb_to_lab(rgb):
    """sRGB in [0, 1] to Lab, with all three channels in units of 100."""
    rgb = rgb.float()
    linear = torch.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055).pow(2.4))
    r, g, b = linear.unbind(-1)
    xyz = torch.stack(((.4124564*r+.3575761*g+.1804375*b)/.95047,
                       .2126729*r+.7151522*g+.0721750*b,
                       (.0193339*r+.1191920*g+.9503041*b)/1.08883), -1)
    d = 6/29
    x, y, z = torch.where(xyz > d**3, xyz.clamp_min(d**3).pow(1/3),
                          xyz/(3*d*d)+4/29).unbind(-1)
    return torch.stack(((116*y-16)/100, 5*(x-y), 2*(y-z)), -1)


def neighbor(x, offset):
    return torch.roll(x, tuple(-d for d in offset), dims=(1, 2))


def inside(shape, offset, device):
    h, w = shape
    dy, dx = offset
    y = torch.arange(h, device=device)+dy
    x = torch.arange(w, device=device)+dx
    return ((y >= 0) & (y < h))[:, None] & ((x >= 0) & (x < w))[None, :]


def continuation(step, valid, tangent):
    strength = step.norm(dim=-1)
    agreement = []
    for off in (tangent, tuple(-d for d in tangent)):
        nearby = neighbor(step, off)
        other = neighbor(strength, off)
        comparable = (step*nearby).sum(-1).clamp_min(0) / (strength*other).clamp_min(1e-6)
        attached = neighbor(valid, off) & inside(step.shape[1:3], off, step.device)
        agreement.append(comparable*attached*(other/(strength+.02)).clamp_max(1))
    return torch.stack(agreement).mean(0)


def local_support(step, valid, offset):
    dy, dx = offset
    return (continuation(step, valid, (-dx, dy))+continuation(step, valid, (-2*dx, 2*dy)))*.5


def box(field, radius):
    x = field.movedim(-1, 1)
    side = 2*radius+1
    x = F.avg_pool2d(x, (1, side), 1, (0, radius), count_include_pad=False)
    return F.avg_pool2d(x, (side, 1), 1, (radius, 0), count_include_pad=False).movedim(1, -1)


class RegionalEvidence:
    """Source-only evidence for steps, thin strokes, and compact color accents."""

    def __init__(self, lab):
        self.fine = box(lab, 1)
        self.coarse = box(lab, SCALE)
        self.band = self.fine-self.coarse
        deviation = ((lab-self.fine).norm(dim=-1)+self.band.norm(dim=-1))[..., None]
        self.texture = .5*(box(deviation, 3*SCALE//2)+box(deviation, 5*SCALE//2)).squeeze(-1)

    def components(self, step, valid, offset):
        dy, dx = offset
        shape = step.shape[1:3]
        radius = SCALE//2
        axis = F.normalize(step, dim=-1)

        def signed(x):
            return (x*axis).sum(-1)

        def sample(x, off):
            return torch.where(inside(shape, off, step.device)[..., None], neighbor(x, off), x)

        a, b = (-radius*dy, -radius*dx), ((radius+1)*dy, (radius+1)*dx)
        boundary = signed(sample(self.coarse, b)-sample(self.coarse, a)).relu()

        # A thin line can vanish from the wide step response. Look for a signed track and an opposing flank.
        track = signed(step)*valid
        count = valid.float()
        flank = repeat = torch.zeros_like(track)
        for j in range(1, SCALE+1):
            for sign in (-1, 1):
                normal = sign*j*dy, sign*j*dx
                visible = inside(shape, normal, step.device) & neighbor(valid, normal)
                contrast = signed(neighbor(step, normal))*visible
                if j <= radius:
                    flank = torch.maximum(flank, contrast.neg().relu())
                    tangent = -sign*j*dx, sign*j*dy
                    seen = inside(shape, tangent, step.device) & neighbor(valid, tangent)
                    track = track+signed(neighbor(step, tangent))*seen
                    count = count+seen
                else:
                    repeat = torch.maximum(repeat, contrast.relu())
        tangent_signal = (track/count.clamp_min(1)).relu()
        ridge = torch.minimum(tangent_signal, flank)
        ridge = ridge.square()/(ridge+repeat+1e-6)

        # Center-surround contrast also preserves a colored spot that has no long tangent.
        accent = signed(sample(self.band, offset)-self.band).relu()
        return boundary, ridge, accent


def cell_surface(lab, valid_image):
    cell_mask = split_cells(valid_image)
    return (split_cells(lab.movedim(-1, 1))*cell_mask).sum(-2)/cell_mask.sum(-2).clamp_min(1)


def surface_confidence(magnitude, valid, salience):
    strength = ((magnitude-.008).relu()/.12).tanh()
    return split_cells((strength*salience*valid)[:, None]).amax(-2).squeeze(-1)


@torch.no_grad()
def regional_surface_evidence(lab, valid_image, *, retain_pixels, retain_cues=False, link_tokens=False):
    regional = RegionalEvidence(lab)
    valid = valid_image.squeeze(1)
    need_fixed_confidence = retain_pixels or not retain_cues
    confidence, signals, cues = [], [], []
    for off in COMPASS:
        edge_ok = valid & neighbor(valid, off) & inside(valid.shape[1:3], off, lab.device)
        step = (neighbor(lab, off)-lab)/math.hypot(*off)
        support = local_support(step, edge_ok, off)
        boundary, ridge, accent = regional.components(step, edge_ok, off)
        magnitude = step.norm(dim=-1)
        if need_fixed_confidence:
            signal = torch.maximum(boundary, torch.maximum(ridge, accent))
            regional_score = (signal/(signal+1.5*regional.texture+.02)).square()
            salience = (support+1)*.5*regional_score
            confidence.append(surface_confidence(magnitude, edge_ok, salience))
            if retain_pixels:
                signals.append((support, salience))
        if retain_cues:
            fields = torch.stack((boundary, ridge, accent, regional.texture, support, magnitude), dim=1)
            if link_tokens:
                features = torch.cat((fields, step.movedim(-1, 1)), 1)
                features = features.masked_fill(~edge_ok[:, None], 0.)
                cues.append(split_cells(torch.cat((features, lab.movedim(-1, 1), valid[:, None]), 1)))
            else:
                cues.append(F.max_pool2d(fields.masked_fill(~edge_ok[:, None], 0.), SCALE).movedim(1, -1))
    fixed = cell_surface(lab, valid_image), torch.stack(confidence, -1) if confidence else None, tuple(signals)
    return fixed, torch.stack(cues, dim=-2) if retain_cues else None


def surface_edge(surface, confidence, index, offset):
    delta = (neighbor(surface, offset)-surface)/math.hypot(*offset)
    evidence = confidence[..., index]
    protect = 1-(-4*torch.maximum(evidence, neighbor(evidence, offset))).exp()
    return delta, protect


class ColorModes(nn.Module):
    """Learn soft pixel-to-slot assignments; only local pixels supply candidate RGB."""

    def __init__(self, width, act, query_pre_norm, *, enhanced):
        super().__init__()
        positions = torch.cartesian_prod(torch.arange(SCALE), torch.arange(SCALE))
        phase = (positions.float()+.5)/SCALE-.5
        gx = torch.tensor([[-3., 0., 3.], [-10., 0., 10.], [-3., 0., 3.]])
        self.register_buffer("phase", phase, persistent=False)
        self.register_buffer("scharr", torch.stack((gx, gx.T))[:, None]/32, persistent=False)
        self.pixel = nn.Sequential(nn.Linear(10, width), act(), nn.Linear(width, width))
        self.neighborhood = nn.Conv2d(width, width, 3, padding=1)
        self.slots = nn.Parameter(torch.randn(MODES, width)*.5)
        self.key = nn.Sequential(nn.Linear(width, width, bias=False), nn.LayerNorm(width))
        self.query = nn.Sequential(nn.LayerNorm(width) if query_pre_norm else nn.Identity(),
                                   nn.Linear(width, width, bias=False), nn.LayerNorm(width))
        self.update = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), act(), nn.Linear(width, width))
        self.describe = nn.Sequential(nn.Linear(9, width), act(), nn.Linear(width, width))
        self.temperature = .7*math.sqrt(width)
        self.cell_attention = CellAttention(width, act, positions) if enhanced else None

    def assign(self, pixels, valid, context, return_aux, mask_attention):
        rgb = pixels[..., :3]
        features = self.pixel(torch.cat((pixels, self.phase.expand(len(pixels), -1, -1)), -1))
        if self.cell_attention is not None:
            features = self.cell_attention(features, valid if mask_attention else None)
        key = self.key(features)
        slots = self.slots.unsqueeze(0)+context.unsqueeze(-2)
        for turn in range(2):
            logits = (self.query(slots) @ key.transpose(-1, -2)).float()/self.temperature
            # Each source pixel distributes one vote across the nine queries.
            log_membership = logits.log_softmax(dim=-2).masked_fill(~valid.unsqueeze(-2), -torch.inf)
            # Renormalize in log space so even a low-support slot mixes to a valid RGB.
            weights = log_membership.softmax(dim=-1)
            if turn == 0:
                slots = slots+self.update(weights.to(key.dtype) @ key)

        with torch.autocast(rgb.device.type, enabled=False):
            colors = weights @ rgb
            color_lab = rgb_to_lab(colors)
            centroid = weights @ self.phase
            membership = log_membership.exp()
            support = membership.sum(-1, keepdim=True)/valid.sum(-1, keepdim=True).unsqueeze(-1)
            descriptor = torch.cat((colors, color_lab, support, centroid), -1)
        modes = slots+self.describe(descriptor)
        result = (modes, colors, color_lab)
        return (*result, membership) if return_aux else result

    def forward(self, rgb, lab, fine, valid_image, return_aux, *, mask_attention):
        with torch.autocast(rgb.device.type, enabled=False):
            luminance = rgb.mean(1, keepdim=True)
            gradients = F.conv2d(F.pad(luminance, (1,)*4, mode="replicate"), self.scharr)
        pixels = torch.cat((split_cells(rgb), split_cells(lab.movedim(-1, 1)), split_cells(gradients)), -1)
        valid = split_cells(valid_image).squeeze(-1)
        context = self.neighborhood(fine.movedim(-1, 1)).movedim(1, -1)
        # Bound pixel-feature memory on large images without tiling the structure or layout.
        blocks = [self.assign(p, v, c, return_aux, mask_attention) for p, v, c in zip(
            pixels.flatten(0, 2).split(4096), valid.flatten(0, 2).split(4096), context.flatten(0, 2).split(4096))]
        return tuple(torch.cat(t).unflatten(0, fine.shape[:3]) for t in zip(*blocks))


class Residual(nn.Module):
    def __init__(self, width, act):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), act(),
                                 nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x):
        return x+self.net(x)


class StructureEncoder(nn.Module):
    def __init__(self, width, act, *, enhanced):
        super().__init__()
        self.rgb = nn.Conv2d(3*SCALE**2, 32, 1)
        self.edges = nn.Conv2d(4*3*SCALE**2, 32, 1)
        self.fine = nn.Sequential(nn.Conv2d(64, width, 1), Residual(width, act))
        self.mid = nn.Sequential(nn.Conv2d(width, width, 3, 2, 1), Residual(width, act))
        self.coarse = nn.Sequential(nn.Conv2d(width, width, 3, 2, 1), Residual(width, act))
        self.decode_mid = nn.Sequential(nn.Conv2d(2*width, width, 1), Residual(width, act))
        self.decode = nn.Sequential(nn.Conv2d(2*width, width, 1), Residual(width, act))
        self.shuffle_residual = None
        if enhanced:
            phases = nn.Conv2d(width, 4*width, 1, bias=False)
            nn.init.zeros_(phases.weight)
            self.shuffle_residual = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
                                                  act(), phases, nn.PixelShuffle(2))

    def forward(self, rgb, lab):
        h, w = lab.shape[1:3]
        padded = F.pad(lab.movedim(-1, 1), (1,)*4, mode="replicate")
        edges = []
        for dy, dx in COMPASS:
            step = (padded[..., 1+dy:1+dy+h, 1+dx:1+dx+w]-padded[..., 1:1+h, 1:1+w])/math.hypot(dy, dx)
            edges.append(F.pixel_unshuffle(step, SCALE))
        edge_features = self.edges(torch.cat(edges, 1))
        fine = self.fine(torch.cat((self.rgb(F.pixel_unshuffle(rgb, SCALE)), edge_features), 1))
        mid = self.mid(fine)
        coarse = self.coarse(mid)
        mid = self.decode_mid(torch.cat((mid, F.interpolate(coarse, size=mid.shape[-2:], mode="nearest")), 1))
        up = F.interpolate(mid, size=fine.shape[-2:], mode="nearest")
        if self.shuffle_residual is not None:
            h, w = fine.shape[-2:]
            # Stride-2 encoding rounds up; keep the pixel-shuffle phases aligned with the skip.
            up = up+self.shuffle_residual(mid)[..., :h, :w]
        fine = self.decode(torch.cat((fine, up), 1))
        return fine.movedim(1, -1), coarse

class Attention(nn.Module):
    def __init__(self, width, heads=4, *, normalize_qk=False):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2*width)
        self.out = nn.Linear(width, width)
        self.qk_gain = nn.Parameter(torch.zeros(heads)) if normalize_qk else None

    def forward(self, queries, tokens, valid, *, bias=None):
        def split(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(-3, -2)
        q = split(self.query(queries))
        k, v = map(split, self.kv(tokens).chunk(2, dim=-1))
        scale = None
        if self.qk_gain is not None:
            # Control logit sharpness per head without changing the value path.
            dtype = q.dtype
            gain = math.sqrt(q.shape[-1])*(.25+1.5*self.qk_gain.sigmoid())
            q = (F.normalize(q.float(), dim=-1, eps=1e-6)*gain[None, :, None, None]).to(dtype)
            k = F.normalize(k.float(), dim=-1, eps=1e-6).to(dtype)
            scale = 1.0
        mask = valid[:, None, None, :] if valid is not None else None
        if bias is not None:
            bias = bias[None].to(q.dtype)
            mask = bias if mask is None else bias.expand(q.shape[0], -1, -1, -1).masked_fill(~mask, -torch.inf)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        return self.out(y.transpose(-3, -2).flatten(-2))


class CellAttention(nn.Module):
    def __init__(self, width, act, positions):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attn = Attention(width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width), act(), nn.Linear(2*width, width))
        side = 2*SCALE-1
        offsets = positions[:, None]-positions[None, :]+SCALE-1
        self.register_buffer("relative_index", offsets[..., 0]*side+offsets[..., 1], persistent=False)
        self.relative_bias = nn.Parameter(torch.zeros(self.attn.heads, side**2))

    def forward(self, x, valid):
        z = self.norm(x)
        x = x+self.attn(z, z, valid, bias=self.relative_bias[:, self.relative_index])
        return x+self.ffn(x)


class GridBlock(nn.Module):
    def __init__(self, width, shift, act, side=8):
        super().__init__()
        self.side, self.shift = side, shift
        self.position = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.norm = nn.LayerNorm(width)
        self.attn = Attention(width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3*width),
                                 act(), nn.Linear(3*width, width))

    def forward(self, x):
        n, s = self.side, self.shift
        b, h, w, c = x.shape
        hp, wp = h+s+(-(h+s))%n, w+s+(-(w+s))%n
        pad = (0, 0, s, wp-w-s, s, hp-h-s)
        x = x + self.position(x.movedim(-1, 1)).movedim(1, -1)

        def windows(t):
            return t.reshape(b, hp//n, n, wp//n, n, -1).transpose(2, 3).reshape(-1, n*n, t.shape[-1])

        # Padding the shifted windows prevents attention between opposite image borders.
        valid = windows(F.pad(torch.ones_like(x[..., :1], dtype=torch.bool), pad)).squeeze(-1)
        z = windows(F.pad(self.norm(x), pad))
        y = self.attn(z, z, valid).reshape(b, hp//n, wp//n, n, n, c)
        x = x + y.transpose(2, 3).reshape(b, hp, wp, c)[:, s:s+h, s:s+w]
        return x + self.ffn(x)



class LinkEvidence(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.token = nn.Sequential(nn.Linear(14, 24), act(), nn.Linear(24, 24))
        self.query = nn.Linear(32, 24)
        self.readout = nn.Linear(24, 12)
        phase = (torch.arange(SCALE)+.5)/SCALE-.5
        self.register_buffer("phase", torch.cartesian_prod(phase, phase), persistent=False)

    def forward(self, local, context, offset):
        adjacent = neighbor(local, offset)
        shift = .5*self.phase.new_tensor(offset)
        coords = torch.cat((self.phase-shift, self.phase+shift), 0)
        samples = torch.cat((local, adjacent), -2)
        valid = samples[..., -1].bool()
        coords = coords.expand(*samples.shape[:-1], -1)
        tokens = self.token(torch.cat((samples[..., :-1], coords), -1))
        query = self.query(context)
        score = (tokens*query.unsqueeze(-2)).sum(-1)*(tokens.shape[-1]**-.5)
        attention = score.float().masked_fill(~valid, -1e4).softmax(-1).to(tokens.dtype)
        return self.readout((tokens*attention.unsqueeze(-1)).sum(-2))


class EvidencePairScore(nn.Module):
    def __init__(self, width, rank, act, *, link_tokens=False):
        super().__init__()
        self.context = nn.Linear(width, 16)
        self.color = nn.Linear(3, 2*rank, bias=False)
        self.edge = nn.Sequential(nn.Linear(2*(16+6)+3, 32), act(), nn.Linear(32, 3*rank))
        self.link = LinkEvidence(act) if link_tokens else None

    def forward(self, fine, lab, surface, cues):
        context = self.context(fine)
        relations = []
        for i, offset in enumerate(COMPASS):
            local = cues[..., i, :]
            source_step = neighbor(surface, offset)-surface
            if self.link is None:
                inputs = torch.cat((context, neighbor(context, offset), local, neighbor(local, offset), source_step), -1)
            else:
                pair_context = torch.cat((context, neighbor(context, offset)), -1)
                inputs = torch.cat((pair_context, self.link(local, pair_context, offset), source_step), -1)
            relations.append(self.edge(inputs).unsqueeze(-2).chunk(3, dim=-1))
        return self.color(lab).chunk(2, dim=-1), relations


class Layout(nn.Module):
    def __init__(self, width, act, rank=12, iterations=4, *, global_context, flank_temperature, enhanced,
                 pair_split=None, link_tokens=False):
        super().__init__()
        self.iterations = iterations
        self.global_context = global_context
        self.flank_temperature = flank_temperature
        self.read = Attention(width)
        self.global_read = Attention(width, normalize_qk=global_context == "qk")
        self.blocks = nn.Sequential(*(GridBlock(width, shift, act) for shift in (0, 4, 0, 4)))
        self.condition = nn.Sequential(nn.LayerNorm(2*width), nn.Linear(2*width, width), act())
        self.unary = nn.Linear(width, 1)
        self.pair_query = nn.Linear(width, len(COMPASS)*rank)
        self.pair_key = nn.Linear(width, len(COMPASS)*rank)
        self.center = nn.Linear(width, rank)
        self.flank = nn.Linear(width, rank)
        self.triplet = nn.Linear(width, len(TRIPLES)*rank)
        self.strengths = nn.Parameter(torch.tensor([-.85, -1.4]))
        self.evidence_score = EvidencePairScore(width, rank, act, link_tokens=link_tokens) if enhanced else None
        self.pair_split = pair_split

    def forward(self, fine, coarse, modes, lab, valid, surface, confidence, cues):
        b, h, w, k, c = modes.shape
        query = fine.reshape(-1, 1, c)
        local = self.read(query, modes.reshape(-1, k, c), valid.reshape(-1, k)).reshape(b, h, w, c)
        global_tokens = F.adaptive_avg_pool2d(coarse, (min(8, coarse.shape[-2]), min(8, coarse.shape[-1])))
        global_tokens = global_tokens.flatten(2).transpose(1, 2)
        context = fine+local
        global_query = context.flatten(1, 2)
        use_mean = self.global_context == "mean"
        if use_mean:
            global_query, global_tokens = global_query[:, :1], global_tokens.mean(1, keepdim=True)
        update = self.global_read(global_query, global_tokens, torch.ones_like(global_tokens[..., 0], dtype=torch.bool))
        context = context+(update[:, None] if use_mean else update.reshape_as(context))
        context = self.blocks(context)
        token = self.condition(torch.cat((context.unsqueeze(-2).expand_as(modes), modes), -1))
        unary = self.unary(token).squeeze(-1).float()
        unary = unary.masked_fill(~valid, -torch.inf)

        pair_scale, higher_scale = self.strengths.sigmoid()
        pair_q = self.pair_query(token).unflatten(-1, (len(COMPASS), -1))
        pair_k = self.pair_key(token).reshape_as(pair_q)
        if self.evidence_score is not None:
            (color_q, color_k), relations = self.evidence_score(fine, lab, surface, cues)
        pairs = []
        update_unary = unary
        for i, offset in enumerate(COMPASS):
            a, z = pair_q[..., i, :], neighbor(pair_k[..., i, :], offset)
            if self.evidence_score is not None:
                gain, left, right = relations[i]
                a = (a+color_q+left)*gain
                z = z+neighbor(color_k, offset)+right
                value = ((a@z.transpose(-1, -2))/math.sqrt(a.shape[-1])).float()
            else:
                step = neighbor(lab, offset).unsqueeze(-3)-lab.unsqueeze(-2)
                value = (a@z.transpose(-1, -2))/math.sqrt(a.shape[-1])
                reference, protect = surface_edge(surface, confidence, i, offset)
                residual = step/math.hypot(*offset)-reference[..., None, None, :]
                distance = (residual.square().sum(-1)+.01**2).sqrt()-.01
                value = value.float()-(1-protect[..., None, None])*distance/.12
            value = pair_scale*value*inside((h, w), offset, fine.device)[..., None, None]
            if self.pair_split is not None:
                unary_strength, pair_strength = self.pair_split
                row, col = value.mean(-1), value.mean(-2)
                update_unary = update_unary+unary_strength*(row+neighbor(col, tuple(-d for d in offset)))
                value = pair_strength*(value-row.unsqueeze(-1)-col.unsqueeze(-2)+row.mean(-1)[..., None, None])
            pairs.append(value)

        q = (unary/.55).softmax(-1)
        mid = self.center(token)
        end = self.flank(token)
        coeffs = self.triplet(context)
        mid = mid.tanh().float()
        if self.flank_temperature != 1.0:
            end = end.float()/self.flank_temperature
        end = end.tanh().float()
        coeffs = higher_scale*coeffs.unflatten(-1, (len(TRIPLES), -1)).tanh().float()
        triples = tuple(coeffs[..., i, :]*(inside((h, w), a, fine.device)
                                         & inside((h, w), z, fine.device))[..., None]
                        for i, (a, z) in enumerate(TRIPLES))

        for _ in range(self.iterations):
            score = update_unary
            for offset, pair in zip(COMPASS, pairs):
                a = (pair*neighbor(q, offset).unsqueeze(-2)).sum(-1)
                z = neighbor((pair*q.unsqueeze(-1)).sum(-2), tuple(-d for d in offset))
                score = score+a+z
            m = (q[..., None]*mid).sum(-2)
            e = (q[..., None]*end).sum(-2)
            middle, ends = 0., 0.
            for (a, z), t in zip(TRIPLES, triples):
                left, right = neighbor(e, a), neighbor(e, z)
                middle = middle+t*left*right
                ends = ends+neighbor(t*m*right, tuple(-d for d in a))+neighbor(t*m*left, tuple(-d for d in z))
            score = score+((mid*middle.unsqueeze(-2)+end*ends.unsqueeze(-2)).sum(-1))
            q = .4*q+.6*(score/.55).softmax(-1)

        return q


def pick(values, label):
    return values.gather(-2, label[..., None, None].expand(*label.shape, 1, values.shape[-1])).squeeze(-2)


class JointModel(nn.Module):
    def __init__(self, width=64, *, activation=BASE_ACTIVATION, global_context=BASE_MODEL_OPTIONS["global_context"],
                 color_query_pre_norm=BASE_MODEL_OPTIONS["color_query_pre_norm"],
                 flank_temperature=BASE_MODEL_OPTIONS["flank_temperature"], enhanced=BASE_MODEL_OPTIONS["enhanced"],
                 pair_split=None, link_tokens=False):
        super().__init__()
        if global_context not in GLOBAL_CONTEXTS:
            raise ValueError(f"Unknown global context: {global_context}")
        if not math.isfinite(flank_temperature) or flank_temperature <= 0:
            raise ValueError("Triplet flank temperature must be finite and positive.")
        act = {"gelu": nn.GELU, "silu": nn.SiLU}[activation]
        self.enhanced = enhanced
        self.link_tokens = link_tokens
        self.color = ColorModes(width, act, color_query_pre_norm, enhanced=enhanced)
        self.structure = StructureEncoder(width, act, enhanced=enhanced)
        self.layout = Layout(width, act, global_context=global_context, flank_temperature=flank_temperature,
                             enhanced=enhanced, pair_split=pair_split, link_tokens=link_tokens)

    def forward(self, rgb, *, return_aux=False):
        pad = padding(*rgb.shape[-2:])
        padded = F.pad(rgb, pad, mode="replicate")
        valid_image = F.pad(torch.ones_like(rgb[:, :1], dtype=torch.bool), pad)
        with torch.autocast(rgb.device.type, enabled=False):
            lab = rgb_to_lab(padded.movedim(1, -1))
            evidence, cues = regional_surface_evidence(lab, valid_image, retain_pixels=return_aux,
                                                       retain_cues=self.enhanced, link_tokens=self.link_tokens)
        fine, coarse = self.structure(padded, lab)
        modes, colors, color_lab, *aux = self.color(padded, lab, fine, valid_image, return_aux, mask_attention=any(pad))
        active = torch.ones_like(colors[..., 0], dtype=torch.bool)
        weights = self.layout(fine, coarse, modes, color_lab, active, *evidence[:2], cues)
        small = (weights[..., None]*colors).sum(-2)
        if return_aux:
            return small, lab, valid_image, color_lab, aux[0], evidence
        return small


class CrossResolutionMetric(nn.Module):
    """Shared native-resolution encoder; compare on the 4x output grid."""

    def __init__(self, width=32, *, center_color=False):
        super().__init__()
        self.native = nn.Sequential(nn.Conv2d(3, width, 3, padding=1), nn.SiLU(),
                                    Residual(width, nn.SiLU), Residual(width, nn.SiLU))
        axis = (torch.arange(SCALE)+.5)/SCALE-.5
        self.register_buffer("phase", torch.cartesian_prod(axis, axis), persistent=False)
        self.position = nn.Linear(2, width, bias=False)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.local = nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate")
        self.context = nn.Conv2d(width, width, 3, padding=2, dilation=2, padding_mode="replicate")
        self.readout = nn.ModuleList(nn.Conv2d(width, 16, 1) for _ in range(2))
        self.center = (nn.Sequential(nn.Linear(width+8, 24), nn.SiLU(), nn.Linear(24, 2))
                       if center_color else None)

    def forward(self, rgb, *, high=False, return_cells=False):
        native = self.native(rgb)
        if high:
            # Attend within a cell first; mix neighboring cells on the aligned grid.
            tokens = split_cells(native)
            keys = self.key(tokens)+self.position(self.phase).to(tokens.dtype)
            query = self.query(tokens.mean(dim=-2, keepdim=True))
            score = (keys*query).sum(-1)*(tokens.shape[-1]**-.5)
            native = (score.softmax(-1).unsqueeze(-1)*tokens).sum(-2).movedim(-1, 1)
        local = native+F.silu(self.local(native))
        context = local+F.silu(self.context(local))
        features = tuple(head(x).float().tanh() for head, x in zip(self.readout, (local, context)))
        return (features, tokens) if high and return_cells else features

    def center_distance(self, cells, source, color):
        delta = color.unsqueeze(-2)-source
        phase = self.phase.expand(*delta.shape[:-1], 2)
        logits, gain = self.center(torch.cat((cells, source, delta, phase), -1)).float().unbind(-1)
        # Exact agreement costs zero; the head learns which source pixels matter and by how much.
        error = (delta.square().add(.02**2).sqrt()-.02).mean(-1)
        return (logits.softmax(-1)*error*(.5+gain.sigmoid())).sum(-1)

    @staticmethod
    def distance(left, right):
        return .5*sum(((a-b).square().add(.02**2).sqrt()-.02).mean(1, keepdim=True)
                      for a, b in zip(left, right))
