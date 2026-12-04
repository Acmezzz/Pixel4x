"""Train nine color queries and soft 4x allocation end to end; save only last.pt."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset, Sampler

from model import (BASE_ACTIVATION, BASE_MODEL_OPTIONS, COMPASS, MODEL_KINDS, SCALE, CrossResolutionMetric, JointModel,
                   continuation, inside, neighbor, pick, rgb_to_lab, split_cells, surface_edge)

PROJECT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT.parent.parent/"input"
TRAIN_RUN = PROJECT/"runs"/"joint4x_center_color_baseline_5000"
BASELINE_CHECKPOINT = TRAIN_RUN/"last.pt"
BASELINE_COUNTERFACTUAL_PIXELS = (64, 256)
METRIC_INIT = PROJECT/"runs"/"joint4x_cross_resolution_holdout"/"calibration"/"last.pt"
CROP = 256
BINS = (7, 12, 12)
LOSS_WEIGHTS = dict(match=1., surface=.4, candidate_cover=4., candidate_compact=3.,
                    gamut=10., distributed=.4, metric_distance=2.)
EXPERIMENTS = ("control", "feasible", "edge_color", "split_pair", "link_net", "shared_stroke")
DATASETS = {"faces": {".jpg", ".jpeg"}, "pristine_images": {".bmp"}, "DIV2K_LR": {".png"}}
ARTWORKS = tuple(f"{i}.png" for i in range(1, 9))
INDEX_VERSION = 1


def rgb_image(image):
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    return image if image.mode == "RGB" else image.convert("RGB")


@lru_cache(maxsize=len(ARTWORKS))
def read_image(path):
    with Image.open(path) as image:
        return np.array(rgb_image(image))


def load_index(root, rebuild=False):
    path = root/"pixel4x_index.json"
    if path.is_file() and not rebuild:
        index = path.read_bytes()
        groups = json.loads(index)
        if groups.get("version") == INDEX_VERSION and groups.get("crop") == CROP:
            print(f"Using dataset index: {path}", flush=True)
            return groups["groups"], hashlib.sha256(index).hexdigest()

    def describe(file):
        try:
            with Image.open(file) as image:
                return file.relative_to(root).as_posix(), image.width, image.height
        except OSError:
            return None

    groups = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, extensions in DATASETS.items():
            folder = root/name
            if not folder.is_dir():
                raise ValueError(f"Missing dataset folder: {folder}")
            files = sorted(file for file in folder.rglob("*") if file.suffix.lower() in extensions and file.is_file())
            groups[name] = [item for item in pool.map(describe, files, chunksize=64) if item is not None and
                            (item[1:] == (CROP, CROP) if name == "faces" else min(item[1:]) >= CROP)]
            print(f"Indexed {name}: {len(groups[name])}/{len(files)} eligible", flush=True)
    artworks = [describe(root/"original_png"/name) for name in ARTWORKS]
    if any(item is None or min(item[1:]) < CROP for item in artworks):
        raise ValueError(f"Expected original_png/1.png through 8.png, each at least {CROP}x{CROP}.")
    groups["artworks"] = artworks
    if not all(groups.values()):
        raise ValueError("Each dataset needs at least one eligible image.")
    index = (json.dumps(dict(version=INDEX_VERSION, crop=CROP, groups=groups), separators=(",", ":"))+"\n").encode()
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(index)
    temporary.replace(path)
    print(f"Created dataset index: {path}", flush=True)
    return groups, hashlib.sha256(index).hexdigest()


class Crops(Dataset):
    def __init__(self, root, groups, seed, augment):
        self.root, self.groups, self.seed, self.augment = root, groups, seed, augment

    def __len__(self):
        return sum(map(len, self.groups.values()))

    def __getitem__(self, key):
        group, index, position = key
        relative, w, h = self.groups[group][index]
        path = self.root/relative
        rng = random.Random(self.seed+position)
        x = rng.randrange(w-CROP+1) if w > CROP else 0
        y = rng.randrange(h-CROP+1) if h > CROP else 0
        if group == "artworks":
            crop = read_image(path)[y:y+CROP, x:x+CROP]
        else:
            with Image.open(path) as image:
                tile = image if (w, h) == (CROP, CROP) else image.crop((x, y, x+CROP, y+CROP))
                crop = np.array(rgb_image(tile))
        if self.augment:
            crop = np.rot90(crop, rng.randrange(4))
            if rng.getrandbits(1):
                crop = crop[:, ::-1]
            if rng.getrandbits(1):
                crop = crop[::-1]
        return torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1)


class MixedSampler(Sampler):
    """Fixed dataset mix per cycle; shuffle each source without replacement before repeating it."""

    def __init__(self, groups, weights, start, stop, seed):
        self.sizes = {name: len(items) for name, items in groups.items()}
        self.weights = weights
        self.pattern = [name for name, n in weights.items() for _ in range(n)]
        self.start, self.stop, self.seed = start, stop, seed

    def __len__(self):
        return self.stop-self.start

    def cycle(self, block):
        names = self.pattern.copy()
        random.Random(self.seed+block).shuffle(names)
        return names

    def counts(self, position):
        block, offset = divmod(position, len(self.pattern))
        counts = {name: block*n for name, n in self.weights.items()}
        for name in self.cycle(block)[:offset]:
            counts[name] += 1
        return counts

    def __iter__(self):
        span = len(self.pattern)
        position = self.start
        counts = self.counts(position)
        orders = {}
        for block in range(position//span, (self.stop+span-1)//span):
            for name in self.cycle(block)[position % span:]:
                if position == self.stop:
                    return
                epoch, offset = divmod(counts[name], self.sizes[name])
                if name not in orders or offset == 0:
                    order = list(range(self.sizes[name]))
                    random.Random(f"{self.seed}:{name}:{epoch}").shuffle(order)
                    orders[name] = order
                yield name, orders[name][offset], position
                counts[name] += 1
                position += 1


def edge_profile(lab, other, valid, offset, *, profile=False):
    # Walk out from the detected edge while the signed Lab change stays consistent.
    # An opposite transition stops the walk, preserving the two sides of a narrow line.
    dy, dx = offset
    delta = other-lab
    axis = F.normalize(delta, dim=-1)
    strength = delta.norm(dim=-1)
    weight = strength
    peak = strength
    moment = torch.zeros_like(strength)
    sides = []
    for sign, endpoint in ((-1, lab), (1, other)):
        active = valid
        for hop in (1, 2):
            off = (sign*hop*dy, sign*hop*dx)
            inc = neighbor(delta, off)
            projection = (inc*axis).sum(-1)
            active = active & inside(delta.shape[1:3], off, delta.device) & neighbor(valid, off)
            size = inc.norm(dim=-1)
            active = active & ((size < .008) | (projection > .5*size))
            endpoint = endpoint+sign*inc*active[..., None]
            contribution = projection.clamp_min(0)*active
            if profile:
                peak = torch.maximum(peak, contribution)
            moment = moment+sign*hop*contribution
            weight = weight+contribution
        sides.append(endpoint)
    a, b = sides
    result = (b-a)/math.hypot(dy, dx), (a+b)*.5, moment/weight.clamp_min(1e-6)
    if profile:
        return (*result, ((peak/weight.clamp_min(1e-6)-.2)/.8).clamp(0, 1))
    return result


class StructureTarget:
    """Match signed Lab edges in a sparse spatial graph with both sides' capacities."""

    @torch.no_grad()
    def __init__(self, lab, valid_image, regional_target, experiment=None):
        b, height, width, _ = lab.shape
        h, w = height//SCALE, width//SCALE
        surface, confidence, signals = regional_target
        valid = valid_image.squeeze(1)
        device = lab.device
        phases = torch.cartesian_prod(torch.arange(SCALE, device=device), torch.arange(SCALE, device=device))
        phases = phases.to(lab.dtype)
        source = []
        profiles = []
        self.experiment = experiment
        color_support = torch.zeros_like(lab[..., 0])
        for i, (dy, dx) in enumerate(COMPASS):
            off = dy, dx
            valid_edge = valid & neighbor(valid, off) & inside((height, width), off, device)
            other = neighbor(lab, off)
            step = (other-lab)/math.hypot(dy, dx)
            support, salience = signals[i]
            contrast, midpoint, shift, *profile = edge_profile(lab, other, valid_edge, off,
                                                              profile=experiment == "edge_color")
            # A large normal contrast alone cannot promote a source speck to a whole output cell.
            strength = ((contrast.norm(dim=-1)-.008).relu()/.12).tanh()
            mass = .85*strength*salience*valid_edge*(step.norm(dim=-1) > .008)
            # Give both real pixels bordering a supported transition a vote in their own cell.
            color_support = torch.maximum(color_support, torch.maximum(mass, neighbor(mass, (-dy, -dx))))
            steps = split_cells(contrast.movedim(-1, 1))
            center = split_cells(midpoint.movedim(-1, 1))
            support = split_cells(support[:, None]).squeeze(-1)
            shift = split_cells(shift[:, None])
            mass = split_cells(mass[:, None]).squeeze(-1)
            direction = lab.new_tensor(off)
            position = (phases+.5+(shift+.5)*direction)/SCALE-.5
            strongest = mass.argmax(-1, keepdim=True)
            primary_step = pick(steps, strongest.squeeze(-1))
            cosine = F.cosine_similarity(steps, primary_step.unsqueeze(-2), dim=-1)
            normal = F.normalize(direction, dim=0)
            separation = ((position-pick(position, strongest.squeeze(-1)).unsqueeze(-2))*normal).sum(-1).abs()*SCALE
            # Multiple samples on one ramp must not ask for multiple output edges.
            novelty = torch.maximum((-cosine).clamp(0, 1), ((separation-1.5)/2).clamp(0, .75))
            secondary = (mass*novelty).scatter(-1, strongest, 0).argmax(-1, keepdim=True)
            index = torch.cat((strongest, secondary), -1)
            index3 = index[..., None].expand(-1, -1, -1, -1, 3)
            secondary_mass = (mass*novelty).gather(-1, secondary).masked_fill(secondary == strongest, 0)
            source.append((steps.gather(-2, index3), center.gather(-2, index3), position.gather(-2, index3[..., :2]),
                           support.gather(-1, index), torch.cat((mass.gather(-1, strongest), secondary_mass), -1)))
            if profile:
                profiles.append(split_cells(profile[0][:, None]).squeeze(-1).gather(-1, index))

        self.color_support = split_cells(color_support[:, None]).squeeze(-1)
        raw = [torch.stack(t, 3) for t in zip(*source)]
        self.steps = raw[0].reshape(b, -1, 3)
        self.center = raw[1].reshape(b, -1, 3)
        self.support = raw[3].reshape(b, -1)
        self.mass = raw[4].reshape(b, -1)
        self.magnitude = self.steps.norm(dim=-1)[..., None]
        n = len(COMPASS)
        directions = lab.new_tensor(COMPASS)
        unit = F.normalize(directions, dim=-1)
        offsets = tuple((y, x) for y in (-1, 0, 1) for x in (-1, 0, 1))
        link_off = (lab.new_tensor(offsets)[:, None]+.5*directions[None]).reshape(-1, 2)
        orient = (unit @ unit.T).repeat(1, len(offsets))[:, None].expand(-1, 2, -1)
        displacement = raw[2].unsqueeze(-2)-link_off
        dist2 = displacement.square().sum(-1).reshape(b, h*w*2*n, -1)
        orient = orient.reshape(1, 1, -1, dist2.shape[-1]).expand(1, h*w, -1, -1).flatten(1, 2)
        self.sign = orient.sign()
        self.geometry = .44*dist2+.20*(1-orient.abs())
        tangent = torch.stack((-unit[:, 1], unit[:, 0]), -1)
        cross = (displacement*unit[:, None, None, :]).sum(-1).abs()
        along = (displacement*tangent[:, None, None, :]).sum(-1).abs()
        half_link = .5*(unit@directions.T).abs().repeat(1, len(offsets))[:, None]
        half_cell = .5*tangent.abs().sum(-1)[:, None, None]
        # Keep a center preference even when more than one link can cross the source edge.
        grid_dist2 = .5*(displacement.square().sum(-1)
                        +(cross-half_link).relu().square()+(along-half_cell).relu().square())
        self.grid_geometry = .44*grid_dist2.reshape_as(dist2)+.20*(1-orient.abs())
        del displacement
        cell_ids = torch.arange(h*w, device=device).reshape(1, h, w)
        edge_ids = torch.arange(n, device=device)
        self.slot_valid = torch.stack([inside((h, w), off, device) for off in COMPASS], -1)[None]
        options = [neighbor(cell_ids, off)[..., None]*n+edge_ids for off in offsets]
        available = [neighbor(self.slot_valid, off)&inside((h, w), off, device)[None, ..., None]
                     for off in offsets]
        self.index = torch.cat(options, -1).reshape(1, h*w, 1, -1).expand(b, -1, 2*n, -1).flatten(1, 2).contiguous()
        available = torch.cat(available, -1).reshape(1, h*w, 1, -1).expand(-1, -1, 2*n, -1).flatten(1, 2)
        self.allowed = available & (orient.abs() > .5) & (dist2 <= 1.40**2)
        self.slots = h*w*n
        self.prepare_groups(raw, directions, unit)
        self.stroke_position = raw[2].mean(-2).flatten(1, 3)
        self.stroke_step = self.ridge_target[:, ::2]
        self.stroke_color = raw[1].mean(-2).flatten(1, 3)+.5*self.stroke_step
        if experiment == "feasible":
            self.feasibility = self.link_feasibility(lab, valid_image, raw, offsets, directions)
        if experiment == "edge_color":
            sharp = torch.stack(profiles, 3)
            self.sharp = sharp.flatten(1)
            self.source_length = directions.norm(dim=-1).repeat_interleave(2).repeat(h*w)[None, :, None]
            self.link_length = directions.norm(dim=-1).repeat(len(offsets))
            order = (raw[2]*unit[:, None]).sum(-1).argsort(-1)
            # Keep each measured flank instead of assuming the same contrast on both sides.
            self.flank_sharp = sharp.gather(-1, order).flatten(1, 3)
            steps = raw[0].gather(-2, order[..., None].expand_as(raw[0]))
            self.flank_length = directions.norm(dim=-1).repeat(h*w)[None, :, None]
            self.flank_steps = steps.flatten(1, 3)*self.flank_length[..., None]*lab.new_tensor([1, -1])[None, None, :, None]
        self.stroke_offsets = offsets
        # The same output cell has one row per measured normal direction.
        direction = edge_ids.repeat(h*w)[None, :, None]
        stroke_index = self.index[:, ::2, ::n]+direction
        self.stroke_index = stroke_index.flatten(1).contiguous()
        valid_center = torch.stack([inside((h, w), off, device)&inside((h, w), (-off[0], -off[1]), device)
                                    for off in COMPASS], -1)
        self.stroke_valid = torch.stack([neighbor(valid_center[None], off)&inside((h, w), off, device)[None, ..., None]
                                         for off in offsets], -1).flatten(1, 3)
        refs, gates = zip(*(surface_edge(surface, confidence, i, off) for i, off in enumerate(COMPASS)))
        self.surface_steps = torch.stack(refs, -2).flatten(1, 3)
        self.surface_evidence = torch.stack(gates, -1).flatten(1)

    def link_feasibility(self, lab, valid, raw, offsets, directions):
        cells = split_cells(lab.movedim(-1, 1))
        mask = split_cells(valid).squeeze(-1)
        width = raw[0].shape[3]*2
        change = .5*raw[0]*directions.norm(dim=-1)[:, None, None]
        endpoints = torch.stack((raw[1]-change, raw[1]+change), -2).flatten(3, 4)
        lookup = {}
        other = [(a+dy, b+dx) for a, b in offsets for dy, dx in COMPASS]
        squares = endpoints.square().sum(-1)[..., None]
        for off in dict.fromkeys((*offsets, *other)):
            pixels = neighbor(cells, off)
            d2 = squares+pixels.square().sum(-1)[..., None, None, :]
            dot = endpoints.flatten(-3, -2) @ pixels.transpose(-1, -2)
            d2.sub_(2*dot.unflatten(-2, (width, 2)))
            lookup[off] = d2.masked_fill_(~neighbor(mask, off)[..., None, None, :], torch.inf).amin(-1).clamp_min_(0)
        first = torch.stack([lookup[off] for off in offsets for _ in COMPASS], -1).flatten(1, 3)
        second = torch.stack([lookup[off] for off in other], -1).flatten(1, 3)
        color_error2 = torch.where(self.sign > 0, first[:, :, 0]+second[:, :, 1],
                                    first[:, :, 1]+second[:, :, 0])*.5
        return (-color_error2/.12**2).exp()*self.allowed

    @torch.no_grad()
    def recover_edges(self, plan, missed):
        preferred = self.feasibility*(-self.grid_geometry/.14).exp()
        offered = .25*missed*self.feasibility.amax(-1)
        proposal = offered[..., None]*preferred/preferred.sum(-1, keepdim=True).clamp_min(1e-9)
        left = (.85-self.scatter(plan)).clamp_min(0)
        scale = (left/self.scatter(proposal).clamp_min(1e-9)).clamp_max(1)
        return proposal*scale.gather(1, self.index.flatten(1)).reshape_as(proposal)

    def scatter(self, values):
        return values.new_zeros(len(values), self.slots).scatter_add_(1, self.index.flatten(1), values.flatten(1))

    def prepare_groups(self, raw, directions, unit):
        steps, centers, positions, _, mass = raw
        b, h, w, n, k = mass.shape
        rows = torch.arange(h*w*n*k, device=mass.device).reshape(1, h, w, n, k)
        peers = [[], []]
        votes = [[], []]
        for i, (dy, dx) in enumerate(COMPASS):
            s, c, p, strength = (v[:, :, :, i] for v in (steps, centers, positions, mass))
            for side, sign in enumerate((-1, 1)):
                off = -sign*dx, sign*dy
                aligned = F.cosine_similarity(s.unsqueeze(-2), neighbor(s, off).unsqueeze(-3), dim=-1).relu()
                drift = ((neighbor(p, off).unsqueeze(-3)-p.unsqueeze(-2))*unit[i]).sum(-1)
                color = (neighbor(c, off).unsqueeze(-3)-c.unsqueeze(-2)).norm(dim=-1)
                balance = (neighbor(strength, off).unsqueeze(-2)/strength.unsqueeze(-1).clamp_min(1e-6)).clamp_max(1)
                evidence = aligned*balance/((1+drift.square())*(1+color/(.12+s.norm(dim=-1, keepdim=True))))
                weight, which = evidence.max(-1)
                votes[side].append(weight*inside((h, w), off, mass.device)[None, ..., None])
                peers[side].append(neighbor(rows[:, :, :, i], off).expand(b, -1, -1, -1).gather(-1, which))
        self.group_peers = tuple((torch.stack(r, 3).flatten(1), torch.stack(v, 3).flatten(1)) for r, v in zip(peers, votes))
        normal_pos = (positions*unit[:, None]).sum(-1)
        gap = normal_pos.flip(-1)-normal_pos
        opposing = (-F.cosine_similarity(steps, steps.flip(-2), dim=-1)).relu()
        balance = (mass.flip(-1)/mass.clamp_min(1e-6)).clamp_max(1)
        self.ridge_weight = (opposing*balance*(1-gap.abs()).relu()*(gap != 0)).flatten(1)
        self.ridge_target = (.5*gap.sign()[..., None]*(steps-steps.flip(-2))*directions.norm(dim=-1)[:, None, None]).flatten(1, 4)

    def grouped_cost(self, base):
        # Candidate columns are displacements relative to the source cell; reuse the same column across the strip.
        visible_cost = base.masked_fill(~self.allowed, .94)
        total, support = base, torch.zeros_like(self.mass)
        for peer, weight in self.group_peers:
            total = total+weight[..., None]*visible_cost.gather(1, peer[..., None].expand_as(base))
            support = support+weight
        weight = self.ridge_weight
        mass = self.mass*(1+torch.maximum(support, 2*weight))/3
        return total/(1+support)[..., None], mass

    def stroke_match(self, lab, mass):
        # A thin stroke occupies one center cell; score both flanks together.
        colors = lab.unsqueeze(-2).expand(-1, -1, -1, len(COMPASS), -1).flatten(1, 3)
        left, right = (torch.stack([lab-neighbor(lab, (sign*dy, sign*dx)) for dy, dx in COMPASS], -2).flatten(1, 3)
                       for sign in (-1, 1))
        index = self.stroke_index[..., None].expand(-1, -1, 3)

        def candidates(values):
            return values.gather(1, index).unflatten(1, (-1, len(self.stroke_offsets)))

        step = self.stroke_step.unsqueeze(-2)
        strength = step.norm(dim=-1)
        contrast = sum(((candidates(side)-step).norm(dim=-1)-.018).relu() for side in (left, right))/2
        if self.experiment == "edge_color":
            contrast = 0.
            for i, side in enumerate((left, right)):
                diff = (candidates(side)-self.flank_steps[:, :, i, None]).norm(dim=-1)
                length = self.flank_length
                sharp = self.flank_sharp[:, :, i, None]
                strength_i = self.flank_steps[:, :, i, None].norm(dim=-1)
                sharp_cost = (diff-.018).relu()/(strength_i+.12)
                gradient_cost = (diff/length-.018).relu()/(strength_i/length+.12)
                contrast = contrast+.5*torch.lerp(gradient_cost, sharp_cost, sharp)
            contrast = contrast*(strength+.12)
        color = (candidates(colors)-self.stroke_color.unsqueeze(-2)).norm(dim=-1)
        distance = (self.stroke_position.unsqueeze(-2)-lab.new_tensor(self.stroke_offsets)).abs()
        raw = .44*(distance-.5).relu().square().sum(-1)+.70*contrast/(strength+.12)+.28*color/(.14+.5*strength)
        # Prefer the same displacement along locally connected stroke segments.
        visible = raw.masked_fill(~self.stroke_valid, .94)
        total, support = raw, torch.zeros_like(mass)
        for peer, strength in self.group_peers:
            peer, strength = peer[:, ::2]//2, strength[:, ::2]
            weight = strength*(mass.gather(1, peer)/mass.clamp_min(1e-6)).clamp_max(1)
            total = total+weight[..., None]*visible.gather(1, peer[..., None].expand_as(raw))
            support = support+weight
        cost = total/(1+support)[..., None]
        if self.experiment == "shared_stroke":
            cost, mass = self.share_strokes(cost, mass)
        with torch.no_grad():
            affinity = (-cost/.14).exp()*self.stroke_valid
            plan = affinity/(affinity.sum(-1, keepdim=True)+math.exp(-.94/.14))
        return ((cost*plan).sum(-1)*mass+.94*(1-plan.sum(-1))*mass).sum(-1), mass.sum(-1)

    def share_strokes(self, cost, mass):
        # Agree on a center for repeated directions of the same stroke, without limiting cell occupancy.
        n = len(COMPASS)
        with torch.no_grad():
            position = self.stroke_position.unflatten(1, (-1, n))
            step = self.stroke_step.unflatten(1, (-1, n))
            color = self.stroke_color.unflatten(1, (-1, n))
            separation = (position.unsqueeze(-2)-position.unsqueeze(-3)).square().sum(-1)
            color_diff = (color.unsqueeze(-2)-color.unsqueeze(-3)).square().sum(-1)
            signed = F.cosine_similarity(step.unsqueeze(-2), step.unsqueeze(-3), dim=-1).relu()
            normal = F.normalize(step.new_tensor(COMPASS), dim=-1)
            normal_agreement = (normal @ normal.T).abs()
            strength = mass.unflatten(1, (-1, n))
            overlap = (signed*(-separation/.35**2-color_diff/.12**2).exp()
                       *normal_agreement.masked_fill(torch.eye(n, device=mass.device, dtype=torch.bool), 0))
            votes = overlap*(strength.unsqueeze(-2)/strength.unsqueeze(-1).clamp_min(1e-6)).clamp_max(1)
        raw = cost.unflatten(1, (-1, n))
        visible = self.stroke_valid.unflatten(1, (-1, n))
        avg = (raw+votes @ (raw*visible))/(1+votes @ visible.to(raw.dtype))
        effective = strength/(1+votes.sum(-1))
        return avg.flatten(1, 2), effective.flatten(1, 2)

    @torch.no_grad()
    def allocate(self, cost, mass):
        affinity = (-cost/.14).exp()*self.allowed
        dust = math.exp(-.94/.14)
        cap = .85
        idx = self.index.flatten(1)
        column = cost.new_ones((len(cost), self.slots))
        for _ in range(5):
            row = mass/(dust+(affinity*column.gather(1, idx).reshape_as(affinity)).sum(-1))
            load = self.scatter(row[..., None]*affinity)
            column = cap/load.clamp_min(cap)
        row = mass/(dust+(affinity*column.gather(1, idx).reshape_as(affinity)).sum(-1))
        plan = row[..., None]*affinity*column.gather(1, idx).reshape_as(affinity)
        clip = cap/self.scatter(plan).clamp_min(cap)
        plan *= clip.gather(1, idx).reshape_as(plan)
        return plan, (mass-plan.sum(-1)).clamp_min(0)

    def __call__(self, small_lab):
        delta, center, track = [], [], []
        for i, (dy, dx) in enumerate(COMPASS):
            other = neighbor(small_lab, (dy, dx))
            length = math.hypot(dy, dx)
            step = (other-small_lab)/length
            valid = self.slot_valid[..., i]
            delta.append(step)
            center.append((small_lab+other)*.5)
            track.append(continuation(step, valid, (-dx, dy)))
        delta = torch.stack(delta, -2).flatten(1, 3)
        center = torch.stack(center, -2).flatten(1, 3)
        track = torch.stack(track, -1).flatten(1)
        idx = self.index.flatten(1)
        batch, links, options = self.index.shape
        gathering = idx[..., None].expand(-1, -1, 3)
        to_edge = delta.gather(1, gathering).reshape(batch, links, options, 3)
        to_color = center.gather(1, gathering).reshape_as(to_edge)
        diff = (to_edge*self.sign[..., None]-self.steps.unsqueeze(-2)).norm(dim=-1)
        c_step = .70*(diff-.018).relu()/(self.magnitude+.12)
        c_color = .28*(to_color-self.center.unsqueeze(-2)).norm(dim=-1)/(.14+.5*self.magnitude)
        c_track = .10*(self.support[..., None]-track.gather(1, idx).reshape_as(self.index)).relu()
        base = self.geometry+c_step+c_color
        with torch.no_grad():
            # Use individual matches for surface relief; use grouped matches for the match loss.
            plan, _ = self.allocate(base+c_track, self.mass)
            supported = 1.7*self.scatter(plan*(-c_step-c_color).exp())
        match_step = c_step
        if self.experiment == "edge_color":
            endpoint_diff = (to_edge*(self.link_length*self.sign)[..., None]
                             -(self.steps.unsqueeze(-2)*self.source_length[..., None])).norm(dim=-1)
            endpoint_cost = .70*(endpoint_diff-.018).relu()/(self.magnitude*self.source_length+.12)
            match_step = torch.lerp(c_step, endpoint_cost, self.sharp[..., None])
        cost, mass = self.grouped_cost(self.grid_geometry+match_step+c_color)
        stroke_mass = (mass*self.ridge_weight).unflatten(1, (-1, 2)).sum(-1)
        edge_mass = mass*(1-self.ridge_weight)
        plan, missed = self.allocate(cost, edge_mass)
        if self.experiment == "feasible":
            recovery = self.recover_edges(plan, missed)
            plan = plan+recovery
            missed = missed-recovery.sum(-1)
        stroke_loss, stroke_kept = self.stroke_match(small_lab, stroke_mass)
        match = (cost*plan).sum((1, 2))+.94*missed.sum(-1)+stroke_loss
        total_mass = edge_mass.sum(-1)+stroke_kept if self.experiment == "shared_stroke" else mass.sum(-1)
        forward = match/total_mass.clamp_min(1)

        valid = self.slot_valid.flatten(1)
        edges = valid.sum(-1).clamp_min(1)
        residual = delta-self.surface_steps
        distance = (residual.square().sum(-1)+.01**2).sqrt()-.01
        # Nearby structure alone does not excuse an unsupported output transition.
        relief = supported.clamp(0, 1)*self.surface_evidence
        trust = (1-relief)*valid
        return forward, (distance*trust).sum(-1)/(.12*edges)


def soft_histogram(lab, weight):
    # Extend +a and -b by one bin while keeping the old .19 bin spacing.
    bins = BINS
    lower, span = (0, -.95, -1.14), (1, 2.09, 2.09)
    extent = lab.new_tensor(bins)-1
    unit = (lab-lab.new_tensor(lower))/lab.new_tensor(span)
    point = unit.clamp(0, 1)*extent
    lo = point.floor().long()
    pos = torch.arange(2, device=lab.device)
    off = torch.cartesian_prod(pos, pos, pos)
    indices = (lo.unsqueeze(-2)+off).minimum(extent.long())
    fraction = point-lo
    soft = torch.where(off.bool(), fraction.unsqueeze(-2), 1-fraction.unsqueeze(-2)).prod(-1)
    index = (indices[..., 0]*bins[1]+indices[..., 1])*bins[2]+indices[..., 2]
    hist = lab.new_zeros(*weight.shape[:-1], math.prod(bins))
    return hist.scatter_add_(-1, index.flatten(-2), (soft*weight[..., None]).flatten(-2)).movedim(-1, 1)


def histogram_windows(hist, size, stride=6):
    h, w = hist.shape[-2:]
    kh, kw = min(size, h), min(size, w)
    across = F.avg_pool2d(hist, (1, kw), stride=(1, stride))
    if (w-kw) % stride:
        across = torch.cat((across, hist[..., -kw:].mean(-1, keepdim=True)), -1)
    pooled = F.avg_pool2d(across, (kh, 1), stride=(stride, 1))
    if (h-kh) % stride:
        pooled = torch.cat((pooled, across[..., -kh:, :].mean(-2, keepdim=True)), -2)
    return pooled


class SourceLoss:
    @torch.no_grad()
    def __init__(self, lab, valid_image, regional_target, experiment=None):
        self.structure = StructureTarget(lab, valid_image, regional_target, experiment)
        self.cells = split_cells(lab.movedim(-1, 1))
        self.valid = split_cells(valid_image).squeeze(-1)
        self.fraction = self.valid.float().mean(-1, keepdim=True)
        self.hist = soft_histogram(self.cells, self.valid.float()/SCALE**2)

    def candidate_loss(self, candidate_lab, membership):
        distance = (candidate_lab.unsqueeze(-2)-self.cells.unsqueeze(-3)).norm(dim=-1)
        nearest = distance.amin(-2)
        pixels = self.valid.sum((1, 2, 3)).clamp_min(1)
        ordinary = (nearest*self.valid).sum((1, 2, 3))/pixels
        support = self.structure.color_support
        mass = support.sum((1, 2, 3))
        edges = (nearest*support).sum((1, 2, 3))/mass.clamp_min(1e-6)
        cover = .50*ordinary+.50*torch.where(mass > 0, edges, ordinary)
        compact = (distance*membership).sum((1, 2, 3, 4))/pixels
        return cover, compact

    def __call__(self, lab):
        found, clean = self.structure(lab)
        distance = (lab.unsqueeze(-2)-self.cells).norm(dim=-1).masked_fill(~self.valid, torch.inf)
        gamut = (distance.amin(-1)-.035).relu().mean((1, 2))
        hist = soft_histogram(lab.unsqueeze(-2), self.fraction)
        distributed = 0.
        for size in (9, 15):
            a, b = (histogram_windows(t, size) for t in (hist, self.hist))
            a, b = ((x/x.sum(1, keepdim=True).clamp_min(1e-8)+1e-6).sqrt() for x in (a, b))
            distributed = distributed+.25*(a-b).square().sum(1).mean((1, 2))
        return dict(match=found, surface=clean, gamut=gamut, distributed=distributed)


def region_mean(field, weight):
    return (field*weight).sum()/weight.sum().clamp_min(1)


def line_swap(rgb, rng):
    """Two references share area pixels; only the underlying connected path changes."""
    p = F.avg_pool2d(rgb, SCALE)
    b, _, h, w = p.shape
    rand = lambda *shape: torch.rand(*shape, device=rgb.device, generator=rng)
    background = .50*p+.50*p.mean((2, 3), keepdim=True)
    # Draw both lighter and darker structures, retaining the source hue.
    ink = torch.where(rand(b, 1, 1, 1) < .5, .18*background, .82+.18*background)
    y = torch.arange(h*SCALE, device=rgb.device)[None, :, None]
    x = torch.arange(w*SCALE, device=rgb.device)[None, None, :]
    slope = (rand(b, 1, 1)*.58+.18)*torch.where(rand(b, 1, 1) < .5, -1, 1)
    phase = rand(b, 1, 1)*SCALE
    span = w//4*SCALE
    line = ((y-(h*SCALE-1)/2)*slope+x.new_tensor(w*SCALE/2, dtype=rgb.dtype)+phase).round()
    one, two = x == line-span/2, x == line+span/2
    # Repack the same ink count near each cell center, leaving the cells disconnected.
    order = rgb.new_tensor([[12, 6, 7, 13], [8, 0, 1, 9], [10, 2, 3, 11], [14, 4, 5, 15]])
    order = order.tile(h, w)[None, None]
    u = lambda t: F.interpolate(t, scale_factor=SCALE, mode="nearest")
    a, c = one[:, None], two[:, None]
    na, nc = F.avg_pool2d(a.float(), SCALE)*SCALE**2, F.avg_pool2d(c.float(), SCALE)*SCALE**2
    xa = torch.where(a | (order < u(nc)), u(ink), u(background))
    xb = torch.where(c | (order < u(na)), u(ink), u(background))
    # Keep only the main crossing per row so secondary diagonal touches don't widen it.
    low_a, low_b = ((mask > 0) & (mask >= mask.amax(-1, keepdim=True)) for mask in (na, nc))
    pa, pb = torch.where(low_a, ink, background), torch.where(low_b, ink, background)
    # Include both orientations without altering the paired area.
    rotate = rand(b, 1, 1, 1) < .5
    xa, xb, pa, pb = (torch.where(rotate, v.transpose(-1, -2), v) for v in (xa, xb, pa, pb))
    return xa, xb, pa, pb


class MetricTraining:
    def __init__(self, device, amp, seed, *, counterfactual_pixels=None, center_color=False):
        self.net = CrossResolutionMetric(center_color=center_color).to(device, memory_format=torch.channels_last)
        self.optim = torch.optim.AdamW(self.net.parameters(), lr=4e-4, weight_decay=.01)
        self.rng = torch.Generator(device=device).manual_seed(seed+9000)
        self.steps, self.amp = 0, amp
        self.counterfactual_pixels = counterfactual_pixels

    def load(self, state, *, initializing=False):
        rng_state = state["metric_rng"]
        if rng_state.numel() == self.rng.get_state().numel():
            self.rng.set_state(rng_state)
        elif not initializing:
            raise ValueError("Resume the loss network on the same device type as the checkpoint.")
        self.net.load_state_dict(state["metric"])
        self.optim.load_state_dict(state["metric_optimizer"])
        self.steps = state["metric_steps"]

    def state(self):
        return dict(metric=self.net.state_dict(), metric_optimizer=self.optim.state_dict(),
                    metric_rng=self.rng.get_state(), metric_steps=self.steps)

    def encode(self, rgb, *, high=False, return_cells=False):
        with torch.autocast(rgb.device.type, dtype=torch.bfloat16, enabled=self.amp):
            return self.net(rgb.contiguous(memory_format=torch.channels_last), high=high, return_cells=return_cells)

    def center_distance(self, cells, source, color):
        with torch.autocast(color.device.type, dtype=torch.bfloat16, enabled=self.amp):
            return self.net.center_distance(cells, source, color)

    def counterfactual_loss(self, rgb, rendered):
        b, _, h, w = rendered.shape
        device = rendered.device
        rand = lambda *shape: torch.rand(*shape, device=device, generator=self.rng)
        low, high = self.counterfactual_pixels
        counts = torch.randint(low, high+1, (b, 1), device=device, generator=self.rng)
        indices = rand(b, h*w).topk(high).indices
        used = torch.arange(high, device=device)[None, :] < counts
        perturbed = rendered.lerp(rand(*rendered.shape), .10+.20*rand(b, 1, h, w))
        if self.net.center is not None:
            with torch.no_grad():
                _, cells = self.encode(rgb, high=True, return_cells=True)
            batch = torch.arange(b, device=device)[:, None]
            cells = cells.flatten(1, 2)[batch, indices]
            source = split_cells(rgb).flatten(1, 2)[batch, indices]
            clean, changed = (im.movedim(1, -1).flatten(1, 2)[batch, indices] for im in (rendered, perturbed))
            delta = self.center_distance(cells, source, clean)-self.center_distance(cells, source, changed)
            return ((F.softplus(delta)*used).sum(1, keepdim=True)/counts).mean()
        mask = torch.zeros((b, h*w), device=device, dtype=torch.bool).scatter_(
            1, indices, used).view(b, 1, h, w)
        edited = torch.where(mask, perturbed, rendered)
        ref = self.encode(rgb, high=True)
        distance = self.net.distance
        delta = distance(ref, self.encode(rendered))-distance(ref, self.encode(edited))
        return ((F.softplus(delta)*mask).sum((2, 3))/counts).mean()

    def update(self, rgb, generated):
        self.net.requires_grad_(True)
        self.optim.zero_grad(set_to_none=True)
        enc, dist = self.encode, self.net.distance
        u = lambda t: F.interpolate(t, scale_factor=SCALE, mode="nearest")
        # Rotate crop origin deterministically so Y and X still cover the same source cells.
        source = rgb
        h, w = rgb.shape[-2:]
        top, left = (self.steps*7 % (h//SCALE-23))*SCALE, (self.steps*13 % (w//SCALE-23))*SCALE
        rgb = rgb[:, :, top:top+96, left:left+96]
        small = F.avg_pool2d(rgb, SCALE)
        rand = lambda *shape: torch.rand(*shape, device=rgb.device, generator=self.rng)
        xa, xb, pa, pb = line_swap(rgb, self.rng)
        lines = ((pa-pb).abs().amax(1, keepdim=True) > .01).float()
        lines = F.max_pool2d(lines, 3, stride=1, padding=1)
        ea, eb = enc(pa), enc(pb)
        ra, rb = enc(xa, high=True), enc(xb, high=True)
        good_a, good_b = dist(ra, ea), dist(rb, eb)
        bad_a, bad_b = dist(ra, eb), dist(rb, ea)
        line_loss = region_mean(.5*((.08+good_a-bad_a).relu()+(.08+good_b-bad_b).relu()), lines)

        # On patches already representable by area, add labeled specks or over-smoothing.
        residual = (rgb-u(small)).abs().amax(1, keepdim=True)
        trusted = (1-F.max_pool2d(residual, SCALE)/.12).clamp(0, 1)
        noise = (rand(*small.shape) < .5)*2.-1.
        specks = (rand(*small[:, :1].shape) < .08).float()
        soft = F.avg_pool2d(F.pad(small, (1,)*4, mode="replicate"), 3, stride=1)
        bad = torch.where(rand(small.shape[0], 1, 1, 1) < .5, (small+.28*specks*noise).clamp(0, 1), soft)
        changed = (small-bad).abs().mean(1, keepdim=True)
        real = enc(rgb, high=True)
        direct = enc(small)
        exact_error = dist(real, direct)
        real_loss = region_mean((.30*changed+exact_error-dist(real, enc(bad))).relu(), trusted*(changed > .008))
        view = generated.detach()[:, :, top//SCALE:top//SCALE+24, left//SCALE:left//SCALE+24]
        # Keep the response to identical pixel content aligned across resolutions.
        invariant = .5*(dist(direct, enc(u(small), high=True)).mean()+dist(enc(view), enc(u(view), high=True)).mean())
        total = line_loss+2*real_loss+invariant+.25*region_mean(exact_error, trusted)
        total.backward()
        extra = {}
        if self.counterfactual_pixels is not None:
            # Release the anchor activations before running the full-crop comparisons.
            cf = self.counterfactual_loss(source, generated.detach())
            cf.backward()
            extra["metric_counterfactual"] = cf.detach()
            total = total.detach()+cf.detach()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1., error_if_nonfinite=True)
        self.optim.step()
        self.steps += 1
        self.net.requires_grad_(False)
        return dict(metric_fit=total.detach(), metric_rank=line_loss.detach(), metric_real=real_loss.detach(),
                    metric_invariance=invariant.detach(), **extra)

    def generator_loss(self, rgb, image):
        parts = self.update(rgb, image)
        use_center = self.net.center is not None
        with torch.no_grad():
            ref = self.encode(rgb, high=True, return_cells=use_center)
        if use_center:
            ref, cells = ref
        distance = self.net.distance(ref, self.encode(image)).mean()
        if use_center:
            color = self.center_distance(cells, split_cells(rgb), image.movedim(1, -1)).mean()
            parts.update(metric_context_distance=distance.detach(), metric_center_distance=color.detach())
            distance = distance+.5*color
        return distance, parts


def training_loss(net, rgb, amp, metric=None, experiment=None):
    with torch.autocast(rgb.device.type, dtype=torch.bfloat16, enabled=amp):
        if rgb.is_cuda and torch.is_grad_enabled():
            outputs = checkpoint(net, rgb, return_aux=True, use_reentrant=False)
        else:
            outputs = net(rgb, return_aux=True)
        image, lab, valid, candidate_lab, membership, evidence = outputs
    source = SourceLoss(lab, valid, evidence, experiment)
    cover, compact = source.candidate_loss(candidate_lab, membership)
    raw = source(rgb_to_lab(image))
    raw.update(candidate_cover=cover, candidate_compact=compact)
    terms = {key: value.mean() for key, value in raw.items()}
    diagnostics = {}
    if metric is not None:
        terms["metric_distance"], diagnostics = metric.generator_loss(rgb, image.movedim(-1, 1).float())
    weighted = {key: weight*terms[key] for key, weight in LOSS_WEIGHTS.items() if key in terms}
    return sum(weighted.values()), terms | diagnostics | {f"weighted/{key}": value for key, value in weighted.items()}


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--reindex", action="store_true", help="Rebuild pixel4x_index.json after changing the datasets.")
    p.add_argument("--index-only", action="store_true", help="Prepare the dataset index and exit.")
    p.add_argument("--run-dir", type=Path, default=TRAIN_RUN)
    p.add_argument("--steps", type=int, help="Total optimizer steps. Default: 5000 for the baseline, one source pass for other runs.")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--preview-source", type=Path, nargs="+",
                   help="Export full-image previews at selected checkpoint steps.")
    p.add_argument("--preview-every", type=int, default=1000,
                   help="Preview interval in steps, a multiple of --save-every.")
    p.add_argument("--val-crops", type=int, default=0, help="Optional crop validation from separate files in the three external datasets.")
    p.add_argument("--artwork-weight", type=int, default=1, help="Artworks per cycle alongside 4 faces, 8 pristine and 16 DIV2K crops.")
    p.add_argument("--holdout-artwork", choices=ARTWORKS, action="append", default=["1.png"],
                   help="Exclude an additional evaluation artwork; 1.png is always held out.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-from", type=Path, help="Start a new generator continuation from these weights.")
    p.add_argument("--experiment", choices=EXPERIMENTS,
                   help="Run one comparison without the learned loss. Requires a separate --run-dir.")
    p.add_argument("--metric-counterfactual", action="store_true",
                   help="Train the loss network from scratch with additional local ranking on generated output.")
    p.add_argument("--counterfactual-pixels", type=int, nargs=2, metavar=("MIN", "MAX"),
                   help="Inclusive edited-pixel range per crop (64 256 for the baseline, 4 32 for other runs).")
    p.add_argument("--metric-center-color", action="store_true", help="Rank edits with a separate per-cell color head.")
    args = p.parse_args()
    baseline = args.run_dir.resolve() == TRAIN_RUN
    default_pixels = BASELINE_COUNTERFACTUAL_PIXELS if baseline else (4, 32)
    counterfactual_pixels = tuple(args.counterfactual_pixels or default_pixels)
    if baseline:
        if args.experiment or counterfactual_pixels != BASELINE_COUNTERFACTUAL_PIXELS:
            p.error("Use a separate --run-dir to compare against the baseline settings.")
        args.metric_counterfactual = args.metric_center_color = True
        if args.steps is None:
            args.steps = 5000
    if args.metric_center_color and not args.metric_counterfactual:
        p.error("--metric-center-color requires --metric-counterfactual.")
    if not 1 <= counterfactual_pixels[0] <= counterfactual_pixels[1] <= (CROP//SCALE)**2:
        p.error("Invalid --counterfactual-pixels range for the training crop.")
    if args.experiment and args.metric_counterfactual:
        p.error("--experiment disables the learned loss and cannot be combined with --metric-counterfactual.")
    if args.preview_source:
        if args.preview_every < 1 or args.save_every < 1 or args.preview_every % args.save_every:
            p.error("Previews require --preview-every divisible by --save-every.")
        if any(not path.is_file() for path in args.preview_source):
            p.error("A preview source image is missing.")
    if args.resume and args.init_from is not None:
        p.error("--resume and --init-from cannot be combined.")
    if args.init_from is not None and not args.init_from.is_file():
        p.error(f"Missing checkpoint: {args.init_from}")
    if not (args.experiment or args.metric_counterfactual or args.resume or args.index_only) and not METRIC_INIT.is_file():
        p.error(f"Missing loss network initialization: {METRIC_INIT}")
    if ((args.steps is not None and args.steps < 1) or min(args.batch_size, args.save_every) < 1
            or min(args.workers, args.val_crops, args.artwork_weight) < 0):
        p.error("Invalid training counts.")
    try:
        train_groups, index_hash = load_index(args.data_root.resolve(), args.reindex)
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
    if args.index_only:
        return
    holdout = sorted({f"original_png/{name}" for name in args.holdout_artwork})
    train_groups["artworks"] = [item for item in train_groups["artworks"] if item[0] not in holdout]
    if not train_groups["artworks"] and args.artwork_weight:
        p.error("No artworks left to sample; set --artwork-weight 0 to skip the group.")
    print(f"Held out from training: {', '.join(holdout)}", flush=True)
    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        p.error("CUDA unavailable.")
    amp = cuda and torch.cuda.is_bf16_supported()
    weights = dict(faces=4, pristine_images=8, DIV2K_LR=16, artworks=args.artwork_weight)
    val_groups = {}
    if args.val_crops:
        for name in DATASETS:
            entries = train_groups[name]
            if len(entries) < 2:
                p.error(f"Need at least two eligible {name} images for crop validation.")
            i = random.Random(f"{args.seed}:val:{name}").randrange(len(entries))
            val_groups[name] = [entries[i]]
            train_groups[name] = entries[:i]+entries[i+1:]
    split = dict(index=index_hash, weights=weights, validation=bool(args.val_crops), holdout_artworks=holdout)
    cycles = max(math.ceil(len(train_groups[name])/n) for name, n in weights.items() if n)
    cover_steps = math.ceil(cycles*sum(weights.values())/args.batch_size)
    steps = args.steps or cover_steps
    kind = MODEL_KINDS[BASE_ACTIVATION]
    model_options = BASE_MODEL_OPTIONS.copy()
    if args.experiment == "split_pair":
        model_options["pair_split"] = (0.8, 2.0)
    if args.experiment == "link_net":
        model_options["link_tokens"] = True
    run_dir = args.run_dir
    last = run_dir/"last.pt"
    if last.exists() != args.resume:
        p.error(f"{last} {'already exists; use --resume or a new --run-dir' if last.exists() else 'is missing'}.")
    torch.manual_seed(args.seed)
    net = JointModel(**model_options).to(args.device, memory_format=torch.channels_last)
    peak = 1e-4 if args.init_from else 2e-4
    groups = [dict(params=[*net.structure.parameters(), *net.color.parameters()], lr=peak, peak=peak),
              dict(params=net.layout.parameters(), lr=2*peak, peak=2*peak)]
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    metric = None if args.experiment else MetricTraining(
        args.device, amp, args.seed, counterfactual_pixels=counterfactual_pixels if args.metric_counterfactual else None,
        center_color=args.metric_center_color)
    if metric is not None and not (args.resume or args.metric_counterfactual):
        metric.load(torch.load(METRIC_INIT, map_location="cpu", weights_only=True), initializing=True)
    start = 0
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if (state.get("kind"), state.get("scale"), state.get("split"), state.get("batch_size"), state.get("seed")) != (
                kind, SCALE, split, args.batch_size, args.seed):
            p.error(f"Checkpoint architecture, input split, seed or batch size does not match: {last}")
        previous_options = state.get("model_options", {}).copy()
        if previous_options.pop("variant", "baseline") != "baseline" or previous_options != model_options:
            p.error(f"Checkpoint model options do not match: {last}")
        loss_weights = {k: v for k, v in LOSS_WEIGHTS.items() if metric is not None or k != "metric_distance"}
        if state.get("metric_counterfactual", False) != args.metric_counterfactual:
            p.error(f"Resume with the original --metric-counterfactual setting: {last}")
        if state.get("metric_center_color", False) != args.metric_center_color:
            p.error(f"Resume with the original --metric-center-color setting: {last}")
        if args.metric_counterfactual and state.get("counterfactual_pixels", (4, 32)) != counterfactual_pixels:
            p.error(f"Resume with the original --counterfactual-pixels range: {last}")
        if (state.get("loss_weights"), state.get("experiment"), "metric" in state) != (
                loss_weights, args.experiment, metric is not None):
            p.error(f"Checkpoint does not use the current baseline losses: {last}; use --init-from to start a new run.")
        if metric is not None:
            try:
                metric.load(state)
            except ValueError as exc:
                p.error(str(exc))
        net.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
    elif args.init_from is not None:
        state = torch.load(args.init_from, map_location="cpu", weights_only=True)
        if (state.get("kind"), state.get("scale"), state.get("model_options")) != (kind, SCALE, model_options):
            p.error(f"Incompatible generator initialization: {args.init_from}")
        net.load_state_dict(state["model"], strict=True)
        print(f"Initialize generator at step {state['step']} from {args.init_from}", flush=True)
        del state
    else:
        print(f"Initialize {SCALE}x generator from random weights (seed {args.seed})", flush=True)
    print("Match target: grid crossings and thin stroke centers", flush=True)
    loss_weights = {k: v for k, v in LOSS_WEIGHTS.items() if metric is not None or k != "metric_distance"}
    if args.experiment:
        print(f"Experiment: {args.experiment} | learned loss disabled", flush=True)
    if args.metric_counterfactual:
        low, high = counterfactual_pixels
        print(f"Learned loss: local counterfactual ranking ({low}–{high} cells, 10%–30% RGB mix)", flush=True)
    if args.metric_center_color:
        print("Metric ranking: center-color head only | generator metric: context + 0.5 * center color", flush=True)
    if "pair_split" in model_options:
        print(f"Pairwise decomposition scales (bias, interaction): {model_options['pair_split']}", flush=True)
    print("Fixed loss weights: " + " ".join(f"{k}={w:g}" for k, w in loss_weights.items()), flush=True)
    if start >= steps:
        print(f"Already at step {start}: {last}", flush=True)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    sampler = MixedSampler(train_groups, weights, start*args.batch_size, steps*args.batch_size, args.seed)
    train = DataLoader(Crops(args.data_root, train_groups, args.seed, True), sampler=sampler,
                       batch_size=args.batch_size, num_workers=args.workers, pin_memory=cuda)
    if args.val_crops:
        names = tuple(val_groups)
        val = DataLoader(Crops(args.data_root, val_groups, 10_000+args.seed, False),
                         sampler=[(names[i % len(names)], 0, i) for i in range(args.val_crops)],
                         batch_size=args.batch_size, pin_memory=cuda)
    planned = sampler.counts(steps*args.batch_size)
    for name, count in planned.items():
        size = len(train_groups[name])
        print(f"{name}: {size:,} files | {count:,} planned crops | {min(count, size):,} unique", flush=True)
    print(f"Batch={args.batch_size} | workers={args.workers} | BF16={amp} | {start}/{steps} steps "
          f"(full coverage: {cover_steps:,})", flush=True)

    def run(batch, *, train_step):
        rgb = (batch.to(args.device, non_blocking=True).float()/255).contiguous(memory_format=torch.channels_last)
        return training_loss(net, rgb, amp, metric if train_step else None, args.experiment)

    warmup = min(200, steps//20)
    sums, count = {}, 0
    for step, batch in enumerate(train, start+1):
        net.train()
        t = (step-warmup-1)/max(1, steps-warmup-1)
        rate = step/warmup if step <= warmup else .10+.45*(1+math.cos(math.pi*t))
        for group in optimizer.param_groups:
            group["lr"] = group["peak"]*rate
        optimizer.zero_grad(set_to_none=True)
        loss, parts = run(batch, train_step=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        values = dict(loss=loss, **parts)
        with torch.no_grad():
            sums = {key: sums.get(key, 0)+value.detach() for key, value in values.items()}
        del loss, parts, values
        count += 1
        if step == start+1 or step % args.save_every == 0 or step == steps:
            means = {key: value/count for key, value in zip(sums, torch.stack(tuple(sums.values())).tolist())}
            message = f"mean[{count}] " + " ".join(f"{key}={value:.6f}" for key, value in means.items() if "/" not in key)
            message += " | weighted " + " ".join(f"{key.split('/')[1]}={value:.6f}"
                                                   for key, value in means.items() if key.startswith("weighted/"))
            sums, count = {}, 0
            if args.val_crops:
                net.eval()
                with torch.inference_mode():
                    score = sum(run(batch, train_step=False)[0]*len(batch) for batch in val)/args.val_crops
                message += f" val_base={float(score):.4f}"
            save_checkpoint(last, dict(kind=kind, scale=SCALE, step=step, split=split, seed=args.seed, batch_size=args.batch_size,
                                        model_options=model_options, loss_weights=loss_weights, experiment=args.experiment,
                                        metric_counterfactual=args.metric_counterfactual,
                                        metric_center_color=args.metric_center_color,
                                        counterfactual_pixels=counterfactual_pixels,
                                        model=net.state_dict(), optimizer=optimizer.state_dict(),
                                        **(metric.state() if metric is not None else {})))
            print(f"{step}/{steps} | {message} | {last}", flush=True)
            if args.preview_source and (step % args.preview_every == 0 or step == steps):
                output = PROJECT/"test_full_image"/"results"/run_dir.name/f"step_{step:05d}"
                optimizer.zero_grad(set_to_none=True)
                if cuda:
                    torch.cuda.empty_cache()
                subprocess.run([sys.executable, "-u", str(PROJECT/"test.py"), "--checkpoint", str(last),
                                "--output-dir", str(output), "--device", args.device, "--no-clarity",
                                "--source", *(str(p) for p in args.preview_source)], check=True)


if __name__ == "__main__":
    main()
