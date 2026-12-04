"""Run the trained 4x RGB model and save a full-image preview."""

import argparse
from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F

from model import LEGACY_MODEL_OPTIONS, MODEL_KINDS, SCALE, JointModel, padding
from train import BASELINE_CHECKPOINT, PROJECT, read_image


def correct_clarity(rgb):
    rgb = rgb.float().clamp(0, 1)
    luma = (rgb * rgb.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]).sum(1, keepdim=True)
    nearby = F.pad(luma, (1,)*4, mode="replicate")
    gaussian = luma.new_tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]])[None, None]/16
    detail = luma - F.conv2d(nearby, gaussian)
    dx = (nearby[..., 1:-1, 2:] - nearby[..., 1:-1, :-2])/2
    dy = (nearby[..., 2:, 1:-1] - nearby[..., :-2, 1:-1])/2
    moments = torch.cat((dx.square(), dy.square(), dx*dy), dim=1)
    xx, yy, xy = F.avg_pool2d(F.pad(moments, (1,)*4, mode="replicate"), 3, stride=1).split(1, dim=1)
    energy = xx + yy
    coherence = torch.hypot(xx - yy, 2*xy)/(energy + 1e-8)
    strength = energy.sqrt()
    # Favor aligned gradients over flat areas and isolated specks.
    delta = (0.8*detail*coherence*strength/(strength + 0.025)).clamp(-8/255, 8/255)
    return rgb + delta.clamp(-rgb.amin(dim=1, keepdim=True), 1-rgb.amax(dim=1, keepdim=True))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, nargs="+", required=True)
    default_checkpoint = BASELINE_CHECKPOINT if BASELINE_CHECKPOINT.is_file() else PROJECT/"weights"/"pixel4x_5000.pt"
    p.add_argument("--checkpoint", type=Path, default=default_checkpoint)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--clarity", action=argparse.BooleanOptionalAction, default=True,
                   help="Adjust local luminance contrast before nearest-neighbor export (enabled by default).")
    args = p.parse_args()
    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        p.error("CUDA unavailable.")
    if not args.checkpoint.is_file() or any(not path.is_file() for path in args.source):
        p.error("A source image or checkpoint is missing.")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    kind = saved.get("kind")
    activation = next((name for name, version in MODEL_KINDS.items() if version == kind), None)
    if activation is None or saved.get("scale") != SCALE:
        p.error("Use a checkpoint produced by the 4x training script.")
    model_options = LEGACY_MODEL_OPTIONS | saved.get("model_options", {})
    if model_options.pop("variant", "baseline") != "baseline":
        p.error("Load retired architecture experiments with archive/architecture_ablation_01_12/test.py.")
    net = JointModel(activation=activation, **model_options).to(args.device, memory_format=torch.channels_last).eval()
    net.load_state_dict(saved["model"], strict=True)
    amp = cuda and torch.cuda.is_bf16_supported()
    output = args.output_dir or PROJECT/"test_full_image"/"results"/args.checkpoint.parent.name
    output.mkdir(parents=True, exist_ok=True)
    protected = {path.resolve() for path in (*args.source, args.checkpoint)}
    suffix = "_clarity" if args.clarity else ""
    for source in args.source:
        path = output/f"{source.stem}_{SCALE}x_rgb{suffix}.png"
        if path.resolve() in protected:
            p.error(f"Refusing to overwrite an input: {path}")
        rgb = torch.from_numpy(read_image(source).copy()).to(args.device).permute(2, 0, 1)[None].float()/255
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=amp):
            small = net(rgb).movedim(-1, 1)
        if args.clarity:
            small = correct_clarity(small)
        height, width = rgb.shape[-2:]
        left, _, top, _ = padding(height, width)
        preview = F.interpolate(small, scale_factor=SCALE, mode="nearest")
        preview = preview[..., top:top+height, left:left+width].clamp(0, 1).mul(255).round().byte()
        Image.fromarray(preview[0].movedim(0, -1).cpu().numpy()).save(path)
        print(f"step {saved['step']} | {small.shape[-1]}x{small.shape[-2]} | {path}", flush=True)


if __name__ == "__main__":
    main()
