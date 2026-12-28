"""Infer the last-frame probability map from a five-frame NumPy clip."""
import argparse
from pathlib import Path
import numpy as np
import torch
from . import STGBDNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='.npy array [5,H,W], oldest to newest')
    parser.add_argument('--checkpoint', required=True, type=Path, help='Original STDecNet state_dict or a dict containing state_dict')
    parser.add_argument('--output', required=True, type=Path, help='Output .npy probability map [H,W]')
    parser.add_argument('--normalization', required=True, choices=['nudt-mirsdt', 'irdst', 'none'])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new path')
    if args.output.suffix != '.npy':
        parser.error('--output must end in .npy')
    clip = np.load(args.input, allow_pickle=False).astype(np.float32)
    if clip.ndim != 3 or clip.shape[0] != 5 or not np.isfinite(clip).all():
        parser.error('Input must be a finite [5,H,W] array')
    if args.normalization == 'nudt-mirsdt':
        clip = (clip - 105.4025) / 26.6452
    elif args.normalization == 'irdst':
        clip = clip / 255.0
    height, width = clip.shape[-2:]
    if min(height, width) == 0:
        parser.error('Input spatial dimensions must be nonempty')
    # Match the source loader: normalize first, then pad with zeros.
    target_h, target_w = max(32, (height + 15) // 16 * 16), max(32, (width + 15) // 16 * 16)
    clip = np.pad(clip, ((0, 0), (0, target_h-height), (0, target_w-width)))
    model = STGBDNet().to(args.device).eval()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    if state and all(key.startswith('module.') for key in state):
        state = {key.removeprefix('module.'): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    with torch.inference_mode():
        probability = model(torch.from_numpy(clip)[None, None].to(args.device)).sigmoid()[0, 0, 0, :height, :width]
    if not torch.isfinite(probability).all():
        raise ValueError('Model produced non-finite probabilities')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, probability.cpu().numpy())
    print(f'Saved last-frame probabilities: {args.output} ({height} x {width})')


if __name__ == '__main__':
    main()
