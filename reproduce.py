"""Evaluate archived weights and optionally compare saved predictions."""
import argparse
import hashlib
from pathlib import Path
import sys, types
import torch
root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data', type=Path, default=root.parents[1]/'data')
parser.add_argument('--history', type=Path, default=root.parents[1]/'result')
args = parser.parse_args()
expected = {
    'NUDT-SIRST': (664, '12b537903b92dc061a2f50bb159350a05482e5081b11378438c73db3a6ad6f93'),
    'IRSTD-1K': (201, '10378157fd2d6e683e81663a47cc8f1d08e04cdc571dab9e65abd7c240ce88e9'),
}
for name in ['model','model.SDecNet','utils']:
    mod = types.ModuleType(name)
    mod.__path__ = [str(root / name.replace('.','/'))]
    sys.modules[name] = mod
from model.SDecNet.segmentation import SGBDNet
from utils.datasets import NUDTSIRSTSetLoader, IRSTD1KSetLoader
torch.set_num_threads(1)
net = torch.nn.Module()
net.model = SGBDNet().cuda().eval()
for name, loader in [('NUDT-SIRST',NUDTSIRSTSetLoader),('IRSTD-1K',IRSTD1KSetLoader)]:
    file = Path('best_ckpt') / name / 'best.pth.tar'
    count, digest = expected[name]
    if hashlib.sha256((root/file).read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected checkpoint: {file}')
    checkpoint = torch.load(root/file,map_location='cpu',weights_only=True)
    net.load_state_dict(checkpoint['state_dict'],strict=True)
    dataset = loader(base_dir=str(args.data/name)+'/', mode='test')
    if len(dataset) != count:
        raise ValueError(f'{name}: expected {count} test images, got {len(dataset)}')
    import numpy as np, scipy.io as sio, json
    from evaluation.mIoU import mIoU
    scores=[mIoU(),mIoU()]
    matched=equal=diff=0
    ids=set()
    for i in range(len(dataset)):
        image,mask,size,ident=dataset[i]
        assert ident not in ids
        ids.add(ident)
        with torch.no_grad():
            pred=net.model(image.unsqueeze(0).cuda())[0,0,:size[0],:size[1]].cpu()
        assert torch.isfinite(pred).all()
        truth=mask.reshape(1,1,*mask.shape[-2:])[:,:,:size[0],:size[1]]
        scores[0].update((pred>.5)[None,None],truth)
        path=args.history/name/'mat'/'SDecNet'/(ident+'.mat')
        if path.exists():
            ref=torch.tensor(sio.loadmat(path)['T'].copy()).squeeze()
            assert ref.shape==pred.shape
            scores[1].update((ref>.5)[None,None],truth)
            matched+=1
            n=int(((ref>.5)!=(pred>.5)).sum())
            equal+=int(n==0)
            diff+=n
        if i%100==0:print(name,i,scores[0].get(),flush=True)
    data=dict(dataset=name,epoch=checkpoint['epoch'],images=len(ids),threshold=0.5,pixacc_miou=scores[0].get(),history_count=matched,history_pixacc_miou=scores[1].get() if matched==count else None,same_masks=equal,different_pixels=diff)
    print(data,flush=True)
    (root/(name+'_reproduction.json')).write_text(json.dumps(data,indent=2))
