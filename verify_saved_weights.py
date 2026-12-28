"""Run with the torch_cuda Python. No training or output file writes."""
from pathlib import Path
import sys, types
import torch
root = Path(__file__).resolve().parent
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
    assert (root/file).read_bytes() == (root.parents[1]/file).read_bytes()
    checkpoint = torch.load(root/file,map_location='cpu',weights_only=True)
    net.load_state_dict(checkpoint['state_dict'],strict=True)
    dataset = loader(base_dir=str(root.parents[1]/'data'/name)+'/', mode='test')
    image, mask, size, ident = dataset[0]
    with torch.inference_mode():
        pred = net.model(image.unsqueeze(0).cuda())
    assert torch.isfinite(pred).all() and pred.shape[-2:]==image.shape[-2:]
    print(name,checkpoint['epoch'],len(checkpoint['state_dict']),ident,pred.shape,'PASS')
