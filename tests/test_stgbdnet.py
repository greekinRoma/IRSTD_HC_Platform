"""Run with: python -B -m unittest discover -s tests -p test_stgbdnet.py."""
import unittest
import torch
from stgbdnet import STGBDNet


class STGBDNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_checkpoint_and_rectangular_training(self):
        torch.manual_seed(7)
        model = STGBDNet()
        clone = STGBDNet()
        clone.load_state_dict(model.state_dict(), strict=True)
        model.eval()
        clone.eval()
        x = torch.randn(1, 1, 5, 32, 48)
        with torch.no_grad():
            a, b = model(x), clone(x)
        self.assertEqual(tuple(a.shape), (1, 1, 1, 32, 48))
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        before = model.multi_model.origin[0].weight.detach().clone()
        logits = model(torch.randn(2, 1, 5, 32, 48))
        target = (torch.rand_like(logits) > .95).float()
        pred = logits.sigmoid()
        intersection = (pred * target).sum()
        loss = 1 - (intersection + 1) / (pred.sum() + target.sum() - intersection + 1)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
        optimizer.step()
        self.assertFalse(torch.equal(before, model.multi_model.origin[0].weight))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            STGBDNet(num_frame=4)
        model = STGBDNet()
        for shape in [(1, 1, 4, 32, 32), (1, 1, 32, 32), (1, 1, 5, 31, 32)]:
            with self.assertRaises(ValueError):
                model(torch.zeros(shape))


if __name__ == '__main__':
    unittest.main()
