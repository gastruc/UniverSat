"""Run with PYTHONPATH=src python -m unittest discover -s tests."""
import unittest
from unittest.mock import patch

import torch

from models.networks.encoder import UniversalPatchEncoder as upe
from models.networks.encoder.utils.utils_ViT import Mlp


class InferenceTests(unittest.TestCase):
    def test_patch_order_and_partial_edges(self):
        for h, w, sub in [(8, 12, 2), (9, 13, 2), (8, 12, 3)]:
            x = torch.arange(2 * 3 * 2 * h * w * 2).reshape(2, 3, 2, h, w, 2)
            patches = []
            for image in x:
                for i in range(0, h - 3, 4):
                    for j in range(0, w - 3, 4):
                        tiles = [
                            image[:, :, i+a:i+a+sub, j+b:j+b+sub].flatten(2, 3)
                            for a in range(0, 5 - sub, sub)
                            for b in range(0, 5 - sub, sub)
                        ]
                        patches.append(torch.stack(tiles, dim=2))
            torch.testing.assert_close(upe.to_scale(x, 4, 10, sub), torch.stack(patches))

    def test_mixed_wavelength_order(self):
        model = upe.UniversalPatchEncoder()
        x = torch.zeros(1)
        expected = torch.stack([
            model.Encoding_VV, model.spectral_embed(torch.tensor([0.6])),
            model.Encoding_VH, model.spectral_embed(torch.tensor([0.4])),
        ])
        actual = model._spectral_coords(x, ['VV', 0.6, 'VH', 0.4])
        torch.testing.assert_close(actual[0], expected)

    @torch.no_grad()
    def test_axis_chunks(self):
        x = torch.randn(7, 3, 4)
        coords = torch.randn(7, 3, 1)
        with patch.object(upe, '_AXIS_CHUNK_ELEMS', 24):
            result = upe._axis_block(lambda x, coords: x + coords, x, coords)
        torch.testing.assert_close(result, x + coords)

    @torch.no_grad()
    def test_single_oversized_mlp_item(self):
        model = Mlp(64, hidden_features=8, out_features=4).eval()
        x = torch.randn(1, 2**18 + 1, 64)
        torch.testing.assert_close(model(x), model._forward(x))


if __name__ == '__main__':
    unittest.main()
