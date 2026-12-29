import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torchvision.transforms import ToTensor

import config as cfg
from src.inference import predict_image
from src.utils import create_writer, load_checkpoint, save_checkpoint, set_seed


class M06Tests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_seed(self):
        def sample():
            set_seed(cfg.SEED)
            return random.random(), np.random.rand(), torch.rand(3).tolist()

        self.assertEqual(sample(), sample())

    def test_separate_logs(self):
        with patch.object(cfg, "LOG_DIR", self.root):
            for i in range(1, 6):
                with create_writer(f"EXP{i:02}") as writer:
                    writer.add_scalar("Loss/train", i, 1)
            for i in range(1, 6):
                events = EventAccumulator(str(self.root / f"EXP{i:02}")).Reload()
                event, = events.Scalars("Loss/train")
                self.assertEqual((event.step, event.value), (1, i))

    def test_roundtrip(self):
        path = self.root / "models" / "EXP02.pth"
        model = torch.nn.Linear(3, 10)
        data = torch.randn(2, 3)
        meta = dict(experiment_id="EXP02", strategy="layer4", learning_rate=0.001,
                    batch_size=32, image_size=224, epochs=10, seed=42, best_epoch=2,
                    train_loss=0.5, train_accuracy=0.8, val_loss=0.6, val_accuracy=0.75)
        save_checkpoint(model, path, meta)
        self.assertEqual(set(torch.load(path, weights_only=True)), {"metadata", "model_state_dict"})
        with patch("src.model.build_model", return_value=torch.nn.Linear(3, 10)) as build:
            restored, info = load_checkpoint(path, "cpu")
        build.assert_called_once_with(strategy="layer4", pretrained=False)
        self.assertFalse(restored.training)
        self.assertEqual(info, meta)
        torch.testing.assert_close(restored(data), model(data))

    def test_predict(self):
        path = self.root / "sample.png"
        Image.new("L", (8, 8)).save(path)
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(192, 10))
        with torch.no_grad():
            model[1].weight.zero_()
            model[1].bias.zero_()
            model[1].bias[3] = 2

        def check_input(module, args):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(module.training)
            self.assertEqual(args[0].shape, (1, 3, 8, 8))

        model.register_forward_pre_hook(check_input)
        label, score = predict_image(model, path, ToTensor(), "cpu")
        self.assertEqual(label, "cat")
        self.assertAlmostEqual(score, np.exp(2) / (np.exp(2) + 9))
