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
from src.inference import predict_image, predict_topk
from src.model import build_model
from src.preprocessing import get_transforms
from src.utils import create_writer, load_checkpoint, read_run_history, save_checkpoint, set_seed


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

    def test_save_checkpoint(self):
        path = self.root / "models" / "EXP02.pth"
        model = torch.nn.Linear(3, 10)
        meta = dict(experiment_id="EXP02", strategy="layer4", learning_rate=0.001,
                    batch_size=32, image_size=224, epochs=10, seed=42, best_epoch=2,
                    train_loss=0.5, train_accuracy=0.8, val_loss=0.6, val_accuracy=0.75)
        save_checkpoint(model, path, meta)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(set(saved), {"metadata", "model_state_dict"})
        self.assertEqual(saved["metadata"], meta)
        torch.testing.assert_close(saved["model_state_dict"], model.state_dict())

    def test_resnet_checkpoint_and_prediction(self):
        set_seed(cfg.SEED)
        image_path = self.root / "sample.png"
        image = Image.new("RGB", (48, 32), (25, 150, 210))
        image.save(image_path)
        _, transform = get_transforms()
        batch = transform(image).unsqueeze(0)
        self.assertEqual(batch.shape, (1, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE))

        for i, strategy in enumerate(("fc", "layer4", "layer3"), start=1):
            with self.subTest(strategy=strategy):
                model = build_model(strategy, pretrained=False).eval()
                meta = dict(
                    experiment_id=f"EXP{i:02}", strategy=strategy, learning_rate=cfg.LR1,
                    batch_size=cfg.B1, image_size=cfg.IMAGE_SIZE, epochs=cfg.EPOCHS,
                    seed=cfg.SEED, best_epoch=1, train_loss=1.0, train_accuracy=0.1,
                    val_loss=1.0, val_accuracy=0.1,
                )
                path = self.root / "test.pth"
                save_checkpoint(model, path, meta)
                restored, info = load_checkpoint(path, "cpu")
                self.assertEqual(info, meta)
                self.assertFalse(restored.training)
                self.assertEqual(
                    [n for n, p in model.named_parameters() if p.requires_grad],
                    [n for n, p in restored.named_parameters() if p.requires_grad],
                )
                with torch.inference_mode():
                    logits = model(batch)
                    torch.testing.assert_close(restored(batch), logits)
                    score, index = logits.softmax(dim=1).max(dim=1)
                label, confidence = predict_image(restored, image_path, transform, "cpu")
                self.assertEqual(label, cfg.CLASS_NAMES[index.item()])
                self.assertAlmostEqual(confidence, score.item(), places=6)

    def test_topk_preserves_probabilities(self):
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3, 10))
        with torch.no_grad():
            model[1].bias.copy_(torch.arange(10.0))
        batch = torch.zeros(1, 3, 1, 1)
        ranking = predict_topk(model, batch, "cpu")
        self.assertEqual([name for name, _ in ranking], ["truck", "ship", "horse"])
        expected = torch.arange(10.0).softmax(0).flip(0)[:3]
        torch.testing.assert_close(torch.tensor([p for _, p in ranking]), expected)
        with self.assertRaises(ValueError):
            predict_topk(model, batch, "cpu", 11)
        with self.assertRaises(ValueError):
            predict_topk(model, batch.expand(2, -1, -1, -1), "cpu")

    def test_check_history(self):
        result = dict(experiment_id="EXP01", epochs=1, best_epoch=1, train_loss=0.3,
                      val_loss=0.5, train_accuracy=0.9, val_accuracy=0.8, learning_rate=0.001)
        with patch.object(cfg, "LOG_DIR", self.root):
            with create_writer("EXP01") as writer:
                for tag, value in [("Loss/train", 0.3), ("Loss/val", 0.5),
                                   ("Accuracy/train", 0.9), ("Accuracy/val", 0.8),
                                   ("Learning_rate", 0.001)]:
                    writer.add_scalar(tag, value, 1)
            path = self.root / "EXP01" / "epochs.csv"
            header = "epoch,train_loss,train_accuracy,val_loss,val_accuracy,learning_rate\n"
            path.write_text(header + "1,0.3,0.9,0.5,0.8,0.001\n")
            self.assertEqual(read_run_history(result)[0]["val_accuracy"], 0.8)
            with self.assertRaisesRegex(ValueError, "experiment_results"):
                read_run_history(dict(result, best_epoch=2))
            path.write_text(header + "1,0.3,0.9,0.5,0.4,0.001\n")
            with self.assertRaisesRegex(ValueError, "Accuracy/val"):
                read_run_history(result)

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
