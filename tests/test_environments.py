import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.official.gamecore import serve

try:
    from PIL import Image
    from src.vision.phone import Android
except ModuleNotFoundError:
    Image = None


class SDKTests(unittest.TestCase):
    def test_sdk_episode(self):
        sdk = Mock()
        state = {"reward": (0.0,), "observation": Mock(), "legal_action": Mock(),
                 "sub_action_mask": {0: Mock()}}
        state["observation"].tolist.return_value = [0] * 705
        state["legal_action"].tolist.return_value = [1] * 172
        state["sub_action_mask"][0].tolist.return_value = [1] * 6
        sdk.reset.return_value = None, None, [False, False], [state, None]
        sdk.step.return_value = None, None, [True, False], [{"reward": (0, 2.5)}, None]
        output = io.StringIO()
        serve(sdk, ['"reset"', '[0,0,0,0,0,0]'], output)
        first, last = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(len(first["features"]), 725)
        self.assertEqual(first["features"][705 + 13], 1)
        self.assertEqual(first["weights"]["0"], [1] * 6)
        self.assertEqual(last, {"reward": 2.5, "done": True})
        sdk.step.assert_called_once_with([(0,) * 6, None])
        sdk.close_game.assert_called_once()

    def test_disconnect_stops_game(self):
        sdk = Mock()
        sdk.reset.side_effect = RuntimeError("connection lost")
        with self.assertRaises(RuntimeError):
            serve(sdk, ['"reset"'], io.StringIO())
        sdk.game_launcher.stop_game.assert_called_once_with(sdk.runtime_id)


@unittest.skipUnless(Image, "Requires Pillow")
class PhoneTests(unittest.TestCase):
    def test_capture_and_gestures(self):
        phone = Android("test")
        frame = io.BytesIO()
        Image.new("RGB", (201, 101)).save(frame, "PNG")
        with patch.object(phone, "_adb", return_value=frame.getvalue()) as adb:
            self.assertEqual(phone.capture().size, (201, 101))
            phone.gesture([])
            adb.assert_called_once_with("exec-out", "screencap", "-p")
            phone.gesture([0.5, 1])
            adb.assert_called_with("shell", "input", "tap", "100", "100")
            phone.gesture([0, 0, 1, 1])
            adb.assert_called_with("shell", "input", "swipe", "0", "0", "200", "100", "180")
            with self.assertRaises(ValueError):
                phone.gesture([2, 0])


class VisualTrainingTests(unittest.TestCase):
    def test_gpu_and_preview(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("Requires PyTorch")
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA")
        from src.vision.policy import play, train

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, color in [("attack", "red"), ("wait", "green")]:
                (root / label).mkdir()
                Image.new("RGB", (320, 180), color).save(root / label / "0.png")
            model = root / "model.pt"
            train(root, model, 1)
            phone = Mock()
            phone.capture.return_value = Image.new("RGB", (320, 180), "red")
            play(phone, model, 1)
            phone.gesture.assert_not_called()
            play(phone, model, 1, {"attack": [0.6, 0.8], "wait": []})
            phone.gesture.assert_called_once()
