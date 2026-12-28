"""Unit tests for core helpers and model loading."""

import unittest

from PIL import Image

from core import (
    DEFAULT_MODEL_PATH,
    ambil_transformasi_evaluasi,
    bangun_model,
    jelaskan_kelas,
    muat_model,
    prediksi,
)


class TestCore(unittest.TestCase):
    def test_describe_known_classes(self):
        self.assertEqual(jelaskan_kelas("Can"), ("Kaleng", "Kemasan logam / aluminium"))
        self.assertEqual(jelaskan_kelas("Reject"), ("Kosong", "tidak ada objek"))
        self.assertEqual(jelaskan_kelas("Bottle_150cl"), ("Botol", "150 cl"))
        self.assertEqual(jelaskan_kelas("Bottle_50cl"), ("Botol", "50 cl"))

    def test_describe_unknown_class(self):
        self.assertEqual(jelaskan_kelas("Other"), ("Other", ""))

    def test_eval_transform_shape(self):
        img = Image.new("RGB", (320, 240), color=(255, 255, 255))
        tensor = ambil_transformasi_evaluasi(224)(img)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))

    def test_build_model_output_classes(self):
        model = bangun_model(num_classes=8, pretrained=False)
        self.assertEqual(model.classifier[3].out_features, 8)

    @unittest.skipUnless(DEFAULT_MODEL_PATH.exists(), "models/model.pt not found")
    def test_predict_smoke(self):
        model, class_names, meta = muat_model(DEFAULT_MODEL_PATH)
        img = Image.new("RGB", (meta["img_size"], meta["img_size"]), color=(255, 255, 255))
        preds = prediksi(model, img, class_names, img_size=meta["img_size"])
        self.assertEqual(len(preds), len(class_names))
        total_prob = sum(p for _, p in preds)
        self.assertAlmostEqual(total_prob, 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
