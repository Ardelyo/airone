"""Gradients stored in old files, and the neural codecs without torch or onnxruntime."""

import io
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from airone.analysis.image_classifier import (
    ContentType,
    GenerationMethod,
    ImageClassification,
    ImageDomain,
)
from airone.compressors.neural import onnx_runtime
from airone.compressors.neural.codec import MedicalNeuralCodec, NeuralCodecSystem
from airone.compressors.neural.onnx_runtime import (
    ArchitecturalONNXCodec,
    ImagePreprocessor,
    MedicalONNXCodec,
    SatelliteONNXCodec,
    UIScreenshotONNXCodec,
    find_model,
    models_available,
)
from airone.compressors.neural.trainer import (
    DomainImageDataset,
    NeuralCodecTrainer,
    TrainingConfig,
)
from airone.compressors.procedural.gradient import GradientCompressor
from airone.exceptions import CompressionError, DecompressionError
from airone.orchestrator.orchestrator import CompressionOrchestrator


def png(mode, size, pixels):
    image = Image.new(mode, size)
    image.putdata(pixels)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def noise_png(mode, size):
    channels = len(Image.new(mode, (1, 1)).getbands())
    values = np.random.default_rng(1).integers(0, 256, (size[0] * size[1], channels))
    return png(mode, size, [tuple(v) if channels > 1 else v[0] for v in values.tolist()])


def open_png(data):
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def seen_as(domain, confidence):
    """What the analysis hands to a codec for an image of this domain."""
    return SimpleNamespace(image_classification=ImageClassification(
        ContentType.UNKNOWN, domain, GenerationMethod.NATURAL, domain_confidence=confidence))


# --- gradients -------------------------------------------------------------

HORIZONTAL = (b'{"kind": "linear", "angle_degrees": 0.0, "color_start": [0, 40, 7, 255], '
              b'"color_stop": [8, 20, 7, 255], "width": 5, "height": 2, "mode": "RGB"}')
VERTICAL = (b'{"kind": "linear", "angle_degrees": 90.0, "color_start": [0, 40, 7, 255], '
            b'"color_stop": [8, 20, 7, 247], "width": 2, "height": 5, "mode": "RGBA"}')
GREY = (b'{"kind": "linear", "angle_degrees": 90.0, "color_start": [9, 9, 9, 255], '
        b'"color_stop": [3, 3, 3, 255], "width": 1, "height": 4, "mode": "L"}')

HORIZONTAL_PIXELS = [(0, 40, 7), (2, 35, 7), (4, 30, 7), (6, 25, 7), (8, 20, 7)] * 2
VERTICAL_PIXELS = [(2 * y, 40 - 5 * y, 7, 255 - 2 * y) for y in range(5) for _ in range(2)]


@pytest.mark.parametrize("stored, mode, size, pixels", [
    (HORIZONTAL, "RGB", (5, 2), HORIZONTAL_PIXELS),
    (VERTICAL, "RGBA", (2, 5), VERTICAL_PIXELS),
    (GREY, "L", (1, 4), [9, 7, 5, 3]),
], ids=["horizontal", "vertical", "grey"])
def test_stored_gradient_gives_the_same_pixels(stored, mode, size, pixels):
    image = open_png(GradientCompressor().decompress(stored, {}))
    expected = open_png(png(mode, size, pixels))
    assert (image.mode, image.size) == (mode, size)
    assert image.tobytes() == expected.tobytes()


def test_gradient_is_stored_in_the_format_old_files_use():
    # Steps of at most 4 per pixel count as a gradient.
    pixels = [(3 * x, 60 - x, 7) for _ in range(2) for x in range(21)]
    result = GradientCompressor().compress(png("RGB", (21, 2), pixels))
    assert result.compressed_data == (
        b'{"kind": "linear", "angle_degrees": 0.0, "color_start": [0, 60, 7, 255], '
        b'"color_stop": [60, 40, 7, 255], "width": 21, "height": 2, "mode": "RGB"}')
    assert result.metadata == {"kind": "linear"}


@pytest.mark.parametrize("size, pixels", [
    ((1, 1), [5]),
    ((40, 1), [min(4 * x, 80) for x in range(40)]),
    ((1, 40), [min(4 * y, 80) for y in range(40)]),
    ((40, 1), [23 if x == 20 else x for x in range(40)]),
], ids=["one pixel", "bent horizontal", "bent vertical", "one wrong pixel"])
def test_image_that_is_not_a_plain_gradient_is_refused(size, pixels):
    with pytest.raises(CompressionError, match="could not detect a valid gradient"):
        GradientCompressor().compress(png("L", size, pixels))


@pytest.mark.parametrize("damaged", [
    b"",
    b"\xff\xfe",
    HORIZONTAL[:-9],
    b"[]",
    HORIZONTAL.replace(b'"kind"', b'"sort"'),
    HORIZONTAL.replace(b'"width": 5', b'"width": 0'),
    HORIZONTAL.replace(b'"RGB"', b'"XYZ"'),
    HORIZONTAL.replace(b"[0, 40, 7, 255]", b"null"),
])
def test_damaged_gradient_is_rejected(damaged):
    with pytest.raises(DecompressionError, match="GradientCompressor decompression failed"):
        GradientCompressor().decompress(damaged, {})


def test_gradient_strategy_recognises_gradient_images_only(tmp_path):
    ramp = [(x, x, x) for _ in range(200) for x in range(200)]
    (tmp_path / "ramp.png").write_bytes(png("RGB", (200, 200), ramp))
    (tmp_path / "noise.png").write_bytes(noise_png("RGB", (200, 200)))
    (tmp_path / "text.txt").write_bytes(b"no picture " * 50)
    analyse = CompressionOrchestrator().analyse_file
    handled = [GradientCompressor().can_handle(analyse(str(tmp_path / name)))
               for name in ("ramp.png", "noise.png", "text.txt")]
    assert handled == [True, False, False]
    assert not GradientCompressor().can_handle(None)


def test_gradient_ratio_assumes_200_stored_bytes():
    assert GradientCompressor().estimate_ratio(SimpleNamespace(file_size=30_000)) == 150
    assert GradientCompressor().estimate_ratio(None) == 5000


# --- choosing a neural codec -----------------------------------------------

@pytest.fixture
def model_dirs(tmp_path, monkeypatch):
    """Two empty model folders, searched in this order."""
    dirs = [tmp_path / "first", tmp_path / "second"]
    for folder in dirs:
        folder.mkdir()
    monkeypatch.setattr(onnx_runtime, "_MODEL_SEARCH_PATHS", dirs)
    return dirs


def add_models(folder, domain):
    for role in ("encoder", "decoder"):
        (folder / f"{domain}_{role}.onnx").write_bytes(b"not a real model")


def test_first_model_folder_wins(model_dirs):
    add_models(model_dirs[1], "medical")
    assert find_model("medical", "encoder") == model_dirs[1] / "medical_encoder.onnx"
    add_models(model_dirs[0], "medical")
    assert find_model("medical", "encoder") == model_dirs[0] / "medical_encoder.onnx"


def test_codec_with_half_its_models_is_not_used(model_dirs):
    add_models(model_dirs[0], "medical")
    assert models_available("medical")
    (model_dirs[0] / "medical_decoder.onnx").unlink()
    assert not models_available("medical")
    assert not MedicalONNXCodec().can_handle(seen_as(ImageDomain.MEDICAL, 0.9))
    with pytest.raises(CompressionError, match="medical_decoder.onnx"):
        MedicalONNXCodec().decompress(b"", {})


@pytest.mark.parametrize("codec, domain", [
    (MedicalONNXCodec(), ImageDomain.MEDICAL),
    (SatelliteONNXCodec(), ImageDomain.SATELLITE),
    (UIScreenshotONNXCodec(), ImageDomain.UI),
    (ArchitecturalONNXCodec(), ImageDomain.ARCHITECTURAL),
    (NeuralCodecSystem.get("medical"), ImageDomain.MEDICAL),
    (NeuralCodecSystem.get("ui_screenshot"), ImageDomain.UI),
], ids=lambda value: type(value).__name__ if hasattr(value, "can_handle") else value.value)
def test_codec_takes_only_confident_images_of_its_domain(model_dirs, codec, domain):
    add_models(model_dirs[0], codec.domain)
    assert codec.can_handle(seen_as(domain, 0.61))
    assert not codec.can_handle(seen_as(domain, 0.60))
    assert not codec.can_handle(seen_as(ImageDomain.GENERAL, 0.99))
    assert not codec.can_handle(SimpleNamespace(image_classification=None))
    assert not codec.can_handle(None)


def test_estimated_ratio_follows_the_domain():
    assert UIScreenshotONNXCodec().estimate_ratio(None) == 28
    assert ArchitecturalONNXCodec().estimate_ratio(None) == 80
    assert NeuralCodecSystem.get("ui_screenshot").estimate_ratio(None) == 28


# --- images as tensors -----------------------------------------------------

def test_tensor_holds_channels_first_between_0_and_1():
    data = png("RGB", (2, 1), [(255, 0, 51), (0, 102, 255)])
    tensor, shape, mode = ImagePreprocessor().to_tensor(data)
    assert (shape, mode) == ((1, 2), "RGB")
    np.testing.assert_allclose(tensor, [[[[1, 0]], [[0, 0.4]], [[0.2, 1]]]], atol=1e-6)


def test_target_size_is_height_then_width():
    preprocessor = ImagePreprocessor(target_size=(4, 6))
    tensor, shape, mode = preprocessor.to_tensor(png("RGB", (3, 2), [(200, 100, 50)] * 6))
    assert tensor.shape == (1, 3, 4, 6)
    restored = preprocessor.from_tensor(tensor, shape, mode)
    assert restored.shape == (2, 3, 3)
    assert abs(restored.astype(int) - [200, 100, 50]).max() <= 1


def test_model_output_outside_0_and_1_is_clipped():
    tensor = np.array([-0.5, 0.0, 1.5], dtype=np.float32).reshape(1, 3, 1, 1)
    assert ImagePreprocessor().from_tensor(tensor, (1, 1), "RGB").tolist() == [[[0, 0, 255]]]


# --- the residual makes a lossy model exact --------------------------------

class CoarseCodec(MedicalNeuralCodec):
    """Keeps only the top four bits of each value, so the model alone loses detail."""

    def _load_models(self):
        pass

    def _encode(self, image_array):
        return image_array // 16

    def _decode(self, latent):
        return latent * 16

    def _serialise_latent(self, latent):
        return json.dumps(latent.tolist()).encode()

    def _deserialise_latent(self, data):
        return np.array(json.loads(data), dtype=np.uint8)


class CoarseONNXCodec(MedicalONNXCodec):
    """Computes in numpy what a pair of coarse models would."""

    def _encode(self, tensor):
        return (tensor * 15).astype(np.uint8)

    def _decode(self, latent):
        return latent.astype(np.float32) / 15


@pytest.mark.parametrize("codec, mode", [
    (CoarseCodec, "L"),
    (CoarseCodec, "RGB"),
    (CoarseCodec, "RGBA"),
    (CoarseONNXCodec, "L"),
    (CoarseONNXCodec, "RGB"),
])
def test_every_pixel_survives_a_lossy_model(model_dirs, codec, mode):
    add_models(model_dirs[0], "medical")
    data = noise_png(mode, (20, 12))
    result = codec().compress(data)
    assert result.strategy_name == "neural_medical"
    assert (result.original_size, result.compressed_size) == (
        len(data), len(result.compressed_data))
    restored = open_png(codec().decompress(result.compressed_data, result.metadata))
    assert (restored.mode, restored.size) == (mode, (20, 12))
    assert restored.tobytes() == open_png(data).tobytes()


# --- missing optional packages ---------------------------------------------

@pytest.fixture
def without_ml_packages(monkeypatch):
    for name in ("torch", "torchvision", "onnx", "onnxruntime"):
        monkeypatch.setitem(sys.modules, name, None)


def test_models_without_onnxruntime_say_what_to_install(model_dirs, without_ml_packages):
    add_models(model_dirs[0], "medical")
    with pytest.raises(ImportError, match="pip install onnxruntime"):
        MedicalONNXCodec().compress(noise_png("RGB", (4, 4)))


def test_training_without_torch_says_what_to_install(tmp_path, without_ml_packages):
    (tmp_path / "a.png").write_bytes(noise_png("RGB", (4, 4)))
    config = TrainingConfig("medical", dataset_path=str(tmp_path), output_dir=str(tmp_path / "out"))
    with pytest.raises(ImportError, match="pip install torch torchvision"):
        NeuralCodecTrainer().train(config)
    assert not (tmp_path / "out").exists()
    with pytest.raises(ImportError, match="torchvision required"):
        DomainImageDataset(str(tmp_path), (4, 4))[0]


def test_export_without_onnx_says_what_to_install(without_ml_packages):
    with pytest.raises(ImportError, match="pip install onnx$"):
        NeuralCodecTrainer()._export_onnx(None, None, TrainingConfig("medical"), "cpu")


def test_dataset_finds_images_in_all_subfolders(tmp_path):
    (tmp_path / "scans" / "deep").mkdir(parents=True)
    for name in ("a.png", "scans/b.jpg", "scans/deep/c.tiff", "scans/notes.txt"):
        (tmp_path / name).write_bytes(b"")
    dataset = DomainImageDataset(str(tmp_path), (4, 4))
    assert len(dataset) == 3
    assert {path.name for path in dataset.paths} == {"a.png", "b.jpg", "c.tiff"}


def test_dataset_without_images_is_an_error(tmp_path):
    (tmp_path / "notes.txt").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="No images found"):
        DomainImageDataset(str(tmp_path), (4, 4))
