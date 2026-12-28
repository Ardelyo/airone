from PIL import Image

from scripts.deep_benchmark import CORPUS_DIR, gen_gradient_png
from airone.orchestrator.orchestrator import CompressionOrchestrator
from airone.compressors.procedural.gradient import GradientCompressor

def test_gradient_routing(tmp_path):
    """Verify that a gradient image routes to procedural_gradient correctly."""
    gradient_path = CORPUS_DIR / "gradient_4096.png"
    if not gradient_path.exists():
        CORPUS_DIR.mkdir(parents=True, exist_ok=True)
        gradient_path.write_bytes(gen_gradient_png(width=4096, height=4096))

    orch = CompressionOrchestrator()
    analysis = orch.analyse_file(str(gradient_path))
    
    # Verify the image classification identifies it as a gradient
    from airone.analysis.image_classifier import ContentType
    assert analysis.image_classification is not None
    assert analysis.image_classification.content_type == ContentType.GRADIENT
    assert analysis.image_classification.content_confidence > 0.70

    # Ensure it's handled by compressor correctly
    compressor = GradientCompressor()
    assert compressor.can_handle(analysis) is True

    # This file is only close to a gradient: redrawing it changes one colour by one
    # level. It must therefore be stored another way and come back unchanged.
    original = gradient_path.read_bytes()
    air_path, out_path = tmp_path / "g.air", tmp_path / "g.png"
    result = orch.compress_file(str(gradient_path), str(air_path))
    assert result.strategy_name != "procedural_gradient"
    orch.decompress_file(str(air_path), str(out_path))
    assert out_path.read_bytes() == original


def test_gradient_that_redraws_exactly_uses_the_gradient_strategy(tmp_path):
    image = Image.new("RGB", (4096, 512))
    image.putdata([(round(255 * (x / 4095)),) * 3 for _ in range(512) for x in range(4096)])
    source, air_path, out_path = tmp_path / "g.png", tmp_path / "g.air", tmp_path / "o.png"
    image.save(source)

    orch = CompressionOrchestrator()
    result = orch.compress_file(str(source), str(air_path))
    assert result.strategy_name == "procedural_gradient"
    orch.decompress_file(str(air_path), str(out_path))
    assert out_path.read_bytes() == source.read_bytes()
