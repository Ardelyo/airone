"""What `airone analyze` and the analysis engine tell about real files."""

import bz2
import gzip
import io
import json
import random
import wave

import pytest
from click.testing import CliRunner
from PIL import Image, ImageDraw
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from airone.analysis.document_decomposer import DocumentDecomposer
from airone.analysis.engine import AnalysisEngine
from airone.analysis.format_detector import FormatDetector
from airone.analysis.image_classifier import ImageClassifier
from airone.cli.main import cli

FONT_PROGRAM = b"\x00\x01\x00\x00 embedded font program"


def analyze(path, *options):
    result = CliRunner().invoke(cli, ["analyze", str(path), *options])
    assert result.exit_code == 0, result.output
    return result.output


def analyze_json(capsys, path, *options):
    """Everything on stdout must be JSON, as for `airone analyze ... | jq`."""
    cli.main(["analyze", str(path), "--format", "json", *options], standalone_mode=False)
    return json.loads(capsys.readouterr().out)


def field(output, name):
    """The value behind a label of the text report."""
    label = f"  {name:<20} "
    values = [line[len(label):] for line in output.splitlines() if line.startswith(label)]
    assert len(values) == 1, output
    return values[0]


def saved(tmp_path, image, name="image.png"):
    path = tmp_path / name
    image.save(path)
    return str(path)


def ramp():
    """Black to white from top to bottom, 256 x 256."""
    return Image.linear_gradient("L").convert("RGB")


def noise(mode, size, seed=1):
    count = size[0] * size[1] * len(mode)
    return Image.frombytes(mode, size, bytes(random.Random(seed).choices(range(256), k=count)))


def icon():
    """A red disc on a transparent background."""
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((8, 8, 56, 56), fill=(200, 30, 30, 255))
    return image


def app_window():
    """A title bar above rows of narrow black marks."""
    image = Image.new("RGB", (300, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 300, 20), fill=(40, 60, 120))
    for y in range(30, 190, 16):
        for x in range(10, 290, 6):
            draw.rectangle((x, y, x + 2, y + 9), fill="black")
    return image


def dictionary(**entries):
    return DictionaryObject({NameObject("/" + key): value for key, value in entries.items()})


def stream(data, **entries):
    result = DecodedStreamObject()
    result.set_data(data)
    result.update(dictionary(**entries))
    return result


def image_stream(image, data=None, **entries):
    return stream(
        data or image.tobytes(),
        Type=NameObject("/XObject"),
        Subtype=NameObject("/Image"),
        Width=NumberObject(image.width),
        Height=NumberObject(image.height),
        ColorSpace=NameObject("/DeviceCMYK" if image.mode == "CMYK" else "/DeviceRGB"),
        BitsPerComponent=NumberObject(8),
        **entries,
    )


def add_font(writer, name, program):
    font = dictionary(Type=NameObject("/Font"), Subtype=NameObject("/TrueType"),
                      BaseFont=NameObject("/" + name))
    if program:
        font[NameObject("/FontDescriptor")] = writer._add_object(dictionary(
            Type=NameObject("/FontDescriptor"), FontFile2=writer._add_object(stream(program))))
    return writer._add_object(font)


def write_pdf(path, pages):
    """Each page is (text, {font name: embedded program or None}, image streams)."""
    writer = PdfWriter()
    writer.add_metadata({"/Title": "Laporan Tahunan", "/Author": "Ardél"})
    for text, fonts, images in pages:
        page = writer.add_blank_page(width=300, height=400)
        page[NameObject("/Resources")] = dictionary(
            Font=dictionary(**{f"F{i}": add_font(writer, name, program)
                               for i, (name, program) in enumerate(fonts.items())}),
            XObject=dictionary(**{f"Im{i}": writer._add_object(m) for i, m in enumerate(images)}),
        )
        content = b"BT /F0 12 Tf 20 300 Td (%s) Tj ET" % text if text else b""
        page[NameObject("/Contents")] = writer._add_object(stream(content))
    writer.write(str(path))
    return str(path)


@pytest.fixture
def report_pdf(tmp_path):
    """Two pages that share a logo and a font; the second also has a photo and a font."""
    logo, photo = noise("RGB", (12, 8), seed=1), noise("RGB", (20, 10), seed=2)
    path = write_pdf(tmp_path / "report.pdf", [
        (b"Total 1250 rupiah", {"Arial": None}, [image_stream(logo)]),
        (b"", {"Arial": None, "ABCDEF+Brand": FONT_PROGRAM},
         [image_stream(logo), image_stream(photo)]),
    ])
    return path, logo, photo


# --- the analyze command ---------------------------------------------------

def test_json_report_can_be_piped_into_another_program(tmp_path, capsys):
    path = tmp_path / "data.json"
    path.write_bytes(b"abcd" * 256)
    report = analyze_json(capsys, path)
    assert report["file"] == {"name": "data.json", "path": str(path), "size": 1024}
    assert report["format"] == {"type": "JSON", "mime": "application/json", "category": "data",
                                "version": None, "confidence": 0.6}
    # Four equally frequent values: 2 bits per byte, a quarter of the 8 stored
    assert report["entropy"] == {"global": 2.0, "estimated_ratio": 4.0,
                                 "is_random": False, "is_highly_compressible": True}
    assert report["strategy_hints"] == ["semantic_json", "traditional_zstd"]
    assert "image" not in report


def test_full_report_shows_the_entropy_of_the_blocks(tmp_path, capsys):
    # One block of a single value and one block of two values
    path = tmp_path / "blocks.bin"
    path.write_bytes(b"A" * 65536 + b"BC" * 32768)

    assert "blocks" not in analyze_json(capsys, path)["entropy"]
    entropy = analyze_json(capsys, path, "--full")["entropy"]
    assert entropy["blocks"] == [0.0, 1.0]
    assert entropy["global"] == 1.5

    assert "Min block" not in analyze(path)
    output = analyze(path, "--full")
    assert field(output, "Min block") == "0.0000"
    assert field(output, "Max block") == "1.0000"
    assert field(output, "Mean block") == "0.5000"


@pytest.mark.parametrize("values, label, filled", [
    (1, "Excellent", 0),
    (8, "Good", 8),
    (16, "Moderate", 10),
    (64, "Limited", 15),
    (256, "Poor", 20),
])
def test_text_report_rates_the_compressibility(tmp_path, values, label, filled):
    path = tmp_path / "data.bin"
    path.write_bytes(bytes(range(values)) * (4096 // values))
    output = analyze(path)
    assert field(output, "File") == "data.bin"
    assert "(4,096 bytes)" in field(output, "Size")
    assert f"Compressibility: {label}" in output
    assert field(output, "Entropy").endswith("[" + "█" * filled + "░" * (20 - filled) + "]")
    assert ("Very high entropy" in output) == (values == 256)


def test_text_report_describes_an_image(tmp_path):
    output = analyze(saved(tmp_path, ramp()))
    assert field(output, "Format") == "PNG  (image)"
    assert field(output, "Content type") == "gradient  (100%)"
    assert field(output, "Generation") == "gradient  (90%)"
    assert field(output, "Dimensions") == "256 × 256"
    assert field(output, "Unique colours") == "256  (0.39% of pixels)"
    assert "► 1. procedural_gradient" in output
    assert "2. traditional_zstd" in output


def test_json_report_describes_an_image(tmp_path, capsys):
    image = analyze_json(capsys, saved(tmp_path, icon()))["image"]
    assert image["content_type"] == "logo"
    assert image["generation_method"] == "vector_render"
    features = image["features"]
    assert (features["width"], features["height"], features["palette_size"]) == (64, 64, 2)
    assert features["has_transparency"] is True
    assert features["is_grayscale"] is False


def test_json_report_measures_an_image(tmp_path, capsys):
    image = Image.new("RGB", (40, 80), "white")
    image.paste("black", (0, 0, 20, 80))
    features = analyze_json(capsys, saved(tmp_path, image))["image"]["features"]
    assert features["edge_density"] == 0.0256  # one edge between 40 pixels
    assert features["color_entropy"] == 1.0
    assert features["spatial_uniformity"] == 0.0


def test_text_report_shows_the_pdf_version(tmp_path):
    path = tmp_path / "old.pdf"
    path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    output = analyze(path)
    assert field(output, "Format") == "PDF  (document)"
    assert field(output, "Version") == "1.4"
    assert "► 1. semantic_pdf" in output


def test_damaged_image_is_still_analysed(tmp_path, capsys):
    path = tmp_path / "damaged.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"not a picture")
    report = analyze_json(capsys, path)
    assert report["format"]["type"] == "PNG"
    assert report["strategy_hints"] == ["traditional_zstd"]
    assert "image" not in report


def test_analyze_reports_a_file_that_does_not_exist(tmp_path):
    result = CliRunner().invoke(cli, ["analyze", str(tmp_path / "missing.txt")])
    assert result.exit_code == 2
    assert "missing.txt" in result.output
    assert "does not exist" in result.output


def test_analyze_fails_for_a_folder(tmp_path):
    result = CliRunner().invoke(cli, ["analyze", str(tmp_path)])
    assert result.exit_code == 1
    assert "Error: " in result.output
    assert "Analysis Report" not in result.output


# --- the engine ------------------------------------------------------------

def test_engine_rejects_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.bin"):
        AnalysisEngine().analyse(str(tmp_path / "missing.bin"))


def test_summary_names_the_format_and_the_content_of_an_image(tmp_path):
    lines = AnalysisEngine().analyse(saved(tmp_path, ramp())).summary().splitlines()
    assert "Format     : PNG (image)" in lines
    assert "Content    : gradient (100%)" in lines
    assert "Domain     : general" in lines
    assert "Generation : gradient" in lines
    assert "Strategy   : procedural_gradient" in lines


@pytest.mark.parametrize("name, data, hint", [
    ("table.csv", b"id,name\n1,Budi\n", "semantic_json"),
    ("plan.dxf", b"0\nSECTION\n", "procedural_cad"),
    ("scan.dcm", bytes(128) + b"DICM" + bytes(8), "neural_medical"),
    ("notes.txt", b"Halo", "traditional_zstd"),
])
def test_first_hint_fits_the_format(tmp_path, name, data, hint):
    path = tmp_path / name
    path.write_bytes(data)
    report = AnalysisEngine().analyse(str(path))
    assert report.recommended_strategy == hint
    assert report.strategy_hints[-1] == "traditional_zstd"


@pytest.mark.parametrize("draw, hint", [(app_window, "semantic_screenshot"),
                                        (icon, "procedural_vector")])
def test_first_hint_fits_the_image(tmp_path, draw, hint):
    report = AnalysisEngine().analyse(saved(tmp_path, draw()))
    assert report.recommended_strategy == hint


# --- formats ---------------------------------------------------------------

def encoded(pillow_format):
    out = io.BytesIO()
    ramp().save(out, pillow_format)
    return out.getvalue()


def wav():
    out = io.BytesIO()
    with wave.open(out, "wb") as sound:
        sound.setnchannels(1)
        sound.setsampwidth(2)
        sound.setframerate(8000)
        sound.writeframes(bytes(200))
    return out.getvalue()


# The names have no extension, so only the content can give the answer
@pytest.mark.parametrize("make, name, mime, category", [
    (lambda: encoded("JPEG"), "JPEG", "image/jpeg", "image"),
    (lambda: encoded("GIF"), "GIF", "image/gif", "image"),
    (lambda: encoded("BMP"), "BMP", "image/bmp", "image"),
    (lambda: encoded("TIFF"), "TIFF", "image/tiff", "image"),
    (lambda: encoded("WEBP"), "WEBP", "image/webp", "image"),
    (wav, "RIFF", "audio/x-wav", "audio"),
    (lambda: gzip.compress(b"x"), "GZIP", "application/gzip", "archive"),
    (lambda: bz2.compress(b"x"), "BZ2", "application/bzip2", "archive"),
    (lambda: b"AC1015" + bytes(20), "DWG", "image/vnd.dwg", "cad"),
    (lambda: b"\x01\x02\x03", "UNKNOWN", "application/octet-stream", "unknown"),
    (lambda: b"", "UNKNOWN", "application/octet-stream", "unknown"),
])
def test_format_is_found_from_the_content(tmp_path, make, name, mime, category):
    path = tmp_path / "file"
    path.write_bytes(make())
    found = FormatDetector().detect(str(path))
    assert (found.type, found.mime_type, found.category.value) == (name, mime, category)
    assert found.is_image == (category == "image")
    assert found.is_cad == (category == "cad")


def test_content_wins_over_a_wrong_extension(tmp_path):
    path = tmp_path / "photo.txt"
    path.write_bytes(encoded("JPEG"))
    assert FormatDetector().detect(str(path)).type == "JPEG"


# --- images ----------------------------------------------------------------

def test_features_of_vertical_stripes(tmp_path):
    # Black and white columns: each pixel differs from its neighbour in the row
    # and equals the one below it
    image = Image.new("RGB", (40, 40))
    image.putdata([(255 * (x % 2),) * 3 for _ in range(40) for x in range(40)])
    features = ImageClassifier().classify(saved(tmp_path, image)).features
    assert features.palette_size == 2
    assert features.unique_color_ratio == 2 / 1600
    assert features.color_entropy == 1.0
    assert features.mean_brightness == 127.5
    assert features.edge_density == 1.0
    assert features.spatial_uniformity == 1.0
    assert features.horizontal_stripe_score == 1.0
    assert features.vertical_stripe_score == 0.0


def test_similar_greys_are_nearly_uniform(tmp_path):
    image = Image.new("RGB", (40, 80), (140, 140, 140))
    image.paste((100, 100, 100), (0, 0, 20, 80))
    features = ImageClassifier().classify(saved(tmp_path, image)).features
    assert features.spatial_uniformity == 0.96  # variance 400


def test_features_of_a_picture_that_is_half_black_and_half_white(tmp_path):
    image = Image.new("RGB", (40, 80), "white")
    image.paste("black", (0, 0, 20, 80))
    features = ImageClassifier().classify(saved(tmp_path, image)).features
    # One edge between the 40 pixels of each row
    assert features.edge_density == 1 / 39
    assert features.spatial_uniformity == 0.0
    assert features.horizontal_stripe_score == 1.0
    assert features.vertical_stripe_score == 38 / 39


@pytest.mark.parametrize("image, content, domain, generation", [
    (ramp(), "gradient", "general", "gradient"),
    (app_window(), "screenshot", "ui", "screenshot"),
    (icon(), "logo", "general", "vector_render"),
    (noise("RGB", (270, 270)), "photograph", "general", "natural"),
], ids=["ramp", "window", "icon", "noise"])
def test_kind_of_image(tmp_path, image, content, domain, generation):
    result = ImageClassifier().classify(saved(tmp_path, image))
    assert result.content_type.value == content
    assert result.domain.value == domain
    assert result.generation_method.value == generation
    assert 0 < result.content_confidence <= 1


def test_gray_picture_with_many_shades_may_be_medical(tmp_path):
    result = ImageClassifier().classify(saved(tmp_path, noise("L", (40, 40))))
    assert result.features.is_grayscale
    assert result.domain.value == "medical"
    assert result.domain_confidence < 0.5


def test_large_image_is_sampled(tmp_path):
    # 160,000 pixels, every third one is looked at
    image = noise("RGB", (400, 400))
    sample = [image.getpixel((i % 400, i // 400)) for i in range(0, 160_000, 3)]
    features = ImageClassifier().classify(saved(tmp_path, image)).features
    assert features.palette_size == len(set(sample))
    assert features.unique_color_ratio == len(set(sample)) / len(sample)


# --- PDF components --------------------------------------------------------

def test_pdf_text_and_metadata(report_pdf):
    path, _, _ = report_pdf
    document = DocumentDecomposer().decompose(path)
    assert [(b.data.decode().strip(), b.pages) for b in document.text_blocks] == [
        ("Total 1250 rupiah", [1])]
    metadata = json.loads(document.metadata_block.data)
    assert metadata["Title"] == "Laporan Tahunan"
    assert metadata["Author"] == "Ardél"
    assert (metadata["page_width"], metadata["page_height"]) == (300, 400)
    assert json.loads(document.layout_block.data) == {"pages": [
        {"page": 1, "width": 300, "height": 400}, {"page": 2, "width": 300, "height": 400}]}


def test_pdf_images_keep_their_pixels_and_repeats_are_found(report_pdf):
    path, logo, photo = report_pdf
    document = DocumentDecomposer().decompose(path)
    assert [image.pages for image in document.images] == [[1], [2], [2]]
    for component, original in zip(document.images, [logo, logo, photo]):
        decoded = Image.open(io.BytesIO(component.data))
        assert decoded.convert("RGB").tobytes() == original.tobytes()
        assert (component.meta["width"], component.meta["height"]) == original.size

    assert document.unique_image_count == 2
    assert document.duplicate_image_count == 1
    assert document.duplicate_map == {document.images[0].content_hash: [1, 2]}


def test_pdf_fonts_are_listed_once_with_their_data(report_pdf):
    path, _, _ = report_pdf
    fonts = DocumentDecomposer().decompose(path).fonts
    assert [(f.meta["base_font"], f.meta["font_type"], f.meta["is_embedded"], f.data)
            for f in fonts] == [
        ("/Arial", "/TrueType", False, b""),
        ("/ABCDEF+Brand", "/TrueType", True, FONT_PROGRAM),
    ]


def test_pdf_summary_counts_the_parts(report_pdf):
    path, _, _ = report_pdf
    document = DocumentDecomposer().decompose(path)
    lines = document.summary().splitlines()
    assert "Document    : report.pdf" in lines
    assert "Pages       : 2" in lines
    assert "Text blocks : 1" in lines
    assert "Images      : 3 (2 unique, 1 duplicates)" in lines
    assert "Fonts       : 2" in lines
    assert "Dedup saves : 1 redundant copies detected" in lines
    assert document.total_raw_size == sum(len(c.data) for c in document.all_components)


def test_pdf_image_that_png_cannot_hold_stays_a_jpeg(tmp_path):
    # PNG has no CMYK
    image = noise("RGB", (12, 8)).convert("CMYK")
    out = io.BytesIO()
    image.save(out, "JPEG")
    path = write_pdf(tmp_path / "print.pdf", [
        (b"", {}, [image_stream(image, out.getvalue(), Filter=NameObject("/DCTDecode"))])])
    [component] = DocumentDecomposer().decompose(path).images
    decoded = Image.open(io.BytesIO(component.data))
    assert (decoded.format, decoded.mode, decoded.size) == ("JPEG", "CMYK", (12, 8))


def test_pdf_with_a_damaged_image_keeps_its_text(tmp_path):
    damaged = image_stream(noise("RGB", (12, 8)), b"\xff\xd8\xff no picture",
                           Filter=NameObject("/DCTDecode"))
    path = write_pdf(tmp_path / "damaged.pdf", [(b"Still readable", {"Arial": None}, [damaged])])
    document = DocumentDecomposer().decompose(path)
    assert [b.data.decode().strip() for b in document.text_blocks] == ["Still readable"]
    assert document.images == []
