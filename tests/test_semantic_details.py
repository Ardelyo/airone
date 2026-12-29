"""What the PDF, Office and JSON compressors keep, and what they refuse."""

import hashlib
import io
import json
import tempfile
import zipfile

import msgpack
import pytest
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from airone.compressors.semantic.json_semantic import SemanticJSONCompressor
from airone.compressors.semantic.office import OfficeSemanticCompressor
from airone.compressors.semantic.pdf import PDFSemanticCompressor
from airone.compressors.semantic.pdf_reconstructor import PDFReconstructor
from airone.compressors.semantic.pdf_reconstructor_v2 import (
    ElementPosition,
    PageManifest,
    PDFReconstructorV2,
    PositionalBundle,
    PositionalExtractor,
)
from airone.exceptions import CompressionError, DecompressionError
from airone.orchestrator.orchestrator import CompressionOrchestrator
from airone.strategy.selector import StrategyCandidate

# Some versions of pypdf look for /Encoding
FONT = b"\x00\x01\x00\x00 /Encoding of a font that is not real, but must survive " * 20


def encode(image, file_format):
    out = io.BytesIO()
    image.save(out, file_format)
    return out.getvalue()


def noise():
    """A picture that is not a gradient."""
    image = Image.new("RGB", (40, 30))
    image.putdata([((x * 97 + y * 61) % 256, x, y) for y in range(30) for x in range(40)])
    return image


def photo():
    return encode(noise(), "JPEG")


def gradient():
    """A picture that GradientCompressor can redraw exactly."""
    image = Image.new("RGB", (256, 20))
    image.putdata([(x, x, x) for _ in range(20) for x in range(256)])
    return image


def pixels(data):
    image = Image.open(io.BytesIO(data))
    return image.size, image.convert("RGB").tobytes()


def stream(writer, data, **entries):
    result = DecodedStreamObject()
    result.set_data(data)
    for key, value in entries.items():
        result[NameObject("/" + key)] = value
    return writer._add_object(result)


def names(**entries):
    return DictionaryObject({NameObject("/" + key): value for key, value in entries.items()})


def make_pdf(*pages, picture=None):
    """
    Each page is (width, height, content). /F1 is a font and /Logo the picture,
    stored as plain pixels, or a JPEG if there is none.
    """
    writer = PdfWriter()
    width, height = (picture or noise()).size
    entries = {} if picture else {"Filter": NameObject("/DCTDecode")}
    logo = stream(
        writer, picture.tobytes() if picture else photo(),
        Type=NameObject("/XObject"), Subtype=NameObject("/Image"),
        Width=NumberObject(width), Height=NumberObject(height),
        ColorSpace=NameObject("/DeviceRGB"), BitsPerComponent=NumberObject(8),
        **entries,
    )
    font = writer._add_object(names(
        Type=NameObject("/Font"), Subtype=NameObject("/Type1"),
        BaseFont=NameObject("/Helvetica"), Encoding=NameObject("/WinAnsiEncoding"),
        FontDescriptor=names(
            Type=NameObject("/FontDescriptor"), FontName=NameObject("/Helvetica"),
            FontFile=stream(writer, FONT),
        ),
    ))
    for width, height, content in pages:
        page = writer.add_blank_page(width=width, height=height)
        resources = names(Font=names(F1=font))
        if b"/Logo" in content:
            resources[NameObject("/XObject")] = names(Logo=logo)
        page[NameObject("/Resources")] = resources
        page[NameObject("/Contents")] = stream(writer, content)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def two_page_pdf(picture=None):
    return make_pdf(
        (612, 792, b"BT /F1 12 Tf 72 700 Td (Annual report) Tj ET\n"
                   b"q 80 0 0 60 100 200 cm /Logo Do Q"),
        (300, 200, b"BT /F1 12 Tf 20 100 Td (Thank you) Tj ET\n"
                   b"q 40 0 0 30 10 10 cm /Logo Do Q"),
        picture=picture,
    )


# --- PDF -------------------------------------------------------------------

@pytest.fixture
def temp_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("picture", [noise(), gradient()], ids=["noise", "gradient"])
def test_pdf_given_as_bytes_keeps_its_parts(temp_folder, picture):
    data = two_page_pdf(picture)
    compressor = PDFSemanticCompressor()
    result = compressor.compress(data)
    restored = compressor.decompress(result.compressed_data, result.metadata)
    parts = msgpack.unpackb(restored)["components"]

    def of_type(name):
        return [part for part in parts if part["type"] == name]

    assert result.original_size == len(data)
    assert [(p["pages"], p["data"].strip()) for p in of_type("text")] == [
        ([1], b"Annual report"), ([2], b"Thank you"),
    ]
    assert [p["data"] for p in of_type("font")] == [FONT]
    layout = json.loads(of_type("layout")[0]["data"])
    assert layout["pages"] == [
        {"page": 1, "width": 612.0, "height": 792.0},
        {"page": 2, "width": 300.0, "height": 200.0},
    ]
    # The logo is stored once, and still there on both pages
    assert (result.metadata["unique_images"], result.metadata["duplicate_images"]) == (1, 1)
    assert [p["pages"] for p in of_type("image")] == [[1], [2]]
    assert [pixels(p["data"]) for p in of_type("image")] == [
        (picture.size, picture.tobytes())] * 2


@pytest.mark.parametrize("data, error", [(two_page_pdf(), None), (b"no PDF", CompressionError)])
def test_pdf_leaves_no_copy_in_the_temp_folder(temp_folder, data, error):
    if error is None:
        PDFSemanticCompressor().compress(data)
    else:
        with pytest.raises(error, match="decomposition failed"):
            PDFSemanticCompressor().compress(data)
    assert list(temp_folder.iterdir()) == []


def test_damaged_pdf_bundle_is_reported():
    with pytest.raises(DecompressionError, match="PDFSemanticCompressor"):
        PDFSemanticCompressor().decompress(b"damaged", {})


# --- rebuilding a PDF from its parts ---------------------------------------

def page_sizes(pdf_bytes):
    return [(float(page.mediabox.width), float(page.mediabox.height))
            for page in PdfReader(io.BytesIO(pdf_bytes)).pages]


def test_pages_rebuilt_from_the_bundle_have_their_size(temp_folder):
    compressor = PDFSemanticCompressor()
    result = compressor.compress(two_page_pdf())
    bundle = compressor.decompress(result.compressed_data, result.metadata)
    rebuilt = PDFReconstructor().reconstruct(bundle)
    assert page_sizes(rebuilt.pdf_bytes) == [(612, 792), (300, 200)]
    assert rebuilt.page_count == 2
    assert rebuilt.text_blocks == 2


def test_pages_without_a_readable_size_become_letter_pages():
    for layout in (b"{}", b"not json", b'{"pages": [{"page": 1}]}'):
        bundle = msgpack.packb({
            "components": [{"type": "layout", "data": layout}],
            "meta": {"page_count": 2},
        })
        assert page_sizes(PDFReconstructor().reconstruct(bundle).pdf_bytes) == [(612, 792)] * 2


def test_reconstructor_refuses_a_damaged_bundle():
    with pytest.raises(DecompressionError, match="PDF reconstruction failed"):
        PDFReconstructor().reconstruct(b"\xc1")


def extract(tmp_path, data):
    path = tmp_path / "input.pdf"
    path.write_bytes(data)
    return PositionalExtractor().extract(str(path))


def test_extractor_finds_text_and_pictures(tmp_path):
    store, bundle = extract(tmp_path, two_page_pdf())
    assert bundle.page_count == 2
    assert [(p.width, p.height) for p in bundle.pages.values()] == [(612, 792), (300, 200)]
    assert all(hashlib.sha256(data).hexdigest() == key for key, data in store.items())
    # One logo for both pages, and one text for each page
    assert sorted(bundle.content_hashes) == sorted(store)
    assert len(store) == 3

    for number, text, bbox in [(1, b"Annual report", [100, 200, 180, 260]),
                               (2, b"Thank you", [10, 10, 50, 40])]:
        (picture,) = bundle.pages[number].elements_of_type("image")
        (words,) = bundle.pages[number].elements_of_type("text")
        assert store[words.content_hash].strip() == text
        assert pixels(store[picture.content_hash]) == pixels(photo())
        assert (picture.meta["width"], picture.meta["height"]) == (40, 30)
        assert picture.bbox == bbox


@pytest.mark.parametrize("content, bbox", [
    # Moved first and scaled afterwards
    (b"1 0 0 1 100 200 cm 80 0 0 60 0 0 cm /Logo Do", [100, 200, 180, 260]),
    # Q undoes what came after q
    (b"q 5 0 0 5 9 9 cm Q 80 0 0 60 1 2 cm /Logo Do", [1, 2, 81, 62]),
    # Origin at the top left, as many programs write it
    (b"1 0 0 -1 0 792 cm 80 0 0 60 10 20 cm /Logo Do", [10, 712, 90, 772]),
    # Turned by 90 degrees
    (b"0 80 -60 0 100 200 cm /Logo Do", [40, 200, 100, 280]),
    # Turned after it was moved and scaled
    (b"0 1 -1 0 300 100 cm 80 0 0 60 10 20 cm /Logo Do", [220, 110, 280, 190]),
    # Not drawn by the page itself, so the place is unknown
    (b"% /Logo", [0, 0, 612, 792]),
])
def test_extractor_finds_where_a_picture_is(tmp_path, content, bbox):
    _, bundle = extract(tmp_path, make_pdf((612, 792, content)))
    (picture,) = bundle.pages[1].elements_of_type("image")
    assert picture.bbox == bbox


def test_manifest_survives_json(tmp_path):
    _, bundle = extract(tmp_path, two_page_pdf())
    bundle.pages[2].rotation = 90
    assert PositionalBundle.from_json(bundle.to_json()) == bundle


def test_rebuilt_pdf_reports_a_picture_that_is_gone(tmp_path):
    _, bundle = extract(tmp_path, two_page_pdf())
    result = PDFReconstructorV2().reconstruct({}, bundle)
    assert page_sizes(result.pdf_bytes) == [(612, 792), (300, 200)]
    assert (result.images_placed, result.images_total) == (0, 2)
    assert [note[:3] for note in result.notes] == ["P1:", "P2:"]


def test_rebuilt_pdf_ignores_unknown_pages_and_empty_boxes():
    box = ElementPosition("image", [5.0, 5.0, 5.0, 5.0], "logo")
    bundle = PositionalBundle("2.0", page_count=2, pages={
        2: PageManifest(2, 300.0, 200.0, [box]),
        7: PageManifest(7, 100.0, 100.0),
    })
    result = PDFReconstructorV2().reconstruct({"logo": photo()}, bundle)
    # Page 1 is not described, so it gets the default size
    assert page_sizes(result.pdf_bytes) == [(612, 792), (300, 200)]
    assert result.images_placed == 0


# --- Office ----------------------------------------------------------------

def make_office(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return out.getvalue()


@pytest.mark.parametrize("main_part, office_format", [
    ("word/document.xml", "DOCX"),
    ("xl/workbook.xml", "XLSX"),
    ("ppt/presentation.xml", "PPTX"),
])
def test_office_keeps_every_part(main_part, office_format):
    files = {
        main_part: "<text>Rp 1.000 é 字</text>".encode() * 50,
        "media/photo.jpg": photo(),
        "media/same photo.jpg": photo(),
        "fonts/font1.odttf": FONT,
        "printerSettings1.bin": bytes(range(256)),
        "empty.xml": b"",
        "empty.bin": b"",
    }
    compressor = OfficeSemanticCompressor()
    result = compressor.compress(make_office(files))
    restored = compressor.decompress(result.compressed_data, result.metadata)
    with zipfile.ZipFile(io.BytesIO(restored)) as archive:
        assert {name: archive.read(name) for name in archive.namelist()} == files
    assert result.metadata == {"office_format": office_format, "component_count": 7}


def test_office_keeps_the_pixels_of_a_gradient():
    drawn = encode(gradient(), "PNG")
    compressor = OfficeSemanticCompressor()
    result = compressor.compress(
        make_office({"ppt/presentation.xml": b"<p/>", "ppt/media/image1.png": drawn})
    )
    restored = compressor.decompress(result.compressed_data, result.metadata)
    with zipfile.ZipFile(io.BytesIO(restored)) as archive:
        assert pixels(archive.read("ppt/media/image1.png")) == pixels(drawn)


def test_office_refuses_other_zip_files():
    with pytest.raises(CompressionError, match="unrecognised Office format"):
        OfficeSemanticCompressor().compress(make_office({"notes.txt": b"hello"}))


def test_office_refuses_a_file_with_a_damaged_part():
    """It must not leave the part out and call that a success."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("word/document.xml", b"<w:document/>")
        archive.writestr("word/styles.xml", b"<styles>blue</styles>")
    damaged = out.getvalue().replace(b"blue", b"glue")
    with pytest.raises(CompressionError, match="word/styles.xml"):
        OfficeSemanticCompressor().compress(damaged)


# --- JSON ------------------------------------------------------------------

def as_json(rows):
    return json.dumps(rows, ensure_ascii=False).encode()


# One column each: the order of several columns differs from run to run
@pytest.mark.parametrize("values", [
    [0, -1, 1, 127, -128, 10**6, -(10**12), 2**53] * 40,
    [0.1, -0.0, 1e300, 5e-324, 3.0] * 60,
    [True, False, False, True, True] * 41,
    ["Ångström", "日本", "", None, 'quote " and \\'] * 60,
], ids=["int", "float", "bool", "text"])
def test_json_column_round_trip(values):
    data = as_json([{"value": value} for value in values])
    compressor = SemanticJSONCompressor()
    result = compressor.compress(data)
    assert compressor.decompress(result.compressed_data, result.metadata) == data
    assert result.compressed_size < len(data)
    assert result.metadata["rows"] == len(values)


@pytest.mark.parametrize("data, message", [
    (b'[{"a": 1}]', "too small"),
    (b'[{"a": 1},' * 300, "invalid JSON"),
    (as_json({"rows": ["x" * 3000]}), "not a uniform array"),
    (as_json([{"a": "x" * 3000}] * 9), "not a uniform array"),
    (as_json(list(range(1000))), "uniform schema"),
    (as_json([{}] * 1000), "uniform schema"),
    (as_json([{"a": 1}, {"b": 2}] * 200), "uniform schema"),
])
def test_json_that_is_not_a_table_is_refused(data, message):
    with pytest.raises(CompressionError, match=message):
        SemanticJSONCompressor().compress(data)


@pytest.mark.parametrize("values", [
    [1, 2, None] * 200,
    [None] * 500,
    [2**63, 2**70] * 100,
    [1.5, 2] * 200,
    [{"nested": 1}, [1, 2]] * 200,
], ids=["missing numbers", "only null", "big numbers", "mixed numbers", "nested"])
def test_json_that_would_change_is_never_written(tmp_path, values):
    source, packed = tmp_path / "input.json", tmp_path / "input.air"
    source.write_bytes(as_json([{"value": value} for value in values]))
    orchestrator = CompressionOrchestrator()
    orchestrator._selector.select = lambda report: [
        StrategyCandidate("semantic_json", 1.0, 1, "test")
    ]
    with pytest.raises(CompressionError, match="All strategies failed"):
        orchestrator.compress_file(str(source), str(packed))
    assert not packed.exists()

    restored = tmp_path / "restored.json"
    CompressionOrchestrator().compress_file(str(source), str(packed))
    CompressionOrchestrator().decompress_file(str(packed), str(restored))
    assert restored.read_bytes() == source.read_bytes()


def test_damaged_json_table_is_reported():
    compressor = SemanticJSONCompressor()
    result = compressor.compress(as_json([{"value": i} for i in range(500)]))
    with pytest.raises(DecompressionError, match="SemanticJSON"):
        compressor.decompress(result.compressed_data[:-5], result.metadata)
