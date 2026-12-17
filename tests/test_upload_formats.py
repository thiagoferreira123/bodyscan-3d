"""
Uploads só podem ser decodificados como JPEG, PNG ou WebP.

O content-type que chega da API (sempre "image/jpeg") é só um rótulo: o
Pillow escolhe o decodificador pelo CONTEÚDO. Sem restrição, um TIFF,
JPEG 2000, SPIDER, FlashPix etc. enviado como "foto" atinge decodificadores
com estouros de memória conhecidos (GHSA-78g4-xqwv-q3g8, GHSA-g842-9rc4-69pw,
GHSA-5x8w-8jj5-q52h...). As imagens daqui são sintéticas e inofensivas.
"""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main, segment
from app.preprocess import preprocess_image


def _image_bytes(fmt: str, **save_kwargs) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 96), (180, 180, 180)).save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _mpo_bytes() -> bytes:
    """JPEG multi-quadro, como o de algumas câmeras de celular."""
    first = Image.new("RGB", (64, 96), (180, 180, 180))
    second = Image.new("RGB", (64, 96), (90, 90, 90))
    buf = io.BytesIO()
    first.save(buf, format="MPO", save_all=True, append_images=[second])
    return buf.getvalue()


# --- preprocess_image ------------------------------------------------------

@pytest.mark.parametrize("fmt", ["TIFF", "BMP", "GIF"])
def test_preprocess_rejects_content_that_is_not_jpeg_png_or_webp(fmt: str) -> None:
    with pytest.raises(ValueError, match="JPEG, PNG or WebP"):
        preprocess_image(_image_bytes(fmt))


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_preprocess_still_accepts_allowed_formats(fmt: str) -> None:
    tensor = preprocess_image(_image_bytes(fmt))
    assert tuple(tensor.shape) == (1, 1, 224, 224)


def test_preprocess_still_accepts_multi_frame_phone_jpeg() -> None:
    data = _mpo_bytes()
    assert Image.open(io.BytesIO(data)).format == "MPO"
    assert tuple(preprocess_image(data).shape) == (1, 1, 224, 224)


def test_preprocess_rejects_bytes_that_are_not_an_image() -> None:
    with pytest.raises(ValueError, match="JPEG, PNG or WebP"):
        preprocess_image(b"not an image at all")


# --- segment.photo_to_silhouette ------------------------------------------

@pytest.fixture
def fake_rembg(monkeypatch: pytest.MonkeyPatch) -> list[Image.Image]:
    """Troca o rembg por um recorte que devolve a pessoa inteira opaca."""
    import rembg

    calls: list[Image.Image] = []

    def fake_remove(img: Image.Image, session: object = None) -> Image.Image:
        calls.append(img)
        return Image.new("RGBA", img.size, (255, 255, 255, 255))

    monkeypatch.setattr(rembg, "remove", fake_remove)
    monkeypatch.setattr(segment, "_session", lambda: object())
    return calls


def test_segment_rejects_tiff_before_segmenting(fake_rembg: list[Image.Image]) -> None:
    with pytest.raises(ValueError, match="JPEG, PNG or WebP"):
        segment.photo_to_silhouette(_image_bytes("TIFF"))
    assert fake_rembg == []


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_segment_still_segments_allowed_formats(fmt: str, fake_rembg: list[Image.Image]) -> None:
    silhouette = segment.photo_to_silhouette(_image_bytes(fmt))
    assert silhouette is not None
    assert Image.open(io.BytesIO(silhouette)).format == "PNG"
    assert len(fake_rembg) == 1


# --- POST /api/v1/analyze --------------------------------------------------

@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Cliente sem lifespan: os modelos reais não são carregados."""
    dummy = SimpleNamespace(
        stage_a_model=None, stage_a_scaler=None, stage_b_male={}, stage_b_female={},
    )
    monkeypatch.setattr(main, "get_models", lambda: dummy)
    return TestClient(main.app)


def _post(client: TestClient, front: bytes, side: bytes):
    # A API Nest rotula os dois arquivos como image/jpeg, qualquer que seja o conteúdo.
    return client.post(
        "/api/v1/analyze",
        files={
            "front_image": ("front.jpg", front, "image/jpeg"),
            "side_image": ("side.jpg", side, "image/jpeg"),
        },
        data={"age": "30", "height_cm": "170", "weight_kg": "70", "gender": "F"},
    )


def test_analyze_returns_400_when_front_is_tiff_labelled_as_jpeg(client: TestClient) -> None:
    res = _post(client, _image_bytes("TIFF"), _image_bytes("JPEG"))
    assert res.status_code == 400
    assert "JPEG, PNG or WebP" in res.json()["detail"]


def test_analyze_returns_400_when_side_is_tiff_labelled_as_jpeg(client: TestClient) -> None:
    res = _post(client, _image_bytes("JPEG"), _image_bytes("TIFF"))
    assert res.status_code == 400
    assert "JPEG, PNG or WebP" in res.json()["detail"]


def test_analyze_keeps_500_for_failures_that_are_not_the_image_format(client: TestClient) -> None:
    # Formato válido passa da checagem; o modelo falso quebra depois -> erro do servidor.
    res = _post(client, _image_bytes("JPEG"), _image_bytes("PNG"))
    assert res.status_code == 500
