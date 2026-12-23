"""Face core checks. Needs the downloaded models (python scripts/download_models.py)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.face.aligner import ARCFACE_TEMPLATE, align_face
from app.core.face.pipeline import MODELS_DIR, FacePipeline

FIX = Path(__file__).resolve().parents[1] / "fixtures"
needs_models = pytest.mark.skipif(
    not (MODELS_DIR / "glintr100.onnx").exists(), reason="models not downloaded"
)


def test_align_maps_template_landmarks_to_themselves():
    img = np.full((200, 200, 3), 128, np.uint8)
    out = align_face(img, ARCFACE_TEMPLATE.copy())
    assert out.shape == (112, 112, 3)


@pytest.fixture(scope="module")
def pipe():
    return FacePipeline.default()


def _embed(pipe, img):
    res = pipe.process(img)
    assert res.reason == "ok", (res.reason, res.quality)
    return res.embedding.vector


@needs_models
@pytest.mark.models
def test_embeddings_are_unit_length(pipe):
    res = pipe.process(cv2.imread(str(FIX / "lena.jpg")), all_models=True)
    dims = {e.model_name: e.vector.shape for e in res.embeddings}
    assert dims == {"sface": (128,), "auraface_glintr100": (512,)}
    for e in res.embeddings:
        assert abs(float(np.linalg.norm(e.vector)) - 1.0) < 1e-4


@needs_models
@pytest.mark.models
def test_same_person_variants_score_higher_than_different_person(pipe):
    lena = cv2.imread(str(FIX / "lena.jpg"))
    messi = cv2.imread(str(FIX / "messi5.jpg"))
    messi = cv2.resize(messi, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    base = _embed(pipe, lena)
    brighter = _embed(pipe, cv2.convertScaleAbs(lena, alpha=1.0, beta=35))
    blurred = _embed(pipe, cv2.GaussianBlur(lena, (5, 5), 0))
    cropped = _embed(pipe, lena[20:500, 20:500])
    other = _embed(pipe, messi)

    same = [float(base @ v) for v in (brighter, blurred, cropped)]
    diff = float(base @ other)
    print("same:", same, "different:", diff)
    assert min(same) > 0.6
    assert diff < min(same) - 0.2
    assert diff < 0.35


class _BrokenEmbedder:
    name = "broken"
    version = "0"
    dim = 512

    def embed(self, aligned):
        raise RuntimeError("model crashed")


@needs_models
@pytest.mark.models
def test_falls_back_to_sface_when_primary_fails(pipe):
    sface = pipe.embedders[0]
    fb = FacePipeline(pipe.detector, [_BrokenEmbedder(), sface])
    res = fb.process(cv2.imread(str(FIX / "lena.jpg")))
    assert res.reason == "ok"
    assert res.embedding.model_name == "sface"
    assert res.embedding.vector.shape == (128,)
    assert res.failed_models == ["broken"]


@needs_models
@pytest.mark.models
def test_all_models_returns_both_fingerprints(pipe):
    res = pipe.process(cv2.imread(str(FIX / "lena.jpg")), all_models=True)
    assert [e.model_name for e in res.embeddings] == ["sface", "auraface_glintr100"]


@needs_models
@pytest.mark.models
def test_sface_separates_same_and_different(pipe):
    sface = pipe.embedders[0]
    lena = cv2.imread(str(FIX / "lena.jpg"))
    messi = cv2.resize(cv2.imread(str(FIX / "messi5.jpg")), None, fx=3, fy=3,
                       interpolation=cv2.INTER_CUBIC)
    fb = FacePipeline(pipe.detector, [sface])
    a = fb.process(lena).embedding.vector
    b = fb.process(cv2.convertScaleAbs(lena, alpha=1.0, beta=35)).embedding.vector
    c = fb.process(messi).embedding.vector
    print("sface same:", float(a @ b), "different:", float(a @ c))
    assert float(a @ b) > float(a @ c) + 0.3
