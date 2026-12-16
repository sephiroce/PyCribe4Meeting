from hashlib import sha256
from io import BytesIO
import sys
from urllib.request import Request

import pytest

from scripts import download


@pytest.mark.parametrize("args,interactive,answer,approved,code", [
    ([], False, None, False, 0),
    (["--download"], False, "OK", False, 1),
    (["--download"], True, "cancel", False, 0),
    (["--download"], True, "OK", True, 0),
])
def test_cli_lists_sources_before_approval(monkeypatch, capsys, args, interactive, answer, approved, code):
    calls = []

    def confirm(prompt):
        preview = capsys.readouterr().out
        assert all(download.FILES[file] in preview for file in download.DEFAULT_FILES)
        assert download.PYANNOTE_FP32 not in preview
        assert download.MODEL_SIZE_SUMMARY in preview
        return answer

    monkeypatch.setattr(sys, "argv", ["download.py", *args])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: interactive)
    monkeypatch.setattr("builtins.input", confirm)
    monkeypatch.setattr(download, "install_approved_models", lambda **_: calls.append("approved"))
    assert download.main() == code
    assert bool(calls) is approved
    if not interactive:
        preview = capsys.readouterr().out
        assert all(download.FILES[file] in preview for file in download.DEFAULT_FILES)


def test_cli_displays_and_approves_only_the_selected_model(monkeypatch, capsys):
    calls = []

    def confirm(prompt):
        preview = capsys.readouterr().out
        assert download.FILES["campplus.onnx"] in preview
        assert download.FILES[download.SEGMENTATION_PATH] not in preview
        assert download.ZIPFORMER not in preview
        assert download.MODELS["campp"].size_summary in preview
        return "OK"

    monkeypatch.setattr(sys, "argv", ["download.py", "--download", "--model", "campp"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", confirm)
    monkeypatch.setattr(download, "install_approved_models", lambda *, model: calls.append(model))
    assert download.main() == 0
    assert calls == ["campp"]


@pytest.mark.parametrize("model", download.MODELS)
def test_selected_model_download_does_not_touch_other_models(monkeypatch, tmp_path, model):
    downloads = []
    monkeypatch.setattr(download, "download", lambda url, *_: downloads.append(url))
    monkeypatch.setattr(download, "install_segmentation", lambda *_: downloads.append(download.FILES[download.SEGMENTATION_PATH]))
    download.install_approved_models(model=model, root=tmp_path)
    assert downloads == [download.FILES[file] for file in download.MODELS[model].files]
    assert download.check_models(tmp_path, model=model) == list(download.MODELS[model].files)


def test_rejects_redirect_to_unapproved_host_or_protocol():
    redirects = download.PublisherRedirects("github.com")
    request = Request("https://github.com/k2-fsa/sherpa-onnx")
    allowed = redirects.redirect_request(
        request, None, 302, "", {}, "https://release-assets.githubusercontent.com/model.onnx",
    )
    assert allowed.full_url.startswith("https://release-assets.githubusercontent.com/")
    for url in ("https://example.net/model.onnx", "http://release-assets.githubusercontent.com/m",
                "https://us.aws.cdn.hf.co/model.onnx"):
        with pytest.raises(ValueError, match="허용되지 않은"):
            redirects.redirect_request(request, None, 302, "", {}, url)


@pytest.mark.parametrize("cdn", ["us.aws.cdn.hf.co", "us.gcp.cdn.hf.co"])
def test_zipformer_accepts_official_hugging_face_cdn_only(cdn):
    redirects = download.PublisherRedirects("huggingface.co")
    request = Request(download.FILES[download.DEFAULT_FILES[0]])
    redirect = redirects.redirect_request(request, None, 302, "", {}, f"https://{cdn}/model.onnx")
    assert redirect.host == cdn
    for host in (f"{cdn}.example.net", "unlisted.cdn.hf.co"):
        with pytest.raises(ValueError):
            redirects.redirect_request(request, None, 302, "", {}, f"https://{host}/model.onnx")


@pytest.mark.parametrize("url", [
    "https://example.net/model.onnx",
    "https://huggingface.co.example.net/model.onnx",
    "https://release-assets.githubusercontent.com/model.onnx",
    "https://us.aws.cdn.hf.co/model.onnx",
    "http://github.com/model.onnx",
    "https://github.com:8443/model.onnx",
    "https://user:secret@huggingface.co/model.onnx",
])
def test_rejects_unapproved_starting_url_before_opening_connection(monkeypatch, tmp_path, url):
    def open_connection(*_):
        pytest.fail("Unapproved URL reached the network")

    monkeypatch.setattr(download, "build_opener", open_connection)
    with pytest.raises(ValueError, match="허용되지 않은") as error:
        download.download(url, tmp_path / "model.onnx", None, lambda _: None)
    assert "secret" not in str(error.value)


def test_bad_digest_leaves_existing_model_in_place(monkeypatch, tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"old-model")

    class Response:
        def open(self, url, timeout):
            return BytesIO(b"wrong-model")

    monkeypatch.setattr(download, "build_opener", lambda handler: Response())
    with pytest.raises(ValueError, match="SHA-256"):
        download.download("https://github.com/model.onnx", model,
                          sha256(b"right-model").hexdigest(), lambda _: None)
    assert model.read_bytes() == b"old-model"


@pytest.mark.parametrize("second_valid", [True, False])
def test_overwrite_stages_every_file_in_the_selected_model(monkeypatch, tmp_path, second_valid):
    model = "zipformer"
    files = download.MODELS[model].files
    expected = {file: file.encode() for file in files}
    original = dict(expected)
    original[files[1]] = b"damaged model"
    for file, content in original.items():
        target = tmp_path / file
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(content)
        monkeypatch.setitem(download.CHECKSUMS, file, sha256(expected[file]).hexdigest())

    class Publisher:
        def open(self, url, timeout):
            assert all((tmp_path / file).read_bytes() == content for file, content in original.items())
            file = next(file for file in files if download.FILES[file] == url)
            requests.append(file)
            return BytesIO(expected[file] if second_valid or file != files[1] else b"bad download")

    requests = []
    monkeypatch.setattr(download, "build_opener", lambda _: Publisher())
    if second_valid:
        download.install_approved_models(root=tmp_path, model=model, overwrite=True)
        assert requests == list(files)
        assert not download.check_models(tmp_path, model=model)
    else:
        with pytest.raises(ValueError, match="SHA-256"):
            download.install_approved_models(root=tmp_path, model=model, overwrite=True)
        assert requests == list(files[:2])
        assert all((tmp_path / file).read_bytes() == content for file, content in original.items())


@pytest.mark.parametrize("has_length", [True, False])
def test_transfer_progress_tracks_received_bytes_without_replacing_unverified_files(monkeypatch, tmp_path, has_length):
    model = tmp_path / "model.onnx"
    content = b"model-data" * 60000
    received = []
    response = BytesIO(content)
    response.headers = {"Content-Length": str(len(content))} if has_length else {}

    class Response:
        def open(self, url, timeout):
            return response

    def progress(count, total):
        assert not model.exists()
        received.append((count, total))

    monkeypatch.setattr(download, "build_opener", lambda handler: Response())
    download.download("https://github.com/model.onnx", model, sha256(content).hexdigest(), lambda _: None, progress)
    total = len(content) if has_length else None
    assert received == [(0, total), (512 * 1024, total), (len(content), total)]
    assert model.read_bytes() == content


def test_default_model_is_checked_before_loading(tmp_path, monkeypatch):
    from app.models import Settings

    monkeypatch.setattr(download, "ROOT", tmp_path)
    relative = "zipformer/tokens.txt"
    tokens = tmp_path / relative
    tokens.parent.mkdir()
    tokens.write_bytes(b"damaged download")
    settings = Settings({"tokens": tokens})
    settings.check_files(keys=("tokens",))
    with pytest.raises(ValueError, match="SHA-256"):
        settings.check_files(keys=("tokens",), verify_checksum=True)



def test_model_choices_are_complete_and_use_separate_paths(monkeypatch, tmp_path):
    from app.models import ROOT, Settings

    monkeypatch.setattr(download, "ROOT", tmp_path)
    settings = Settings.load(ROOT / "configs/default.json")
    settings = Settings({key: tmp_path / path.relative_to(ROOT / "models") for key, path in settings.models.items()})
    assert settings.active_models() == download.DEFAULT_MODELS
    alternatives = ("zipformer-fp32", "pyannote-fp32", "eres2netv2")
    for key in alternatives:
        settings = settings.with_model(key)
    assert settings.active_models() == alternatives
    assert set(download.FILES) == set(download.CHECKSUMS)
    assert sum(len(spec.files) for spec in download.MODELS.values()) == len(download.FILES)
    assert {key for key in settings.models} == {"encoder", "decoder", "joiner", "tokens", "segmentation", "embedding"}
