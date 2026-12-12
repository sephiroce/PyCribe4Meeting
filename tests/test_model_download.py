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
        assert all(url in preview for url in download.FILES.values())
        return answer

    monkeypatch.setattr(sys, "argv", ["download.py", *args])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: interactive)
    monkeypatch.setattr("builtins.input", confirm)
    monkeypatch.setattr(download, "install_approved_models", lambda: calls.append("approved"))
    assert download.main() == code
    assert bool(calls) is approved
    if not interactive:
        preview = capsys.readouterr().out
        assert all(url in preview for url in download.FILES.values())


def test_rejects_redirect_to_unapproved_host_or_protocol():
    redirects = download.PublisherRedirects("github.com")
    request = Request("https://github.com/k2-fsa/sherpa-onnx")
    allowed = redirects.redirect_request(
        request, None, 302, "", {}, "https://release-assets.githubusercontent.com/model.onnx",
    )
    assert allowed.full_url.startswith("https://release-assets.githubusercontent.com/")
    for url in ("https://example.net/model.onnx", "http://release-assets.githubusercontent.com/m"):
        with pytest.raises(ValueError, match="허용되지 않은"):
            redirects.redirect_request(request, None, 302, "", {}, url)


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
