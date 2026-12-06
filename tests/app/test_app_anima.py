from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self
from urllib.error import HTTPError
from urllib.request import Request

import app_anima
import pytest
from app_anima import (
    DEFAULT_ANIMA_REPO_ID,
    MAX_AREA,
    AnimaSetup,
    StripAuthOnRedirect,
    fit_transformer_config,
    local_filename,
    resolve_size,
    split_anima_checkpoint,
    upscale_size,
)

if TYPE_CHECKING:
    from pathlib import Path

TRANSFORMER_URL = "https://huggingface.co/org/repo/blob/main/split_files/diffusion_models/anima-turbo.safetensors"
CIVITAI_URL = "https://civitai.com/api/download/models/3335043"


class TestSplitAnimaCheckpoint:
    # The original Cosmos layout uses `net.`; ComfyUI repacks such as
    # anima-turbo-v1.1 use the full-model `model.diffusion_model.` prefix.
    @pytest.mark.parametrize("prefix", ["net.", "model.diffusion_model.", "diffusion_model.", ""])
    def test_separates_the_llm_adapter_from_the_transformer(self, prefix: str) -> None:
        state_dict = {
            f"{prefix}x_embedder.proj.1.weight": 1,
            f"{prefix}blocks.0.self_attn.q_proj.weight": 2,
            f"{prefix}llm_adapter.embed.weight": 3,
            f"{prefix}llm_adapter.blocks.0.cross_attn.k_proj.weight": 4,
        }

        transformer, text_conditioner = split_anima_checkpoint(state_dict)

        # Normalized to `net.`, which the Cosmos converter strips itself.
        assert transformer == {
            "net.x_embedder.proj.1.weight": 1,
            "net.blocks.0.self_attn.q_proj.weight": 2,
        }
        assert text_conditioner == {
            "embed.weight": 3,
            "blocks.0.cross_attn.k_proj.weight": 4,
        }


class TestFitTransformerConfig:
    def test_matches_num_layers_to_the_blocks_in_the_checkpoint(self) -> None:
        # Merges such as Anima-2.9B stack 40 blocks on the 28-block base.
        config = {"num_layers": 28, "num_attention_heads": 16}
        state_dict = {
            "patch_embed.proj.weight": 0,
            "transformer_blocks.0.attn1.to_q.weight": 1,
            "transformer_blocks.39.ff.net.2.weight": 2,
        }

        fitted = fit_transformer_config(config, state_dict)

        assert fitted == {"num_layers": 40, "num_attention_heads": 16}
        # The repo config is left untouched.
        assert config["num_layers"] == 28

    def test_keeps_the_config_without_any_blocks(self) -> None:
        config = {"num_layers": 28}

        assert fit_transformer_config(config, {"patch_embed.proj.weight": 0}) == config


class TestResolveSize:
    @pytest.mark.parametrize(
        ("height", "width", "expected"),
        [
            (1024, 1024, (1024, 1024)),
            (1000, 1500, (1008, 1504)),
            (512, 512, (512, 512)),
            (1536, 1536, (1536, 1536)),
        ],
    )
    def test_rounds_to_a_multiple_of_16(
        self, height: int, width: int, expected: tuple[int, int]
    ) -> None:
        assert resolve_size(height, width) == expected

    @pytest.mark.parametrize(("height", "width"), [(256, 512), (2048, 1536)])
    def test_rejects_sizes_outside_the_supported_area(self, height: int, width: int) -> None:
        with pytest.raises(ValueError, match="outside the supported area"):
            resolve_size(height, width)


class TestUpscaleSize:
    def test_small_images_are_doubled(self) -> None:
        assert upscale_size(512, 768) == (1024, 1536)

    def test_large_images_are_capped_at_the_max_area(self) -> None:
        assert upscale_size(1024, 1024) == (1536, 1536)

    @pytest.mark.parametrize(("height", "width"), [(832, 1216), (1024, 1536), (1536, 1536)])
    def test_result_never_exceeds_the_max_area(self, height: int, width: int) -> None:
        new_height, new_width = upscale_size(height, width)

        assert new_height * new_width <= MAX_AREA
        assert new_height % 16 == 0
        assert new_width % 16 == 0


def make_config(loras: list[dict[str, Any]] | None = None, **model_overrides: object) -> dict[str, Any]:
    model: dict[str, Any] = {"name": "anima-turbo"}
    model.update(model_overrides)
    anima: dict[str, Any] = {"model": model}
    if loras is not None:
        anima["loras"] = loras
    return {"anima": anima}


class Downloads:
    """Records what AnimaSetup would have fetched and converted."""

    def __init__(self) -> None:
        self.snapshots: list[dict[str, Any]] = []
        self.files: list[tuple[str, Path, str, str]] = []
        self.conversions: list[tuple[Path, Path]] = []


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Downloads:
    recorded = Downloads()

    def fake_snapshot_download(**kwargs: Any) -> str:  # noqa: ANN401 - mirrors snapshot_download
        recorded.snapshots.append(kwargs)
        return kwargs.get("local_dir", "")

    def fake_download_file(url: str, dest_dir: Path, hf_token: str, civitai_token: str) -> Path:
        recorded.files.append((url, dest_dir, hf_token, civitai_token))
        dest = tmp_path / "downloaded.safetensors"
        dest.write_bytes(b"")
        return dest

    def fake_convert(checkpoint_path: Path, model_path: Path) -> None:
        recorded.conversions.append((checkpoint_path, model_path))

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(app_anima, "download_file", fake_download_file)
    monkeypatch.setattr(app_anima, "convert_single_file", fake_convert)
    monkeypatch.setattr(app_anima, "MODEL_VOLUME_PATH", str(tmp_path / "vol"))
    return recorded


class TestAnimaSetupValidation:
    @pytest.mark.parametrize(
        ("config", "message"),
        [
            ({}, "anima is required"),
            ({"anima": {}}, "anima.model.name is required"),
            ({"anima": {"model": {}}}, "anima.model.name is required"),
            (make_config(loras=[{"name": "x"}]), "needs a url"),
            (make_config(transformer_url="https://civitai.com/models/2945327/x"), "Download button"),
            (make_config(loras=[{"url": "https://civitai.com/models/1"}]), "Download button"),
        ],
    )
    def test_rejects_invalid_config(self, config: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            AnimaSetup(config, "")


class TestAnimaSetupDownloadModel:
    def test_downloads_the_default_repo_without_a_transformer_url(
        self, downloads: Downloads
    ) -> None:
        expected_auth = "hf-token"

        AnimaSetup(make_config(), expected_auth).download_model()

        assert len(downloads.snapshots) == 1
        snapshot = downloads.snapshots[0]
        assert snapshot["repo_id"] == DEFAULT_ANIMA_REPO_ID
        assert snapshot["token"] == expected_auth
        assert snapshot["local_dir"].endswith("/anima-turbo")
        assert snapshot["ignore_patterns"] == ["*.md"]
        assert downloads.files == []
        assert downloads.conversions == []

    @pytest.mark.usefixtures("downloads")
    def test_is_downloaded_only_after_a_complete_download(self) -> None:
        setup = AnimaSetup(make_config(), "")
        # A directory left by a failed run must not count as downloaded.
        setup.model_path.mkdir(parents=True)
        assert not setup.is_downloaded

        setup.download_model()

        assert setup.is_downloaded

    @pytest.mark.usefixtures("downloads")
    def test_failed_conversion_leaves_the_model_not_downloaded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing_convert(_checkpoint_path: Path, _model_path: Path) -> None:
            msg = "key mismatch"
            raise RuntimeError(msg)

        monkeypatch.setattr(app_anima, "convert_single_file", failing_convert)
        setup = AnimaSetup(make_config(transformer_url=TRANSFORMER_URL), "")

        with pytest.raises(RuntimeError, match="key mismatch"):
            setup.download_model()

        assert not setup.is_downloaded

    def test_repo_id_can_be_overridden_and_empty_token_is_none(
        self, downloads: Downloads
    ) -> None:
        AnimaSetup(make_config(repo_id="me/anima"), "").download_model()

        assert downloads.snapshots[0]["repo_id"] == "me/anima"
        assert downloads.snapshots[0]["token"] is None

    def test_transformer_url_skips_repo_weights_and_converts_the_single_file(
        self, downloads: Downloads
    ) -> None:
        setup = AnimaSetup(make_config(transformer_url=TRANSFORMER_URL), "hf-token")

        setup.download_model()

        skipped = downloads.snapshots[0]["ignore_patterns"]
        assert "transformer/*.safetensors" in skipped
        assert "text_conditioner/*.safetensors" in skipped
        assert [(url, hf, civitai) for url, _, hf, civitai in downloads.files] == [
            (TRANSFORMER_URL, "hf-token", ""),
        ]
        assert len(downloads.conversions) == 1
        checkpoint_path, model_path = downloads.conversions[0]
        assert model_path == setup.model_path
        # The single file is removed once converted.
        assert not checkpoint_path.exists()

    def test_civitai_transformer_url_is_downloaded_with_the_civitai_token(
        self, downloads: Downloads
    ) -> None:
        setup = AnimaSetup(
            make_config(transformer_url=CIVITAI_URL),
            "hf-token",
            "civitai-token",
        )

        setup.download_model()

        assert [(url, hf, civitai) for url, _, hf, civitai in downloads.files] == [
            (CIVITAI_URL, "hf-token", "civitai-token"),
        ]
        assert len(downloads.conversions) == 1


class TestAnimaSetupDownloadLoras:
    def test_downloads_missing_loras_into_the_model_directory(
        self, downloads: Downloads
    ) -> None:
        setup = AnimaSetup(
            make_config(
                loras=[
                    {"url": "https://example.com/a.safetensors"},
                    {"url": "https://example.com/b.safetensors", "scale": 0.5},
                ],
            ),
            "",
        )
        lora_dir = setup.model_path / "loras"
        lora_dir.mkdir(parents=True)
        (lora_dir / "a.safetensors").write_bytes(b"")

        setup.download_loras()

        assert [(url, dest) for url, dest, _, _ in downloads.files] == [
            ("https://example.com/b.safetensors", lora_dir),
        ]

    def test_skips_a_civitai_lora_that_is_already_downloaded(
        self, downloads: Downloads
    ) -> None:
        setup = AnimaSetup(
            make_config(
                loras=[
                    {"url": "https://civitai.com/api/download/models/1"},
                    {"url": "https://civitai.com/api/download/models/2?type=Model&format=SafeTensor"},
                ],
            ),
            "",
        )
        lora_dir = setup.model_path / "loras"
        lora_dir.mkdir(parents=True)
        (lora_dir / "civitai-1.safetensors").write_bytes(b"")

        setup.download_loras()

        assert [url for url, _, _, _ in downloads.files] == [
            "https://civitai.com/api/download/models/2?type=Model&format=SafeTensor",
        ]


class TestLocalFilename:
    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            (TRANSFORMER_URL, "anima-turbo.safetensors"),
            ("https://example.com/dir/lora.safetensors?download=true", "lora.safetensors"),
            (CIVITAI_URL, "civitai-3335043.safetensors"),
            (f"{CIVITAI_URL}?type=Model&format=SafeTensor", "civitai-3335043.safetensors"),
            ("https://www.civitai.com/api/download/models/7/", "civitai-7.safetensors"),
        ],
    )
    def test_returns_the_file_name_to_save_as(self, url: str, expected: str) -> None:
        assert local_filename(url) == expected

    @pytest.mark.parametrize(
        "url",
        [
            "https://civitai.com/models/2945327/prefect-anima",
            "https://civitai.com/api/download/models/latest",
        ],
    )
    def test_rejects_civitai_urls_other_than_download_links(self, url: str) -> None:
        with pytest.raises(ValueError, match="Download button"):
            local_filename(url)


class FakeResponse:
    def __init__(self, body: bytes, content_type: str = "application/octet-stream") -> None:
        self.body = body
        self.read_once = False
        self.headers = {"Content-Type": content_type}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self, _size: int = -1) -> bytes:
        if self.read_once:
            return b""
        self.read_once = True
        return self.body


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Serve every request with a fixed body and record the requests."""
    requests: list[Any] = []

    def fake_open_url(req: Any) -> FakeResponse:  # noqa: ANN401 - mirrors OpenerDirector.open
        requests.append(req)
        return FakeResponse(b"weights")

    monkeypatch.setattr(app_anima, "open_url", fake_open_url)
    return requests


class TestDownloadFile:
    def test_streams_a_blob_url_as_resolve_with_the_hf_token(
        self, opened: list[Any], tmp_path: Path
    ) -> None:
        expected_auth = "hf-token"

        dest = app_anima.download_file(TRANSFORMER_URL, tmp_path / "out", expected_auth, "civitai-token")

        assert dest == tmp_path / "out" / "anima-turbo.safetensors"
        assert dest.read_bytes() == b"weights"
        assert "/resolve/" in opened[0].full_url
        assert opened[0].get_header("Authorization") == f"Bearer {expected_auth}"

    def test_saves_a_civitai_download_with_the_civitai_token(
        self, opened: list[Any], tmp_path: Path
    ) -> None:
        expected_auth = "civitai-token"

        dest = app_anima.download_file(CIVITAI_URL, tmp_path, "hf-token", expected_auth)

        assert dest == tmp_path / "civitai-3335043.safetensors"
        assert dest.read_bytes() == b"weights"
        assert opened[0].get_header("Authorization") == f"Bearer {expected_auth}"

    def test_sends_no_token_to_other_hosts(self, opened: list[Any], tmp_path: Path) -> None:
        app_anima.download_file("https://example.com/a.safetensors", tmp_path, "hf-token", "civitai-token")

        assert opened[0].get_header("Authorization") is None

    def test_a_civitai_auth_error_points_at_the_token(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def unauthorized(req: Any) -> FakeResponse:  # noqa: ANN401 - mirrors OpenerDirector.open
            raise HTTPError(req.full_url, 401, "Unauthorized", None, None)  # type: ignore[arg-type]

        monkeypatch.setattr(app_anima, "open_url", unauthorized)

        with pytest.raises(ValueError, match="CIVITAI_TOKEN"):
            app_anima.download_file(CIVITAI_URL, tmp_path, "", "")

    def test_a_civitai_login_page_points_at_the_token_and_is_not_saved(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Without a key, Civitai redirects to its login page with HTTP 200.
        def login_page(_req: Any) -> FakeResponse:  # noqa: ANN401 - mirrors OpenerDirector.open
            return FakeResponse(b"<html></html>", "text/html; charset=utf-8")

        monkeypatch.setattr(app_anima, "open_url", login_page)

        with pytest.raises(ValueError, match="CIVITAI_TOKEN"):
            app_anima.download_file(CIVITAI_URL, tmp_path, "", "")

        assert list(tmp_path.iterdir()) == []

    def test_rejects_an_html_page_from_other_hosts(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def html_page(_req: Any) -> FakeResponse:  # noqa: ANN401 - mirrors OpenerDirector.open
            return FakeResponse(b"<html></html>", "text/html")

        monkeypatch.setattr(app_anima, "open_url", html_page)

        with pytest.raises(ValueError, match="not a model file"):
            app_anima.download_file("https://example.com/a.safetensors", tmp_path, "", "")

        assert list(tmp_path.iterdir()) == []

    def test_rejects_non_http_urls(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Only http"):
            app_anima.download_file("file:///etc/passwd", tmp_path, "", "")


class TestStripAuthOnRedirect:
    @staticmethod
    def redirect(url: str, new_url: str) -> Any:  # noqa: ANN401 - urllib Request
        req = Request(url, headers={"Authorization": "Bearer secret"})  # noqa: S310 - never opened
        return StripAuthOnRedirect().redirect_request(req, None, 302, "Found", {}, new_url)

    def test_drops_the_token_when_redirected_to_another_host(self) -> None:
        new_req = self.redirect(CIVITAI_URL, "https://storage.example.com/file?sig=x")

        assert new_req.get_header("Authorization") is None

    def test_keeps_the_token_on_the_same_host(self) -> None:
        new_req = self.redirect(CIVITAI_URL, "https://civitai.com/api/download/models/3335043/file")

        assert new_req.get_header("Authorization") == "Bearer secret"
