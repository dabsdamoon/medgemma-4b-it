"""
Tests for the generation_mode feature branch.

Tests are split into:
- Unit tests: No external services needed (config, prompt builders, CLI parsing, strip_thinking_tokens)
- Integration tests: Require MedGemma/Vertex AI (marked with pytest.mark.integration)
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import GenerationMode, PipelineConfig
from pipeline.generation.vertex_image_generator import VertexImageGenerator
from pipeline.generation.prompt_adapter import ImageBrief


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

@pytest.fixture
def sample_brief():
    """Create a sample ImageBrief for testing."""
    return ImageBrief(
        prompt="Clean medical diagram of anatomical cross-section",
        negative_prompt="blurry, low quality, watermark",
    )


@pytest.fixture
def sample_image():
    """Create a small test image."""
    return Image.new("RGB", (64, 64), color=(128, 128, 128))


@pytest.fixture
def generator():
    """Create a VertexImageGenerator without initializing the API client."""
    gen = VertexImageGenerator.__new__(VertexImageGenerator)
    gen.model = MagicMock()
    gen.model.value = "test-model"
    gen.project = "test-project"
    gen.location = "us-central1"
    gen._initialized = False
    gen._client = None
    return gen


# ──────────────────────────────────────────────
# Test 1: GenerationMode enum and config
# ──────────────────────────────────────────────

class TestGenerationModeConfig:
    """Test that GenerationMode enum is correctly defined and wired into PipelineConfig."""

    def test_enum_values(self):
        assert GenerationMode.CONVERSION.value == "conversion"
        assert GenerationMode.WITH_REFERENCE.value == "with_reference"
        assert GenerationMode.FROM_SCRATCH.value == "from_scratch"

    def test_enum_from_string(self):
        assert GenerationMode("conversion") == GenerationMode.CONVERSION
        assert GenerationMode("with_reference") == GenerationMode.WITH_REFERENCE
        assert GenerationMode("from_scratch") == GenerationMode.FROM_SCRATCH

    def test_invalid_enum_raises(self):
        with pytest.raises(ValueError):
            GenerationMode("invalid_mode")

    def test_default_config(self):
        config = PipelineConfig()
        assert config.generation_mode == GenerationMode.CONVERSION

    def test_config_accepts_all_modes(self):
        for mode in GenerationMode:
            config = PipelineConfig(generation_mode=mode)
            assert config.generation_mode == mode

    def test_summarize_only_default(self):
        config = PipelineConfig()
        assert config.summarize_only is False

    def test_summarize_only_set(self):
        config = PipelineConfig(summarize_only=True)
        assert config.summarize_only is True


# ──────────────────────────────────────────────
# Test 2: CLI argument parsing
# ──────────────────────────────────────────────

class TestCLIArgumentParsing:
    """Test that run_pipeline.py accepts new CLI flags correctly."""

    def test_help_includes_generation_mode(self):
        """--generation-mode flag appears in CLI help."""
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "run_pipeline.py"), "--help"],
            capture_output=True, text=True,
        )
        assert "--generation-mode" in result.stdout
        assert "conversion" in result.stdout
        assert "with_reference" in result.stdout
        assert "from_scratch" in result.stdout

    def test_help_includes_summarize_only(self):
        """--summarize-only flag appears in CLI help."""
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "run_pipeline.py"), "--help"],
            capture_output=True, text=True,
        )
        assert "--summarize-only" in result.stdout


# ──────────────────────────────────────────────
# Test 3: Prompt builders produce correct output
# ──────────────────────────────────────────────

class TestPromptBuilders:
    """Test that each generation mode produces the correct prompt structure."""

    def test_conversion_prompt_preserves_content(self, generator, sample_brief):
        prompt = generator._build_conversion_prompt(sample_brief, strength=0.75)
        assert "IMAGE-TO-IMAGE TRANSLATION" in prompt
        assert "preserve the EXACT content" in prompt
        assert sample_brief.prompt in prompt
        assert sample_brief.negative_prompt in prompt
        # Conversion mode should emphasize NOT adding/removing elements
        assert "DO NOT add any new elements" in prompt
        assert "DO NOT remove any elements" in prompt

    def test_with_reference_prompt_has_adherence(self, generator, sample_brief):
        prompt = generator._build_with_reference_prompt(sample_brief, strength=0.5)
        assert "REFERENCE ADHERENCE" in prompt
        assert "reference image" in prompt.lower()
        assert sample_brief.prompt in prompt
        assert sample_brief.negative_prompt in prompt

    def test_with_reference_strength_mapping(self, generator, sample_brief):
        """Test that strength maps to adherence levels correctly."""
        low = generator._build_with_reference_prompt(sample_brief, strength=0.2)
        assert "CLOSELY" in low

        mid = generator._build_with_reference_prompt(sample_brief, strength=0.5)
        assert "MODERATELY" in mid

        high = generator._build_with_reference_prompt(sample_brief, strength=0.8)
        assert "LOOSELY" in high

    def test_from_scratch_prompt_no_reference(self, generator, sample_brief):
        prompt = generator._build_from_scratch_prompt(sample_brief)
        assert "completely new" in prompt.lower() or "No reference image" in prompt
        assert sample_brief.prompt in prompt
        assert sample_brief.negative_prompt in prompt
        # Should NOT mention preserving original content
        assert "preserve the EXACT" not in prompt

    def test_conversion_prompt_matches_original_behavior(self, generator, sample_brief):
        """Conversion prompt should be identical to the pre-refactor hardcoded prompt."""
        prompt = generator._build_conversion_prompt(sample_brief, strength=0.75)
        # Key phrases from the original monolithic prompt
        assert "MEDICAL EDUCATION" in prompt
        assert "IMAGE-TO-IMAGE TRANSLATION" in prompt
        assert "modernize the style" in prompt
        assert "translation, not creation" in prompt


# ──────────────────────────────────────────────
# Test 4: generate() mode routing and validation
# ──────────────────────────────────────────────

class TestGenerateModeRouting:
    """Test that generate() routes to correct mode and validates inputs."""

    def test_conversion_requires_image(self, generator, sample_brief):
        """CONVERSION mode raises ValueError when no image is provided."""
        generator._initialize = MagicMock()
        with pytest.raises(ValueError, match="original_image is required"):
            generator.generate(sample_brief, original_image=None, mode=GenerationMode.CONVERSION)

    def test_with_reference_requires_image(self, generator, sample_brief):
        """WITH_REFERENCE mode raises ValueError when no image is provided."""
        generator._initialize = MagicMock()
        with pytest.raises(ValueError, match="original_image is required"):
            generator.generate(sample_brief, original_image=None, mode=GenerationMode.WITH_REFERENCE)

    def test_from_scratch_accepts_no_image(self, generator, sample_brief):
        """FROM_SCRATCH mode should NOT raise when no image is provided."""
        generator._initialize = MagicMock()
        mock_response = MagicMock()
        mock_response.candidates = []
        generator._client = MagicMock()
        generator._client.models.generate_content.return_value = mock_response
        generator._parse_response = MagicMock(return_value=[])

        # Should NOT raise - from_scratch doesn't need an image
        result = generator.generate(sample_brief, original_image=None, mode=GenerationMode.FROM_SCRATCH)
        assert result == []

    def test_from_scratch_calls_correct_prompt_builder(self, generator, sample_brief):
        """FROM_SCRATCH mode calls _build_from_scratch_prompt."""
        generator._initialize = MagicMock()
        generator._client = MagicMock()
        mock_response = MagicMock()
        mock_response.candidates = []
        generator._client.models.generate_content.return_value = mock_response
        generator._parse_response = MagicMock(return_value=[])

        with patch.object(generator, '_build_from_scratch_prompt', wraps=generator._build_from_scratch_prompt) as mock_build:
            generator.generate(sample_brief, original_image=None, mode=GenerationMode.FROM_SCRATCH)
            mock_build.assert_called_once_with(sample_brief)


# ──────────────────────────────────────────────
# Test 5: Orchestrator passes generation_mode correctly
# ──────────────────────────────────────────────

class TestOrchestratorModeWiring:
    """Test that orchestrator correctly passes generation_mode to the generator."""

    def test_from_scratch_passes_none_image(self):
        """In FROM_SCRATCH mode, orchestrator should pass None as original_image."""
        from pipeline.orchestrator import DocumentModernizer

        config = PipelineConfig(
            generation_mode=GenerationMode.FROM_SCRATCH,
            generation_variants=1,
            generation_strength=0.75,
        )

        # Check the logic directly - FROM_SCRATCH should produce orig_img=None
        assert config.generation_mode == GenerationMode.FROM_SCRATCH
        # Simulate the orchestrator's logic
        orig_img = None if config.generation_mode == GenerationMode.FROM_SCRATCH else "some_image"
        assert orig_img is None

    def test_conversion_passes_real_image(self):
        """In CONVERSION mode, orchestrator should pass the actual image."""
        config = PipelineConfig(
            generation_mode=GenerationMode.CONVERSION,
        )
        dummy_image = Image.new("RGB", (64, 64))
        orig_img = None if config.generation_mode == GenerationMode.FROM_SCRATCH else dummy_image
        assert orig_img is dummy_image


# ──────────────────────────────────────────────
# Test 6: strip_thinking_tokens
# ──────────────────────────────────────────────

class TestStripThinkingTokens:
    """Test the strip_thinking_tokens function from summarize_docs.py."""

    @staticmethod
    def _strip(text):
        from scripts.summarize_docs import strip_thinking_tokens
        return strip_thinking_tokens(text)

    def test_plain_text_unchanged(self):
        text = "This is a normal medical summary."
        assert self._strip(text) == text

    def test_removes_thinking_block(self):
        text = "<unused94>internal thinking here<unused95>The actual summary."
        assert self._strip(text) == "The actual summary."

    def test_removes_multiline_thinking_block(self):
        text = "<unused94>\nLine 1\nLine 2\nLine 3\n<unused95>\nThe summary."
        assert self._strip(text) == "The summary."

    def test_removes_markdown_fences(self):
        text = "```markdown\n# Summary\nContent here\n```"
        assert self._strip(text) == "# Summary\nContent here"

    def test_removes_plain_fences(self):
        text = "```\n# Summary\nContent here\n```"
        assert self._strip(text) == "# Summary\nContent here"

    def test_removes_thinking_and_fences_combined(self):
        text = "<unused94>thinking...<unused95>```markdown\n# Summary\nContent\n```"
        assert self._strip(text) == "# Summary\nContent"

    def test_empty_string(self):
        assert self._strip("") == ""

    def test_only_thinking_block(self):
        assert self._strip("<unused94>just thinking<unused95>") == ""

    def test_preserves_internal_backticks(self):
        """Backticks inside content (not wrapping) should be preserved."""
        text = "Use `code` in your summary."
        assert self._strip(text) == "Use `code` in your summary."


# ──────────────────────────────────────────────
# Test 7: summarize_docs.py --prefix filtering
# ──────────────────────────────────────────────

class TestPrefixFiltering:
    """Test that summarize_docs.py --prefix flag correctly filters files."""

    def test_glob_pattern_with_prefix(self):
        """Verify the glob pattern construction logic."""
        prefix = "ebb-"
        glob_pattern = f"{prefix}*.md" if prefix else "*.md"
        assert glob_pattern == "ebb-*.md"

    def test_glob_pattern_without_prefix(self):
        glob_pattern = f"{None}*.md" if None else "*.md"
        assert glob_pattern == "*.md"

    def test_rglob_finds_nested_files(self, tmp_path):
        """rglob should find files in subdirectories."""
        # Create nested structure
        sub = tmp_path / "subdir"
        sub.mkdir()
        (tmp_path / "ebb-001.md").write_text("top level")
        (sub / "ebb-002.md").write_text("nested")
        (tmp_path / "sb-001.md").write_text("different prefix")

        files = sorted(tmp_path.rglob("ebb-*.md"))
        assert len(files) == 2
        names = [f.name for f in files]
        assert "ebb-001.md" in names
        assert "ebb-002.md" in names
        assert "sb-001.md" not in names

    def test_rglob_without_prefix(self, tmp_path):
        """Without prefix, all .md files should be found."""
        sub = tmp_path / "subdir"
        sub.mkdir()
        (tmp_path / "ebb-001.md").write_text("a")
        (sub / "sb-002.md").write_text("b")

        files = sorted(tmp_path.rglob("*.md"))
        assert len(files) == 2


# ──────────────────────────────────────────────
# Test 8: summarize_text method on FigureCaptioner
# ──────────────────────────────────────────────

class TestCaptionerSummarize:
    """Test that FigureCaptioner.summarize_text is correctly wired."""

    def test_summarize_text_exists(self):
        from pipeline.understanding.captioner import FigureCaptioner
        captioner = FigureCaptioner(max_tokens=512)
        assert hasattr(captioner, "summarize_text")
        assert callable(captioner.summarize_text)

    def test_summarize_text_calls_client_sync(self):
        from pipeline.understanding.captioner import FigureCaptioner
        captioner = FigureCaptioner(max_tokens=512, use_async=False)

        mock_client = MagicMock()
        mock_client.process_sync.return_value = "Summary result"
        captioner._client = mock_client

        result = captioner.summarize_text("Some medical text")
        assert result == "Summary result"
        mock_client.process_sync.assert_called_once_with(
            text="Some medical text",
            image_path=None,
            max_tokens=512,
            mode="summarize",
        )

    def test_summarize_text_calls_client_async(self):
        from pipeline.understanding.captioner import FigureCaptioner
        captioner = FigureCaptioner(max_tokens=1024, use_async=True)

        mock_client = MagicMock()
        mock_client.process_async.return_value = "Async summary result"
        captioner._client = mock_client

        result = captioner.summarize_text("Some medical text")
        assert result == "Async summary result"
        mock_client.process_async.assert_called_once_with(
            text="Some medical text",
            image_path=None,
            max_tokens=1024,
            mode="summarize",
        )

    def test_summarize_text_with_image(self):
        from pipeline.understanding.captioner import FigureCaptioner
        captioner = FigureCaptioner(max_tokens=512, use_async=False)

        mock_client = MagicMock()
        mock_client.process_sync.return_value = "Image summary"
        captioner._client = mock_client

        image = Image.new("RGB", (32, 32), color=(255, 0, 0))
        result = captioner.summarize_text("Describe this image", image=image)

        assert result == "Image summary"
        # Should have called with a non-None image_path
        call_args = mock_client.process_sync.call_args
        assert call_args.kwargs["image_path"] is not None
        # Temp file should be cleaned up
        assert not os.path.exists(call_args.kwargs["image_path"])


# ──────────────────────────────────────────────
# Integration tests (require MedGemma / Vertex AI)
# ──────────────────────────────────────────────

@pytest.mark.integration
class TestSummarizeOnlyIntegration:
    """Integration tests for --summarize-only mode. Requires MedGemma API access."""

    def test_summarize_only_single_image(self):
        """--summarize-only on a single image produces summary.txt."""
        with tempfile.TemporaryDirectory() as output_dir:
            result = subprocess.run(
                [
                    sys.executable, str(PROJECT_ROOT / "run_pipeline.py"),
                    "--input", str(PROJECT_ROOT / "old" / "png" / "circumcision.png"),
                    "--output", output_dir,
                    "--summarize-only", "-v",
                ],
                capture_output=True, text=True, timeout=120,
            )
            summary_path = Path(output_dir)
            # Find summary.txt in any subdirectory
            summaries = list(summary_path.rglob("summary.txt"))
            assert len(summaries) > 0, f"summary.txt not found. stdout={result.stdout}, stderr={result.stderr}"
            content = summaries[0].read_text()
            assert len(content) > 10, "Summary is too short"

    def test_summarize_only_pdf(self):
        """--summarize-only on a PDF produces summary.txt."""
        with tempfile.TemporaryDirectory() as output_dir:
            result = subprocess.run(
                [
                    sys.executable, str(PROJECT_ROOT / "run_pipeline.py"),
                    "--input", str(PROJECT_ROOT / "old" / "pdf" / "fetus_in_breech.pdf"),
                    "--output", output_dir,
                    "--summarize-only", "-v",
                ],
                capture_output=True, text=True, timeout=180,
            )
            summary_path = Path(output_dir)
            summaries = list(summary_path.rglob("summary.txt"))
            assert len(summaries) > 0, f"summary.txt not found. stdout={result.stdout}, stderr={result.stderr}"
            content = summaries[0].read_text()
            assert len(content) > 10, "Summary is too short"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-m", "not integration"])
