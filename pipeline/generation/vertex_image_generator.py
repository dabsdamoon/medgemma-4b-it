"""
Vertex AI Image Generator using Google GenAI SDK.

Supports both Nano Banana (Gemini 2.5 Flash Image) and Nano Banana Pro (Gemini 3 Pro).
Uses img2img mode for medical figure modernization.
"""

import base64
import io
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from PIL import Image

from ..config import GenerationMode
from .prompt_adapter import ImageBrief

logger = logging.getLogger(__name__)


class SafetyFilterError(Exception):
    """Raised when Vertex AI blocks a prompt due to safety filters."""

    def __init__(self, message: str, original_prompt: str = ""):
        super().__init__(message)
        self.original_prompt = original_prompt


# Check for google-genai availability
try:
    from google import genai
    from google.genai.types import GenerateContentConfig, Modality, Part, Content

    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


class ImageModel(str, Enum):
    """Available image generation models."""

    # Nano Banana (Gemini 2.5 Flash Image) - cheaper, faster
    # Location: us-central1
    # See: https://cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-flash-image
    FLASH = "gemini-2.5-flash-image"

    # Nano Banana Pro (Gemini 3 Pro Image) - higher quality
    # Location: global (required)
    PRO = "gemini-3-pro-image-preview"


# Model-specific location requirements
MODEL_LOCATIONS = {
    ImageModel.FLASH: "us-central1",
    ImageModel.PRO: "global",
}


@dataclass
class GeneratedImage:
    """A generated image from Vertex AI."""

    image: Image.Image
    prompt: str
    seed: int
    variant_index: int
    generation_time_ms: float = 0.0
    metadata: dict = field(default_factory=dict)


def encode_image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """Encode PIL Image to base64 string."""
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def image_to_bytes(image: Image.Image, format: str = "PNG") -> bytes:
    """Convert PIL Image to bytes."""
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    buffer.seek(0)
    return buffer.read()


class VertexImageGenerator:
    """
    Image generator using Google GenAI SDK with Vertex AI.

    Supports img2img conversion for medical figure modernization.
    Default model is Nano Banana (Gemini 2.5 Flash Image) for cost efficiency.
    """

    def __init__(
        self,
        model: ImageModel = ImageModel.FLASH,
        project_id: Optional[str] = None,
        location: Optional[str] = None,
    ):
        """
        Initialize the Vertex AI image generator.

        Args:
            model: Image generation model (FLASH or PRO)
            project_id: GCP project ID (defaults to GOOGLE_CLOUD_PROJECT env var)
            location: GCP location (auto-detected based on model if not specified)
                      - FLASH: us-central1
                      - PRO: global
        """
        if not GENAI_AVAILABLE:
            raise ImportError(
                "google-genai is required for Vertex AI image generation. "
                "Install with: pip install google-genai"
            )

        self.model = model
        self.project_id = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        # Auto-select location based on model if not specified
        self.location = location or MODEL_LOCATIONS.get(model, "us-central1")
        self._client: Optional[genai.Client] = None
        self._initialized = False

    def _initialize(self):
        """Initialize the GenAI client for Vertex AI."""
        if self._initialized:
            return

        if not self.project_id:
            raise ValueError(
                "GCP project ID is required. Set GOOGLE_CLOUD_PROJECT env var "
                "or pass project_id parameter."
            )

        # Set environment variables for Vertex AI mode
        os.environ["GOOGLE_CLOUD_PROJECT"] = self.project_id
        os.environ["GOOGLE_CLOUD_LOCATION"] = self.location
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

        self._client = genai.Client()
        self._initialized = True
        logger.info(f"Initialized Vertex AI client with model: {self.model.value}")

    def generate(
        self,
        brief: ImageBrief,
        original_image: Optional[Image.Image] = None,
        num_variants: int = 1,
        seed: Optional[int] = None,
        width: int = 512,
        height: int = 512,
        strength: float = 0.75,
        mode: GenerationMode = GenerationMode.CONVERSION,
    ) -> list[GeneratedImage]:
        """
        Generate images using the specified generation mode.

        Args:
            brief: Image generation brief with prompt and constraints
            original_image: Source image to convert/modernize (required for conversion/with_reference)
            num_variants: Number of variants to generate (1-4)
            seed: Random seed (not directly supported, included for API consistency)
            width: Target image width
            height: Target image height
            strength: Transformation strength (used in prompt guidance)
            mode: Generation mode (conversion, with_reference, or from_scratch)

        Returns:
            List of GeneratedImage objects
        """
        self._initialize()

        num_variants = min(max(1, num_variants), 4)

        # Handle FROM_SCRATCH mode (text-to-image, no source image needed)
        if mode == GenerationMode.FROM_SCRATCH:
            logger.info(f"FROM_SCRATCH mode: generating from text description only")
            full_prompt = self._build_from_scratch_prompt(brief)

            try:
                response = self._client.models.generate_content(
                    model=self.model.value,
                    contents=full_prompt,
                    config=GenerateContentConfig(
                        response_modalities=[Modality.IMAGE, Modality.TEXT],
                    ),
                )
            except Exception as e:
                error_msg = str(e).lower()
                if any(term in error_msg for term in ["safety", "blocked", "filter", "policy"]):
                    logger.warning(f"Safety filter blocked prompt: {e}")
                    raise SafetyFilterError(
                        f"Prompt blocked by safety filter: {e}",
                        original_prompt=brief.prompt,
                    )
                raise

            return self._parse_response(response, brief, seed or 0, num_variants)

        # For CONVERSION and WITH_REFERENCE modes, original_image is required
        if original_image is None:
            raise ValueError(
                f"original_image is required for {mode.value} mode. "
                "Use FROM_SCRATCH mode for text-only generation."
            )

        # Resize original image to target dimensions
        resized_original = original_image.resize(
            (width, height), Image.Resampling.LANCZOS
        )

        # Build the prompt based on mode
        if mode == GenerationMode.CONVERSION:
            full_prompt = self._build_conversion_prompt(brief, strength)
        else:  # WITH_REFERENCE
            full_prompt = self._build_with_reference_prompt(brief, strength)

        logger.info(f"Generating {num_variants} variant(s) with model {self.model.value} in {mode.value} mode")

        # Prepare the content with image
        image_bytes = image_to_bytes(resized_original)

        # Create multimodal content (image + text)
        try:
            response = self._client.models.generate_content(
                model=self.model.value,
                contents=[
                    Part.from_bytes(data=image_bytes, mime_type="image/png"),
                    full_prompt,
                ],
                config=GenerateContentConfig(
                    response_modalities=[Modality.IMAGE, Modality.TEXT],
                ),
            )
        except Exception as e:
            error_msg = str(e).lower()
            # Check for safety filter related errors
            if any(term in error_msg for term in ["safety", "blocked", "filter", "policy"]):
                logger.warning(f"Safety filter blocked prompt: {e}")
                raise SafetyFilterError(
                    f"Prompt blocked by safety filter: {e}",
                    original_prompt=brief.prompt,
                )
            # Re-raise other exceptions
            raise

        # Parse response into GeneratedImage objects
        return self._parse_response(response, brief, seed or 0, num_variants)

    def _build_conversion_prompt(self, brief: ImageBrief, strength: float) -> str:
        """Build prompt for CONVERSION mode (strict img2img translation)."""
        strength_guidance = self._get_strength_guidance(strength)

        return f"""CONTEXT: This is for MEDICAL EDUCATION purposes. The image is from a medical textbook
and will be used for training healthcare professionals.

TASK: Translate/convert this medical figure into a modern, high-quality version for medical education.
This is IMAGE-TO-IMAGE TRANSLATION - preserve the EXACT content, just modernize the style.

{strength_guidance}

Style requirements:
{brief.prompt}

CRITICAL constraints:
- DO NOT add any new elements that are not in the original image
- DO NOT remove any elements from the original image
- Preserve all anatomical accuracy from the original EXACTLY
- Maintain the same layout, structure, and composition
- Keep all labels and annotations in the same positions and readable
- Only modernize the visual style (colors, line quality, clarity)
- This is translation, not creation - output must match input content 1:1

Avoid:
{brief.negative_prompt}"""

    def _build_with_reference_prompt(self, brief: ImageBrief, strength: float) -> str:
        """Build prompt for WITH_REFERENCE mode (reference-guided generation with creative freedom)."""
        # Map strength to adherence level
        if strength < 0.4:
            adherence = "closely"
            adherence_desc = "Follow the reference image closely, maintaining similar composition and key elements."
        elif strength < 0.7:
            adherence = "moderately"
            adherence_desc = "Use the reference as a guide, but feel free to improve composition and add modern touches."
        else:
            adherence = "loosely"
            adherence_desc = "Take inspiration from the reference, but create a fresh, modern interpretation."

        return f"""CONTEXT: This is for MEDICAL EDUCATION purposes. Creating a modern medical illustration
for training healthcare professionals.

TASK: Generate a new medical illustration inspired by the reference image provided.
Use the reference for composition and layout guidance, but create a fresh, modern version.

REFERENCE ADHERENCE: {adherence.upper()}
{adherence_desc}

Content to illustrate:
{brief.prompt}

Guidelines:
- Take composition and layout cues from the reference image
- Create a clean, professional medical illustration style
- Ensure anatomical accuracy for the medical content described
- Use modern, clear visual design suitable for textbooks
- Labels and annotations should be clear and readable

Avoid:
{brief.negative_prompt}"""

    def _build_from_scratch_prompt(self, brief: ImageBrief) -> str:
        """Build prompt for FROM_SCRATCH mode (pure text-to-image)."""
        return f"""CONTEXT: This is for MEDICAL EDUCATION purposes. Creating a medical illustration
for training healthcare professionals.

TASK: Generate a completely new medical illustration from the description below.
No reference image is provided - create based purely on the text description.

Content to illustrate:
{brief.prompt}

Style requirements:
- Clean, professional medical diagram suitable for educational textbooks
- Anatomically accurate representation
- Clear labels and annotations where appropriate
- Modern, high-quality illustration style
- Educational and informative visual design

Avoid:
{brief.negative_prompt}"""

    def _get_strength_guidance(self, strength: float) -> str:
        """Convert strength parameter to prompt guidance."""
        if strength < 0.3:
            return "TRANSLATION LEVEL: Minimal - only enhance clarity and colors while preserving the original style exactly."
        elif strength < 0.5:
            return "TRANSLATION LEVEL: Moderate - improve quality while keeping the original composition and style recognizable."
        elif strength < 0.7:
            return "TRANSLATION LEVEL: Significant - convert to a cleaner, more professional version while preserving all elements."
        else:
            return "TRANSLATION LEVEL: Full - convert to contemporary medical illustration style while preserving all anatomical content exactly."

    def _parse_response(
        self,
        response,
        brief: ImageBrief,
        base_seed: int,
        expected_count: int,
    ) -> list[GeneratedImage]:
        """Parse API response into GeneratedImage objects."""
        images = []

        if not response.candidates:
            logger.warning("No candidates in response")
            return images

        for candidate in response.candidates:
            if not candidate.content or not candidate.content.parts:
                continue

            for part in candidate.content.parts:
                if hasattr(part, "inline_data") and part.inline_data:
                    try:
                        image_bytes = part.inline_data.data
                        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

                        images.append(
                            GeneratedImage(
                                image=pil_image,
                                prompt=brief.prompt,
                                seed=base_seed + len(images),
                                variant_index=len(images),
                                metadata={
                                    **brief.metadata,
                                    "model": self.model.value,
                                    "source": "vertex_ai",
                                },
                            )
                        )

                        if len(images) >= expected_count:
                            break
                    except Exception as e:
                        logger.warning(f"Failed to parse image: {e}")

        if not images:
            logger.warning("No images found in response, creating placeholder")
            placeholder = Image.new("RGB", (512, 512), color=(200, 200, 200))
            images.append(
                GeneratedImage(
                    image=placeholder,
                    prompt=brief.prompt,
                    seed=base_seed,
                    variant_index=0,
                    metadata={**brief.metadata, "placeholder": True},
                )
            )

        return images

    def generate_text_to_image(
        self,
        brief: ImageBrief,
        num_variants: int = 1,
    ) -> list[GeneratedImage]:
        """
        Generate images from text only (no source image).

        Use this only when there's no original image to modernize.

        Args:
            brief: Image generation brief with prompt
            num_variants: Number of variants to generate

        Returns:
            List of GeneratedImage objects
        """
        self._initialize()

        full_prompt = f"""Create a medical illustration:

{brief.prompt}

Style: Clean, professional medical diagram suitable for educational textbooks.

Avoid:
{brief.negative_prompt}"""

        logger.info(f"Text-to-image generation with model {self.model.value}")

        response = self._client.models.generate_content(
            model=self.model.value,
            contents=full_prompt,
            config=GenerateContentConfig(
                response_modalities=[Modality.IMAGE],
            ),
        )

        return self._parse_response(response, brief, 0, num_variants)


# Convenience function
def create_generator(
    use_pro: bool = False,
    project_id: Optional[str] = None,
) -> VertexImageGenerator:
    """
    Create an image generator instance.

    Args:
        use_pro: If True, use Nano Banana Pro (more expensive, higher quality)
                 If False (default), use Nano Banana (cheaper, faster)
        project_id: GCP project ID

    Returns:
        VertexImageGenerator instance
    """
    model = ImageModel.PRO if use_pro else ImageModel.FLASH
    return VertexImageGenerator(model=model, project_id=project_id)
