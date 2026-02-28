import argparse
import re
import sys
from pathlib import Path
from tqdm import tqdm

# Add parent directory to path to allow importing client
sys.path.insert(0, str(Path(__file__).parent.parent))

from client import MedGemmaClient
from pipeline.chunking import SourceConfig, chunk_document, generic_config, list_sources, load_config


def strip_thinking_tokens(text: str) -> str:
    """Strip MedGemma thinking blocks and markdown fences from model output."""
    # Remove thinking block: <unused94>....<unused95>
    text = re.sub(r"<unused94>.*?<unused95>", "", text, flags=re.DOTALL)
    # Remove wrapping markdown fences (```markdown ... ```)
    text = re.sub(r"^```(?:markdown)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


MAP_SYSTEM_PROMPT = (
    "You are an expert medical professional. "
    "Provide a clear, accurate, and concise summary of the following section from a medical document. "
    "Focus on key findings, diagnoses, treatments, and recommendations. "
    "Preserve the section title as a heading. "
    "Format your response in Markdown."
)

REDUCE_SYSTEM_PROMPT = (
    "You are an expert medical professional. "
    "You are given section-level summaries from a single chapter of a medical textbook. "
    "Combine them into one coherent, well-structured chapter summary. "
    "Preserve the logical flow between sections. Remove redundancy. "
    "Focus on the most clinically important points. "
    "Format your response in Markdown. "
    "Output only the summary — do not include conversational preambles."
)

SINGLE_PASS_SYSTEM_PROMPT = (
    "You are an expert medical professional. "
    "Provide a clear, accurate, and concise summary of the following medical document. "
    "Focus on key findings, diagnoses, treatments, and recommendations. "
    "Format your response in Markdown."
)


def _summarize_single_pass(
    client: MedGemmaClient,
    content: str,
    max_tokens: int,
) -> str:
    """Summarize a document in a single API call (fits within context)."""
    summary = client.process_async(
        text=content,
        max_tokens=max_tokens,
        mode="summarize",
        system_prompt=SINGLE_PASS_SYSTEM_PROMPT,
    )
    return strip_thinking_tokens(summary)


def _run_map_reduce(
    client: MedGemmaClient,
    content: str,
    config: SourceConfig,
    max_tokens: int,
    reduce_max_tokens: int | None,
    verbose: bool = False,
) -> str:
    """Core map-reduce logic shared by source-specific and generic paths."""
    chunks = chunk_document(content, config)

    # Filter out reference/bibliography chunks — they're just citations
    # and produce poor summaries that pollute the reduce phase.
    _SKIP_PATTERNS = {"REFERENCES", "BIBLIOGRAPHY", "WORKS CITED"}
    content_chunks = [
        c for c in chunks
        if not any(c.title.upper().startswith(pat) for pat in _SKIP_PATTERNS)
    ]

    if verbose:
        skipped = len(chunks) - len(content_chunks)
        tqdm.write(f"  Chunked into {len(chunks)} sections ({skipped} reference sections skipped)")

    if not content_chunks:
        # Edge case: document is all references
        return _summarize_single_pass(client, content[:30000], max_tokens)

    if len(content_chunks) == 1:
        # Only one chunk — single pass is sufficient
        return _summarize_single_pass(client, content_chunks[0].content, max_tokens)

    # --- MAP phase: summarize each chunk ---
    chunk_summaries = []
    for chunk in tqdm(content_chunks, desc="    Map", unit="chunk", leave=False):
        prompt = f"## {chunk.title}\n\n{chunk.content}"
        summary = client.process_async(
            text=prompt,
            max_tokens=max_tokens,
            mode="summarize",
            system_prompt=MAP_SYSTEM_PROMPT,
        )
        summary = strip_thinking_tokens(summary)
        chunk_summaries.append(summary)

    # --- REDUCE phase: combine chunk summaries ---
    combined = "\n\n---\n\n".join(chunk_summaries)
    r_tokens = reduce_max_tokens or max_tokens

    # If combined summaries fit in context, do a single reduce call
    if len(combined) <= config.constraints.max_chars:
        final = client.process_async(
            text=combined,
            max_tokens=r_tokens,
            mode="summarize",
            system_prompt=REDUCE_SYSTEM_PROMPT,
        )
        return strip_thinking_tokens(final)

    # Otherwise, truncate to fit (summaries should be much smaller than originals)
    final = client.process_async(
        text=combined[:config.constraints.max_chars],
        max_tokens=r_tokens,
        mode="summarize",
        system_prompt=REDUCE_SYSTEM_PROMPT,
    )
    return strip_thinking_tokens(final)


def _summarize_map_reduce(
    client: MedGemmaClient,
    content: str,
    source_id: str,
    max_tokens: int,
    reduce_max_tokens: int | None,
    config_dir: Path | None,
    verbose: bool = False,
) -> str:
    """Summarize using a source-specific config loaded from YAML."""
    config = load_config(source_id, config_dir)
    return _run_map_reduce(client, content, config, max_tokens, reduce_max_tokens, verbose)


def _summarize_map_reduce_generic(
    client: MedGemmaClient,
    content: str,
    max_tokens: int,
    reduce_max_tokens: int | None,
    verbose: bool = False,
) -> str:
    """Summarize using the built-in generic config (no source YAML needed)."""
    config = generic_config()
    return _run_map_reduce(client, content, config, max_tokens, reduce_max_tokens, verbose)


def main():
    available_sources = list_sources()
    parser = argparse.ArgumentParser(
        description="Batch summarize markdown documents to Markdown output.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available sources: {', '.join(available_sources) or '(none)'}",
    )
    parser.add_argument("--input_dir", type=str, default="raw",
                        help="Input directory containing .md files")
    parser.add_argument("--output_dir", type=str, default="summaries",
                        help="Output directory for summaries")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of files to process")
    parser.add_argument("--max_tokens", type=int, default=2048,
                        help="Max tokens for map phase generation")
    parser.add_argument("--reduce_max_tokens", type=int, default=4096,
                        help="Max tokens for reduce phase (default: 4096, higher to avoid truncation)")
    parser.add_argument("--prefix", type=str, default=None,
                        help="Only process files with this prefix (e.g. 'ebb-', 'sb-')")
    parser.add_argument("--source", type=str, default=None,
                        help=f"Source config for chunking (available: {', '.join(available_sources)}). "
                             "If omitted, uses single-pass with truncation.")
    parser.add_argument("--config_dir", type=str, default=None,
                        help="Directory containing source YAML configs (default: source_configs/)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Print chunking details")

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    config_dir = Path(args.config_dir) if args.config_dir else None

    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return

    # Validate source config if provided
    if args.source:
        try:
            load_config(args.source, config_dir)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            return
        print(f"Using source config: {args.source} (map-reduce mode)")
    else:
        print("No --source specified. Using single-pass mode with 30k char truncation.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Get markdown files, optionally filtered by prefix, searching recursively
    glob_pattern = f"{args.prefix}*.md" if args.prefix else "*.md"
    files = sorted(input_dir.rglob(glob_pattern))
    total_found = len(files)

    if args.limit:
        files = files[:args.limit]

    print(f"Found {total_found} files. Processing {len(files)} files...")

    try:
        client = MedGemmaClient()
    except ValueError as e:
        print(f"Error initializing client: {e}")
        print("Please ensure RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID environment variables are set.")
        return

    for file_path in tqdm(files, desc="Summarizing", unit="doc"):
        try:
            output_filename = f"summary_{file_path.stem}.md"
            output_path = output_dir / output_filename

            if output_path.exists():
                tqdm.write(f"{output_filename} is skipped because it already exists.")
                continue

            content = file_path.read_text()

            if args.source:
                summary = _summarize_map_reduce(
                    client=client,
                    content=content,
                    source_id=args.source,
                    max_tokens=args.max_tokens,
                    reduce_max_tokens=args.reduce_max_tokens,
                    config_dir=config_dir,
                    verbose=args.verbose,
                )
            elif len(content) > 30000:
                # No source config but document exceeds context window
                # → use generic chunker to avoid silent truncation
                if args.verbose:
                    tqdm.write(f"  {file_path.name}: {len(content)} chars > 30k, using generic chunker")
                summary = _summarize_map_reduce_generic(
                    client=client,
                    content=content,
                    max_tokens=args.max_tokens,
                    reduce_max_tokens=args.reduce_max_tokens,
                    verbose=args.verbose,
                )
            else:
                # Small document — single pass is sufficient
                summary = _summarize_single_pass(client, content, args.max_tokens)

            output_path.write_text(summary)

        except Exception as e:
            tqdm.write(f"Failed to process {file_path.name}: {e}")

    print("\nBatch processing complete.")


if __name__ == "__main__":
    main()
