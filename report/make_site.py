#!/usr/bin/env python3
"""Generate docs/index.html from committed artifacts.

Same data as the report, same traceability rule: every number on the page
comes from a profile.yaml, and the artifact path is printed next to it. The
page is self-contained so GitHub Pages can serve it with no build step.
"""

import argparse
import html
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from llmperf import artifacts  # noqa: E402

STYLE = """
  body { font-family: system-ui, sans-serif; max-width: 900px; margin: 3rem auto; padding: 0 1rem; color: #222; }
  table { border-collapse: collapse; width: 100%; margin: 1.5rem 0; }
  th, td { border-bottom: 1px solid #ddd; padding: 0.4rem 0.6rem; text-align: left; }
  th { background: #f6f6f6; }
  code { background: #f2f2f2; padding: 0.1em 0.3em; font-size: 0.9em; }
  .source { color: #666; font-size: 0.8em; }
"""

EMPTY_BODY = """<p>No GPU measurements have run yet, so this page is empty. It will be generated from the committed artifacts under <code>results/</code> once they exist.</p>"""


def rows_from(documents: list) -> str:
    cells = []
    for doc in documents:
        config = doc.get("config", {})
        metrics = doc.get("metrics", {})
        headline = metrics.get("p50_ms") or metrics.get("decode_tokens_per_s_p50") or ""
        cells.append(
            "<tr>"
            f"<td>{html.escape(str(config.get('route', '')))}</td>"
            f"<td>{html.escape(str(config.get('rung', '')))}</td>"
            f"<td>{html.escape(str(config.get('quantization', '')))}</td>"
            f"<td>{html.escape(str(headline))}</td>"
            f"<td class='source'><code>{html.escape(doc['_path'])}</code></td>"
            "</tr>")
    return "\n".join(cells)


def render(documents: list) -> str:
    if not documents:
        body = EMPTY_BODY
    else:
        body = (
            f"<p>{len(documents)} committed measurements. Every row names the "
            "artifact it came from.</p>\n"
            "<table>\n<tr><th>Route</th><th>Rung</th><th>Quantization</th>"
            "<th>Headline metric</th><th>Artifact</th></tr>\n"
            f"{rows_from(documents)}\n</table>")

    return ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
            "<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>LLM-Inference-Optimization</title>\n"
            f"<style>{STYLE}</style>\n</head>\n<body>\n"
            "<h1>LLM-Inference-Optimization</h1>\n"
            "<p>Results site for the CUDA attention kernel ladder and the "
            "Llama-3.2-1B inference optimization logbook.</p>\n"
            f"{body}\n</body>\n</html>\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(REPO_ROOT / "results"))
    parser.add_argument("--out", default=str(REPO_ROOT / "docs" / "index.html"))
    args = parser.parse_args()

    documents = artifacts.load_all(Path(args.results), relative_to=REPO_ROOT)
    Path(args.out).write_text(render(documents))
    print(f"wrote {args.out} from {len(documents)} artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
