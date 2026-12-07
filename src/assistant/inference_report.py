"""Render a standalone chart from a local inference benchmark report."""

from html import escape

METRICS = (
    ("95th-percentile pause between streamed chunks", "foreground_chunk_gap_p95_ms"),
    ("99th-percentile pause between streamed chunks", "foreground_chunk_gap_p99_ms"),
    ("Longest observed pause", "foreground_chunk_gap_max_ms"),
    ("Median background completion time", "background_completion_median_ms"),
)


def render_comparison(report: dict) -> str:
    profiles = report["profiles"]
    cards = []
    for title, field in METRICS:
        values = [
            (profile["profile"]["name"], profile["results"]["overlap"]["summary"][field])
            for profile in profiles
            if profile["results"]["overlap"]["summary"][field] is not None
        ]
        if not values:
            continue
        scale = max(value for _, value in values) or 1
        bars = "".join(
            f"<li><span>{escape(name)}</span>"
            f'<span class="track" aria-hidden="true">'
            f'<span style="width:{100 * value / scale:.2f}%"></span></span>'
            f"<strong>{value:,.0f} ms</strong></li>"
            for name, value in values
        )
        cards.append(f"<section><h2>{title}</h2><ul>{bars}</ul></section>")
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Concurrent local inference</title>
<style>
  body {{ font: 16px/1.5 system-ui, sans-serif; color: #152131; background: #f4f7fa;
    margin: 0; padding: 24px; }}
  main {{ max-width: 800px; margin: auto; }}
  h1 {{ margin: 0; }}
  section {{ background: white; border: 1px solid #d7e0e9; border-radius: 10px;
    padding: 16px 20px; margin-top: 16px; }}
  h2 {{ font-size: 17px; margin: 0 0 12px; }}
  ul {{ padding: 0; margin: 0; list-style: none; }}
  li {{ display: grid; grid-template-columns: 6em 1fr 6em; gap: 10px;
    align-items: center; margin-top: 8px; }}
  strong {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .track {{ background: #e5edf4; border-radius: 4px; overflow: hidden; }}
  .track span {{ display: block; height: 12px; background: #235a87; }}
</style>
<main>
<h1>Concurrent local inference</h1>
<p>A short reply streams while a second request processes a long prompt.
Lower times are better. Bar lengths are scaled independently for each metric.</p>
{"".join(cards)}
</main>
</html>
"""
