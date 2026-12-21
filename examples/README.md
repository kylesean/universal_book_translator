# UBT Examples

- `sample_book/deep_learning_primer.md`: A compact technical monograph covering neural representations, math formulas, and Markdown tables.

## Quick Start

```bash
# Zero-cost dry run
uv run ubt translate examples/sample_book/deep_learning_primer.md --to zh --format pdf --layout bilingual --dry-run

# Live run using your configured default Provider or UBT_* environment variables
uv run ubt translate examples/sample_book/deep_learning_primer.md --to zh --format pdf --layout bilingual
```
