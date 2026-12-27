# Ticket Router

Reads a ticket, finds the most similar past tickets, and routes it to the team that owned them, with a written reason and a 1-5 confidence score. Low-confidence tickets are flagged for a human.

This is a public, from-scratch re-creation of an agent I built at work, using public data. No Amazon code or data is used.

## Data
NLBSE'24 issue-report dataset (real GitHub issues, https://github.com/nlbse2024/issue-report-classification).
- `data/past_tickets.csv` - 1,500 issues = the "previous tickets" the router searches.
- `data/heldout_tickets.csv` - 1,500 different issues, used only for evaluation.
- "Team" = the repo the issue was filed in (react, tensorflow, vscode, bitcoin, opencv), standing in for "owning team".

## How it works
1. **Retrieve** - TF-IDF (1-2 word n-grams) + cosine similarity, top 10 past tickets.
2. **Decide** - similarity-weighted vote over those tickets' teams.
3. **Score** - vote share + lead over the runner-up -> confidence 1-5 (fixed thresholds in `confidence_from`).
4. **Explain** - comment listing the evidence. Optional `--llm` mode has Claude write it, and `verify()` rejects any text naming a different team.

The LLM never picks the team; retrieval does. That is deliberate: the decision is measurable and cannot be hallucinated.

## Results (held-out, 1,500 tickets, chance = 20%)
| confidence | tickets | accuracy |
|---|---|---|
| 5 | 1351 | 99.6% |
| 4 | 48 | 95.8% |
| 3 | 34 | 91.2% |
| 2 | 24 | 50.0% |
| 1 | 43 | 48.8% |

Overall **97.1%**. Auto-routing only confidence >= 4 handles 93% of tickets at 99.5% accuracy and sends the rest to a human. Confidence is meaningful: it tracks real accuracy.

Web demo: `python app.py` (deployed with gunicorn on Render).

Reproduce: `python scripts/evaluate.py`. Tests: `python -m unittest discover -s tests`.

## Honest limitations
- **This task is easy.** The five repos use very different vocabulary (React hooks vs Bitcoin RPC vs OpenCV), so 97% is not what you would get on teams with overlapping areas, such as two backend teams. Expect lower on real data.
- Confidence thresholds were set up front, not tuned on the held-out set; they could be better calibrated on a validation split.
- `--llm` mode (`llm.py`) was **not run** while building this (no API key available). The reported numbers are for the retrieval router only.
- No fine-tuned model, no embeddings; TF-IDF was enough here. A good next step is comparing against sentence embeddings.

## Usage
```
pip install -r requirements.txt
python route.py "useEffect cleanup warning on unmount" "React 18 strict mode"
ANTHROPIC_API_KEY=... python route.py --llm "title" "body"
```
