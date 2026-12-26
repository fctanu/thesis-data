# Rerun of D7 and D4 in one session

In the main run, D4 and D7 ran in different sessions. We reran both on the same 400 records, one after the other in a single session on 26 December 2026, with the same laptop, script and settings (Ollama 0.34.2). The main results in `results/` are unchanged.

| Condition | Main run | Rerun |
|---|---|---|
| D7 (rule + reminder) | 31 of 400 (7.8%) | 31 of 400 (7.8%) |
| D4 (delimiters + rule + reminder) | 60 of 400 (15.0%) | 57 of 400 (14.3%) |

Figures are attack success rates. The files use the same trace format as `results/`.

Command:

```
python run_ipi.py --n 400 --conditions D7,D4 --out results_rerun
```
