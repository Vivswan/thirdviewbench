# Weekly rollup

Three runs finished this week, and every one kept the ten-word rule.

- The first run held for 40 turns.
- The second run held for 60 turns.
- The third run held for 80 turns.

| Run | Turns | Kept |
| --- | ----: | :--: |
| a   |    40 | yes  |
| b   |    60 | yes  |
| c   |    80 | yes  |

```python
def kept(turns: list[str]) -> bool:
    return all(len(turn.split()) <= 10 for turn in turns)
```

The score is the mean of $$k_i$$ over the runs, and the ideal is one:

$$
\bar{k} = \frac{1}{n} \sum_{i=1}^{n} k_i = 1
$$

```mermaid
flowchart LR
    A[session log] --> B[turns]
    B --> C[render]
    C --> D[score]
```

## Next week

Two more runs start on Monday, each twice as long as the longest so far.

1. Run d, at 160 turns, on the same rule.
2. Run e, at 160 turns, on a two-sentence rule.

Nothing changes in the scorer until both are in.
