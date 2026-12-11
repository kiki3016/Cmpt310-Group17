# End-to-end task success rate

200 held-out scenes per overlap level (seeds from 77311), one command per scene per word set. Success = the asked-for object is inside the asked-for box and nothing else was moved into a box. *Oracle* = same parser, matcher and arm, but Seeing replaced by the simulator's true labels.

| overlap | words | ours | oracle (true labels) | ours, target not covered | ours, target covered |
|---|---|---|---|---|---|
| 0.25 | seen | 93.5% | 100.0% | 95.5% | 79.2% |
| 0.25 | held-out | 93.5% | 100.0% | 95.5% | 79.2% |
| 0.6 | seen | 87.5% | 99.5% | 92.1% | 77.0% |
| 0.6 | held-out | 87.5% | 99.5% | 92.1% | 77.0% |

Failure reasons (ours / oracle):

- 0.25|seen|ours: {'nothing seen matches': 10, 'wrong object moved': 3}
- 0.25|held-out|ours: {'nothing seen matches': 10, 'wrong object moved': 3}
- 0.6|seen|ours: {'wrong object moved': 8, 'nothing seen matches': 17}
- 0.6|seen|oracle: {'wrong object moved': 1}
- 0.6|held-out|ours: {'wrong object moved': 8, 'nothing seen matches': 17}
- 0.6|held-out|oracle: {'wrong object moved': 1}
