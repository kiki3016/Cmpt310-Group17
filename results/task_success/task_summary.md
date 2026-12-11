# End-to-end task success rate

200 test scenes per overlap level (seeds from 77311), one command per scene per word set. Both word sets are in the shipped parser's training vocabulary. Success = the asked-for object is inside the asked-for box and nothing else was moved into a box. *Oracle* = same parser, matcher and arm, but Seeing replaced by the simulator's true labels.

| overlap | words | ours | oracle (true labels) | ours, target not covered | ours, target covered |
|---|---|---|---|---|---|
| 0.25 | plain words | 93.5% | 100.0% | 95.5% | 79.2% |
| 0.25 | synonyms | 93.5% | 100.0% | 95.5% | 79.2% |
| 0.6 | plain words | 87.5% | 99.5% | 92.1% | 77.0% |
| 0.6 | synonyms | 87.5% | 99.5% | 92.1% | 77.0% |

Failure reasons (ours / oracle):

- 0.25|plain words|ours: {'nothing seen matches': 10, 'wrong object moved': 3}
- 0.25|synonyms|ours: {'nothing seen matches': 10, 'wrong object moved': 3}
- 0.6|plain words|ours: {'wrong object moved': 8, 'nothing seen matches': 17}
- 0.6|plain words|oracle: {'wrong object moved': 1}
- 0.6|synonyms|ours: {'wrong object moved': 8, 'nothing seen matches': 17}
- 0.6|synonyms|oracle: {'wrong object moved': 1}
