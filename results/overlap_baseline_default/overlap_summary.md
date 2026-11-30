# Overlap baseline (Milestone 2, step 1)

Detector: colour threshold + contours. KNN k: colour=3, shape=31 (trained on `data/dataset.json` train split).
Evaluation: 400 new scenes, seed 9310, overlap_prob 0.25. Every true object is scored, not just cleanly separated blobs.

| group | objects | matched | merged | poor fit | missed | KNN acc on matched (colour+shape) | end-to-end |
|---|---|---|---|---|---|---|---|
| isolated | 1443 | 100.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| near (<6 px) | 110 | 27.3% | 72.7% | 0.0% | 0.0% | 100.0% | 27.3% |
| on top | 349 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| hidden <20% | 251 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| hidden 20-45% | 73 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| **all** | 2226 | 66.2% | 33.8% | 0.0% | 0.0% | 100.0% | 66.2% |

If segmentation were perfect (KNN given each object's true visible pixels):

| group | colour acc | shape acc |
|---|---|---|
| isolated | 100.0% | 100.0% |
| near (<6 px) | 100.0% | 100.0% |
| on top | 100.0% | 100.0% |
| hidden <20% | 100.0% | 72.9% |
| hidden 20-45% | 98.6% | 17.8% |

Overlapping objects only, by partner colour:

| partner | objects | matched | merged | end-to-end |
|---|---|---|---|---|
| different colour | 518 | 0.0% | 100.0% | 0.0% |
| same colour | 155 | 0.0% | 100.0% | 0.0% |

Merged blobs: 316. The KNN still outputs a label for every one of them: 32.0% match one of the objects inside, and 91.1% get a unanimous vote from all k neighbours, so the vote share cannot be used to flag a merged blob.
