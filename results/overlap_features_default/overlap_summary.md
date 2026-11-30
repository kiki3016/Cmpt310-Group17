# Overlap baseline (Milestone 2, step 1)

Detector: kmeans. KNN k: colour=3, shape=31 (trained on `data/dataset.json` train split).
Evaluation: 400 new scenes, seed 9310, overlap_prob 0.25. Every true object is scored, not just cleanly separated blobs.

| group | objects | matched | merged | poor fit | missed | KNN acc on matched (colour+shape) | end-to-end |
|---|---|---|---|---|---|---|---|
| isolated | 1443 | 100.0% | 0.0% | 0.0% | 0.0% | 99.8% | 99.8% |
| near (<6 px) | 110 | 91.8% | 8.2% | 0.0% | 0.0% | 99.0% | 90.9% |
| on top | 349 | 79.9% | 20.1% | 0.0% | 0.0% | 98.9% | 79.1% |
| hidden <20% | 251 | 78.1% | 21.9% | 0.0% | 0.0% | 98.5% | 76.9% |
| hidden 20-45% | 73 | 71.2% | 28.8% | 0.0% | 0.0% | 98.1% | 69.9% |
| **all** | 2226 | 93.0% | 7.0% | 0.0% | 0.0% | 99.5% | 92.5% |

If segmentation were perfect (KNN given each object's true visible pixels):

| group | colour acc | shape acc |
|---|---|---|
| isolated | 100.0% | 100.0% |
| near (<6 px) | 100.0% | 100.0% |
| on top | 100.0% | 98.9% |
| hidden <20% | 100.0% | 99.2% |
| hidden 20-45% | 98.6% | 98.6% |

Overlapping objects only, by partner colour:

| partner | objects | matched | merged | end-to-end |
|---|---|---|---|---|
| different colour | 518 | 100.0% | 0.0% | 98.6% |
| same colour | 155 | 5.8% | 94.2% | 5.8% |

Merged blobs: 74. The KNN still outputs a label for every one of them: 60.8% match one of the objects inside, and 95.9% get a unanimous vote from all k neighbours, so the vote share cannot be used to flag a merged blob.
