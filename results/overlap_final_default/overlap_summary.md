# Overlap baseline (Milestone 2, step 1)

Detector: kmeans. KNN k: colour=3, shape=1 (trained on `data/dataset_kmeans.json` train split).
Evaluation: 400 new scenes, seed 9310, overlap_prob 0.25. Every true object is scored, not just cleanly separated blobs.

| group | objects | matched | merged | poor fit | missed | KNN acc on matched (colour+shape) | end-to-end |
|---|---|---|---|---|---|---|---|
| isolated | 2346 | 100.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| near (<6 px) | 177 | 89.3% | 10.7% | 0.0% | 0.0% | 100.0% | 89.3% |
| on top | 584 | 76.5% | 23.5% | 0.0% | 0.0% | 99.8% | 76.4% |
| hidden <20% | 397 | 75.8% | 24.2% | 0.0% | 0.0% | 99.3% | 75.3% |
| hidden 20-45% | 124 | 71.0% | 29.0% | 0.0% | 0.0% | 94.3% | 66.9% |
| **all** | 3628 | 92.1% | 7.9% | 0.0% | 0.0% | 99.8% | 91.8% |

If segmentation were perfect (KNN given each object's true visible pixels):

| group | colour acc | shape acc |
|---|---|---|
| isolated | 100.0% | 100.0% |
| near (<6 px) | 100.0% | 100.0% |
| on top | 100.0% | 100.0% |
| hidden <20% | 100.0% | 99.7% |
| hidden 20-45% | 100.0% | 96.0% |

Overlapping objects only, by partner colour:

| partner | objects | matched | merged | end-to-end |
|---|---|---|---|---|
| different colour | 827 | 99.6% | 0.4% | 98.7% |
| same colour | 278 | 4.3% | 95.7% | 4.3% |

Merged blobs: 140. The KNN still outputs a label for every one of them: 62.9% match one of the objects inside, and 100.0% get a unanimous vote from all k neighbours, so the vote share cannot be used to flag a merged blob.
