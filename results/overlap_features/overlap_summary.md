# Overlap baseline (Milestone 2, step 1)

Detector: kmeans. KNN k: colour=3, shape=31 (trained on `data/dataset.json` train split).
Evaluation: 400 new scenes, seed 9310, overlap_prob 0.6. Every true object is scored, not just cleanly separated blobs.

| group | objects | matched | merged | poor fit | missed | KNN acc on matched (colour+shape) | end-to-end |
|---|---|---|---|---|---|---|---|
| isolated | 675 | 100.0% | 0.0% | 0.0% | 0.0% | 99.9% | 99.9% |
| near (<6 px) | 158 | 93.7% | 6.3% | 0.0% | 0.0% | 99.3% | 93.0% |
| on top | 674 | 78.9% | 21.1% | 0.0% | 0.0% | 97.6% | 77.0% |
| hidden <20% | 494 | 75.9% | 24.1% | 0.0% | 0.0% | 95.2% | 72.3% |
| hidden 20-45% | 225 | 72.0% | 28.0% | 0.0% | 0.0% | 93.8% | 67.6% |
| **all** | 2226 | 85.0% | 15.0% | 0.0% | 0.0% | 97.7% | 83.1% |

If segmentation were perfect (KNN given each object's true visible pixels):

| group | colour acc | shape acc |
|---|---|---|
| isolated | 100.0% | 100.0% |
| near (<6 px) | 100.0% | 100.0% |
| on top | 100.0% | 98.7% |
| hidden <20% | 100.0% | 96.8% |
| hidden 20-45% | 99.6% | 92.9% |

Overlapping objects only, by partner colour:

| partner | objects | matched | merged | end-to-end |
|---|---|---|---|---|
| different colour | 1067 | 98.8% | 1.2% | 95.1% |
| same colour | 326 | 4.6% | 95.4% | 4.0% |

Merged blobs: 158. The KNN still outputs a label for every one of them: 65.8% match one of the objects inside, and 97.5% get a unanimous vote from all k neighbours, so the vote share cannot be used to flag a merged blob.
