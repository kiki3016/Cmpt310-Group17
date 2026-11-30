# Overlap baseline (Milestone 2, step 1)

Detector: colour threshold + contours. KNN k: colour=3, shape=31 (trained on `data/dataset.json` train split).
Evaluation: 400 new scenes, seed 9310, overlap_prob 0.6. Every true object is scored, not just cleanly separated blobs.

| group | objects | matched | merged | poor fit | missed | KNN acc on matched (colour+shape) | end-to-end |
|---|---|---|---|---|---|---|---|
| isolated | 675 | 100.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| near (<6 px) | 158 | 31.0% | 69.0% | 0.0% | 0.0% | 100.0% | 31.0% |
| on top | 674 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| hidden <20% | 494 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| hidden 20-45% | 225 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| **all** | 2226 | 32.5% | 67.5% | 0.0% | 0.0% | 100.0% | 32.5% |

If segmentation were perfect (KNN given each object's true visible pixels):

| group | colour acc | shape acc |
|---|---|---|
| isolated | 100.0% | 100.0% |
| near (<6 px) | 100.0% | 100.0% |
| on top | 100.0% | 100.0% |
| hidden <20% | 100.0% | 68.4% |
| hidden 20-45% | 99.6% | 23.6% |

Overlapping objects only, by partner colour:

| partner | objects | matched | merged | end-to-end |
|---|---|---|---|---|
| different colour | 1067 | 0.0% | 100.0% | 0.0% |
| same colour | 326 | 0.0% | 100.0% | 0.0% |

Merged blobs: 512. The KNN still outputs a label for every one of them: 33.2% match one of the objects inside, and 90.2% get a unanimous vote from all k neighbours, so the vote share cannot be used to flag a merged blob.
