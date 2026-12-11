# Overlap baseline (Milestone 2, step 1)

Detector: threshold. KNN k: colour=31, shape=31 (trained on `data/dataset.json` train split).
Evaluation: 400 new scenes, seed 9310, overlap_prob 0.6. Every true object is scored, not just cleanly separated blobs.

| group | objects | matched | merged | poor fit | missed | KNN acc on matched (colour+shape) | end-to-end |
|---|---|---|---|---|---|---|---|
| isolated | 994 | 100.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| near (<6 px) | 278 | 32.4% | 67.6% | 0.0% | 0.0% | 100.0% | 32.4% |
| on top | 1107 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| hidden <20% | 817 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| hidden 20-45% | 432 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| **all** | 3628 | 29.9% | 70.1% | 0.0% | 0.0% | 100.0% | 29.9% |

If segmentation were perfect (KNN given each object's true visible pixels):

| group | colour acc | shape acc |
|---|---|---|
| isolated | 100.0% | 100.0% |
| near (<6 px) | 100.0% | 100.0% |
| on top | 100.0% | 98.6% |
| hidden <20% | 100.0% | 77.8% |
| hidden 20-45% | 100.0% | 25.0% |

Overlapping objects only, by partner colour:

| partner | objects | matched | merged | end-to-end |
|---|---|---|---|---|
| different colour | 1706 | 0.0% | 100.0% | 0.0% |
| same colour | 650 | 0.0% | 100.0% | 0.0% |

Merged blobs: 757. The KNN still outputs a label for every one of them: 35.4% match one of the objects inside, and 71.7% get a unanimous vote from all k neighbours, so the vote share cannot be used to flag a merged blob.
