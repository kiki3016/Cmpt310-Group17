# Overlap baseline (Milestone 2, step 1)

Detector: threshold. KNN k: colour=31, shape=31 (trained on `data/dataset.json` train split).
Evaluation: 400 new scenes, seed 9310, overlap_prob 0.25. Every true object is scored, not just cleanly separated blobs.

| group | objects | matched | merged | poor fit | missed | KNN acc on matched (colour+shape) | end-to-end |
|---|---|---|---|---|---|---|---|
| isolated | 2346 | 100.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| near (<6 px) | 177 | 35.6% | 64.4% | 0.0% | 0.0% | 100.0% | 35.6% |
| on top | 584 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| hidden <20% | 397 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| hidden 20-45% | 124 | 0.0% | 100.0% | 0.0% | 0.0% | - | 0.0% |
| **all** | 3628 | 66.4% | 33.6% | 0.0% | 0.0% | 100.0% | 66.4% |

If segmentation were perfect (KNN given each object's true visible pixels):

| group | colour acc | shape acc |
|---|---|---|
| isolated | 100.0% | 100.0% |
| near (<6 px) | 100.0% | 100.0% |
| on top | 100.0% | 99.8% |
| hidden <20% | 100.0% | 76.6% |
| hidden 20-45% | 100.0% | 21.0% |

Overlapping objects only, by partner colour:

| partner | objects | matched | merged | end-to-end |
|---|---|---|---|---|
| different colour | 827 | 0.0% | 100.0% | 0.0% |
| same colour | 278 | 0.0% | 100.0% | 0.0% |

Merged blobs: 508. The KNN still outputs a label for every one of them: 34.4% match one of the objects inside, and 73.8% get a unanimous vote from all k neighbours, so the vote share cannot be used to flag a merged blob.
