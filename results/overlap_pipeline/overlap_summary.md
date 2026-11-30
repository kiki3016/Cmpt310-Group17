# Overlap baseline (Milestone 2, step 1)

Detector: kmeans. KNN k: colour=3, shape=1 (trained on `data/dataset_pipeline.json` train split).
Evaluation: 400 new scenes, seed 9310, overlap_prob 0.6. Every true object is scored, not just cleanly separated blobs.

| group | objects | matched | merged | poor fit | missed | KNN acc on matched (colour+shape) | end-to-end |
|---|---|---|---|---|---|---|---|
| isolated | 994 | 100.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| near (<6 px) | 278 | 89.2% | 10.8% | 0.0% | 0.0% | 100.0% | 89.2% |
| on top | 1107 | 77.6% | 22.4% | 0.0% | 0.0% | 99.1% | 76.9% |
| hidden <20% | 817 | 70.6% | 29.4% | 0.0% | 0.0% | 96.9% | 68.4% |
| hidden 20-45% | 432 | 65.0% | 35.0% | 0.0% | 0.0% | 92.9% | 60.4% |
| **all** | 3628 | 81.6% | 18.4% | 0.0% | 0.0% | 98.4% | 80.3% |

If segmentation were perfect (KNN given each object's true visible pixels):

| group | colour acc | shape acc |
|---|---|---|
| isolated | 100.0% | 100.0% |
| near (<6 px) | 100.0% | 100.0% |
| on top | 100.0% | 99.2% |
| hidden <20% | 100.0% | 98.5% |
| hidden 20-45% | 100.0% | 93.5% |

Overlapping objects only, by partner colour:

| partner | objects | matched | merged | end-to-end |
|---|---|---|---|---|
| different colour | 1706 | 98.4% | 1.6% | 96.0% |
| same colour | 650 | 6.0% | 94.0% | 5.2% |

Merged blobs: 317. The KNN still outputs a label for every one of them: 68.5% match one of the objects inside, and 100.0% get a unanimous vote from all k neighbours, so the vote share cannot be used to flag a merged blob.
