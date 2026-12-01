# Plant Identification Candidate-2 report

**Date:** 30 November 2026
**Decision:** Candidate-2 remains a candidate; no approval or activation was performed.

## Benchmark and training

- Device: CPU, 12 logical cores; Intel Family 6 Model 154; PyTorch 2.15 CPU. CUDA unavailable.
- System RAM: 15.73 GiB total; available memory stayed about 2.4 to 3.9 GiB during training. The training process used approximately 0.3 to 0.8 GiB.
- The end-to-end benchmark initially projected 82 minutes for 25 epochs and 99 minutes for 30. That projection was low. The measured sum of the 30 training and validation epochs was **2.66 hours**; epoch durations ranged 244.2 to 601.5 seconds (median 249.9). The laptop completed the run without exhausting memory.
- 30 epochs completed. Validation macro F1 selected **epoch 29**. Epoch 29 validation accuracy was 0.996070 and macro F1 0.994681.
- The exact existing 37,999 / 8,143 / 8,142 train/validation/test assignments and ordered 14-class mapping were used. Seed 20261130; 128x128 input; scratch ResNet18-small; mild flips, rotation and photometric augmentation; square-root inverse-frequency class weighting and label smoothing. Augmentation was training-only. Test split was opened only after validation selected the checkpoint.

## Held-out test comparison

Both models were evaluated on the same 8,142 rows. Candidate-1 metrics reproduce its saved test evaluation exactly.

| Metric | Candidate-1 | Candidate-2 | Change |
|---|---:|---:|---:|
| Accuracy | 0.909113 | 0.995578 | +0.086465 |
| Macro precision | 0.887822 | 0.993960 | +0.106138 |
| Macro recall | 0.912227 | 0.995677 | +0.083450 |
| Macro F1 | 0.893366 | 0.994811 | +0.101445 |

Uncalibrated test ECE/Brier/NLL: Candidate-1 0.037238/0.137967/0.291669; Candidate-2 0.033214/0.008106/0.046886. After a scalar temperature fitted on validation only (Candidate-1 0.8143; Candidate-2 0.6211), test ECE/Brier/NLL were 0.008106/0.135320/0.280487 and 0.001338/0.006761/0.016968. Temperature scaling changes confidence calibration, not class argmax or accuracy. These are in-domain PlantVillage metrics.

## Per-class metrics

| Plant | Test n | C1 precision | C1 recall | C1 F1 | C2 precision | C2 recall | C2 F1 | F1 change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| apple | 474 | 0.8012 | 0.8418 | 0.8210 | 0.9853 | 0.9873 | 0.9863 | +0.1653 |
| maize | 579 | 0.9794 | 0.9862 | 0.9828 | 0.9948 | 0.9983 | 0.9966 | +0.0138 |
| soybean | 763 | 0.9554 | 0.8991 | 0.9264 | 0.9961 | 0.9961 | 0.9961 | +0.0697 |
| potato | 322 | 0.7218 | 0.9348 | 0.8146 | 0.9908 | 1.0000 | 0.9954 | +0.1807 |
| tomato | 2722 | 0.9320 | 0.9269 | 0.9295 | 0.9985 | 0.9949 | 0.9967 | +0.0672 |
| grape | 609 | 1.0000 | 0.7833 | 0.8785 | 1.0000 | 0.9984 | 0.9992 | +0.1207 |
| citrus | 826 | 0.9815 | 0.9637 | 0.9725 | 0.9952 | 1.0000 | 0.9976 | +0.0251 |
| blueberry | 226 | 0.9106 | 0.9912 | 0.9492 | 0.9868 | 0.9956 | 0.9912 | +0.0420 |
| cherry | 286 | 0.6205 | 0.9545 | 0.7521 | 0.9965 | 0.9930 | 0.9947 | +0.2427 |
| peach | 396 | 0.9742 | 0.8586 | 0.9128 | 0.9949 | 0.9899 | 0.9924 | +0.0797 |
| bell_pepper | 371 | 0.9170 | 0.7143 | 0.8030 | 1.0000 | 0.9946 | 0.9973 | +0.1943 |
| raspberry | 57 | 0.8143 | 1.0000 | 0.8976 | 1.0000 | 1.0000 | 1.0000 | +0.1024 |
| squash | 276 | 0.9534 | 0.9638 | 0.9586 | 0.9892 | 1.0000 | 0.9946 | +0.0360 |
| strawberry | 235 | 0.8682 | 0.9532 | 0.9087 | 0.9873 | 0.9915 | 0.9894 | +0.0807 |

Watched class F1: Apple 0.8210  to  0.9863; Maize 0.9828  to  0.9966; Soybean 0.9264  to  0.9961; Potato 0.8146  to  0.9954; Tomato 0.9295  to  0.9967; Grapes 0.8785  to  0.9992; Bell Pepper 0.8030  to  0.9973.

## Confusion matrices and prior errors

Full Candidate-1 and Candidate-2 14-by-14 test confusion matrices are in the [evaluation report](../data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261130_054401/evaluation_report.json) and [comparison CSV](../data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261130_054401/confusion_matrix_comparison.csv). Rows are true classes, columns predicted classes in the existing class mapping order.

Candidate-1 Potato row: [0, 0, 0, 301, 16, 0, 0, 0, 0, 0, 1, 1, 1, 2]. Candidate-2 Potato row: [0, 0, 0, 322, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]. Tomato to Potato errors fell from 75 to 3; Grapes to Apple from 15 to 0; Potato to Soybean from 0 to 0.

Largest off-diagonal Candidate-1 pairs: tomato to potato 75, grape to tomato 58, soybean to cherry 44, bell_pepper to cherry 42, tomato to cherry 38, apple to tomato 34, apple to cherry 27, bell_pepper to tomato 26, tomato to apple 25, peach to tomato 24. Candidate-2: tomato to potato 3, tomato to maize 3, tomato to strawberry 2, tomato to soybean 2, tomato to apple 2, peach to citrus 2, peach to apple 2, cherry to tomato 2, apple to peach 2, apple to blueberry 2. Total off-diagonal errors: Candidate-1 740; Candidate-2 36.

## Artifact identity and lifecycle

- Candidate-1 checkpoint: data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261129_195943/best_model.pt; SHA-256 b3263233478dba84cf8b58972f0cd2f86f8c0091d2e8363c2689f6f35b3ce658; MLflow run 4954bc6e7eda4d3899ba7c1886be4c45; status remains candidate.
- Candidate-2 checkpoint: data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261130_054401/best_model.pt; SHA-256 b8e33607870ed277a79583c78c4c1ef0490377c70b13e23c6628510777d59a4c; MLflow experiment AgriVision_AI_Plant_Identification; run 18652d10940c4b79beb0fba2fd2ec4fc; registry model shared.plant.identifier.plantvillage14, version candidate-2, status candidate.
- Registry validation verified evaluation identity, metrics, taxonomy, checkpoint digest, architecture and class mapping. No approval/activation occurred.
- The disease model and canonical 17-plant catalogue were not changed. Candidate-2 covers only the existing 14-class taxonomy.

## Recommendation and limits

Candidate-2 is substantially better on this fixed, in-domain held-out PlantVillage split, including Apple, Potato, Grapes and Bell Pepper. Keep it as a candidate for human review. This result does not establish field performance: external field images and robustness across capture conditions were not evaluated. Do not activate solely from this score.

Candidate-2 uses a new ResNet architecture and 128x128 preprocessing; the current inference service remains wired to Candidate-1. Implement and independently smoke-test a reviewed loader/inference path before routing traffic to Candidate-2.
