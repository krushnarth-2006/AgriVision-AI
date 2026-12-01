# Plant identification Candidate-1 diagnostic

**Date:** 30 November 2026
**Scope:** diagnose Candidate-1; no training, checkpoint writes, registry transitions, or test-set re-evaluation.

## Findings

The errors are consistent with generalization limits in Candidate-1, rather than a demonstrated class-index or preprocessing mismatch. The exact visual/feature cause of any single error cannot be proven from aggregate metrics; Candidate-1 has no saved saliency or per-image explanation artifact.

- Registry model `shared.plant.identifier.plantvillage14`, version `candidate-1`, points at the existing `best_model.pt`. Its recorded SHA-256 is `b3263233478dba84cf8b58972f0cd2f86f8c0091d2e8363c2689f6f35b3ce658`; the on-disk hash matches. The model, training, dataset, and registry class mappings agree on the same ordered 14 IDs and taxonomy `1.2.0`.
- Training and inference both use JPEG draft decode, RGB, bilinear resize to 64×64, float32 rescale by 1/255, CHW layout and ImageNet mean/std. The 54,284 indexed source images are all 256×256, so the model discards spatial detail when reducing them to 64×64. There is no evidence that inference applies a different crop or channel order.
- The architecture is a small scratch CNN: four Conv/GroupNorm/SiLU/MaxPool blocks (16, 32, 64 and 96 channels) followed by global average pooling and a linear 14-class head. Candidate-1 selected epoch 6. Training augmentation was horizontal flip only; class-weighted cross entropy addressed frequency imbalance, but did not add rotations, scale, crop, lighting, color, or background variation.
- PlantVillage uses controlled image capture. This split does not establish behavior on field images with varied backgrounds, lighting, focus, leaf scale, or multiple objects.
- The 17-plant catalog remains intact. The checkpoint maps 14 plants; Wheat, Sorghum and Groundnut are not in its class mapping.

The earlier candidate smoke report did not save source image IDs. Replaying its reported Grapes→Apple at 0.789 and Potato→Soybean at 0.588 outputs on the first matching validation examples did not reproduce those exact values with the unchanged checkpoint: those rows instead produced Grapes→Tomato at 0.475 and Potato→Soybean at 0.477 (both below the current 0.65 UI confidence threshold). The broader failure pattern is reproducible: a full validation inference pass found Grapes→Apple examples, including one at 0.792 confidence. The exact images from the prior smoke cannot be attributed without their paths or SHA-256 values.

## Candidate-1 held-out test results

The values below are from the existing saved evaluation on 8,142 test images, evaluated once after validation selected epoch 6. The saved confusion matrix is [confusion_matrix.csv](../data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261129_195943/confusion_matrix.csv); rows are true classes and columns are predicted classes in `class_mapping.json` order.

| Plant | Train images | Test support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple | 2,215 | 474 | 0.8012 | 0.8418 | 0.8210 |
| Maize | 2,696 | 579 | 0.9794 | 0.9862 | 0.9828 |
| Soybean | 3,564 | 763 | 0.9554 | 0.8991 | 0.9264 |
| Potato | 1,507 | 322 | 0.7218 | 0.9348 | 0.8146 |
| Tomato | 12,701 | 2,722 | 0.9320 | 0.9269 | 0.9295 |
| Grapes | 2,844 | 609 | 1.0000 | 0.7833 | 0.8785 |
| Citrus | 3,854 | 826 | 0.9815 | 0.9637 | 0.9725 |
| Blueberry | 1,051 | 226 | 0.9106 | 0.9912 | 0.9492 |
| Cherry | 1,334 | 286 | 0.6205 | 0.9545 | 0.7521 |
| Peach | 1,862 | 396 | 0.9742 | 0.8586 | 0.9128 |
| Bell Pepper | 1,733 | 371 | 0.9170 | 0.7143 | 0.8030 |
| Raspberry | 260 | 57 | 0.8143 | 1.0000 | 0.8976 |
| Squash | 1,284 | 276 | 0.9534 | 0.9638 | 0.9586 |
| Strawberry | 1,094 | 235 | 0.8682 | 0.9532 | 0.9087 |

Overall test accuracy is `0.909113`, macro F1 `0.893366`. Largest off-diagonal test errors are Tomato→Potato (75), Grapes→Tomato (58), Soybean→Cherry (44), Bell Pepper→Cherry (42), Tomato→Cherry (38), Apple→Tomato (34), and Apple→Cherry (27). Potato's high recall but low precision means it absorbs false positives, especially Tomato; it does not mean Potato recognition is robust for every disease appearance.

## Validation confidence diagnostic

An inference-only pass through `PlantIdentifierService.identify` processed all 8,143 validation images. It reproduced the saved epoch-6 validation accuracy exactly (`0.903721`). Ten equal-width confidence bins yielded expected calibration error (ECE) `0.03088` on this in-domain split. In the 0.9–1.0 bin, accuracy was `0.9921` and mean confidence `0.9734`; in 0.7–0.8, accuracy was `0.8204` and mean confidence `0.7509`. These aggregate figures do not guarantee class-wise calibration: some individual Grapes errors were above 0.79 confidence. Candidate-1 did not save test logits, so this report does not claim test-set calibration. Calibration is not a fix for class identity errors.

## Candidate comparison and next step

Candidate-2 has now been trained and evaluated; see the complete [Candidate-2 report](plant_identification_candidate2_report.md). It used the exact existing splits and mapping. On the same 8,142 held-out rows, Candidate-1 reproduced its saved result (accuracy 0.909113, macro F1 0.893366), while Candidate-2 scored accuracy 0.995578 and macro F1 0.994811. The validation-selected Candidate-2 checkpoint is epoch 29 of 30. Full class metrics, calibration and confusion matrices are in that report.

Candidate-2 remains a separate candidate. Neither model was approved or activated. Candidate-1 checkpoint, run and registry history; the disease model; and the 17-plant catalogue remain unchanged. Candidate-2 uses a distinct architecture and 128x128 preprocessing; production inference still needs a reviewed loader and smoke test before routing to it.

The pre-run benchmark estimated 82 to 99 minutes, but the measured 30-epoch training and validation time was 2.66 hours. The initial benchmark understated sustained runtime.

## Recommendation

Keep Candidate-2 as a promising in-domain PlantVillage candidate for human review. Its held-out score is materially higher than Candidate-1 on the same original split, but this is not external field validation. Do not approve or activate automatically. Check external field images and integrate its architecture and preprocessing through a separate, reviewed inference path before production use.
