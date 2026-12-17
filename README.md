[README.md](https://github.com/user-attachments/files/36478433/README.md)
# Gym Exercise Classification Using Deep Learning

**Authors:** Arad Mishkal and Tadiwanashe Chiremba  
**Institution:** Katz School of Science and Health, Yeshiva University  
**Final project — December 2026**

## Project overview

This project investigates static-image classification of 22 gym exercises using a custom convolutional neural network (CNN), pretrained ResNet-50 and Vision Transformer (ViT-Base). We examine potential data leakage, generalization to an external dataset, and targeted training-data enrichment to address squat misclassification. The task is exercise recognition, not repetition counting or assessment of exercise technique.

## Datasets

| Dataset | Images used | Purpose |
| --- | ---: | --- |
| [Hugging Face workout](https://huggingface.co/datasets/averrous/workout) | 13,853 | Training, validation and internal testing |
| [Hugging Face sub_workout](https://huggingface.co/datasets/averrous/sub_workout) | 3,212 | External evaluation: plank, push-up and squat |
| [Roboflow squat](https://universe.roboflow.com/xiaoyu-liu/squat-ntxfq) | 137 | Additional curated squat training images |

The external evaluation excludes sit-up because it is not one of the original 22 classes. Additional squat images were filtered for near duplicates and manually inspected before being added to the training partition. Dataset access and reuse remain subject to the original providers' terms.

## Methodology

1. Train and evaluate a custom CNN baseline.
2. Investigate potential leakage from visually similar frames using perceptual hashes and image embeddings.
3. Use cosine similarity and inferred image groups to construct group-aware partitions.
4. Fine-tune ImageNet-pretrained ResNet-50 and ViT-Base models.
5. Evaluate generalization on the external workout dataset and analyze class-specific errors.
6. Curate additional squat examples, retrain the pretrained architectures and compare performance.
7. Investigate CNN sensitivity to image perturbations, including rotation, blur and brightness.

## Experimental results

### Internal evaluation

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Custom CNN (original split) | 92.02% | 92.05% |
| ResNet-50 (corrected split) | 98.94% | 98.90% |
| ViT-Base (baseline) | 99.33% | 99.26% |
| ResNet-50 (enriched) | 99.29% | 99.27% |
| ViT-Base (enriched) | 98.86% | Not reported |

### External evaluation

| Model | Accuracy | Macro F1 | Squat recall | Top-5 accuracy |
| --- | ---: | ---: | ---: | ---: |
| Custom CNN | 43.34% | 53.78% | 3.70% | 67.34% |
| ResNet-50 (baseline) | 72.91% | 84.33% | 46.29% | 76.46% |
| ViT-Base (baseline) | 72.70% | 86.63% | 45.98% | 78.24% |
| ResNet-50 (enriched) | 89.01% | 94.97% | 78.24% | 97.29% |
| ViT-Base (enriched) | 88.57% | 95.31% | 77.44% | 94.65% |

External accuracy increased by 16.10 percentage points for ResNet-50 and 15.87 percentage points for ViT-Base after the enrichment experiments. These are observed comparisons, not isolated causal estimates of the effect of adding images. Results are as reported in the revised project report; consult the executed notebooks for run-specific metrics and settings.

## Notebook guide

The following filenames identify the main experiment stages in the documented notebook collection. Version suffixes may differ in the final repository.

| Notebook or filename prefix | Purpose |
| --- | --- |
| `Gym_Exercise_Fast_CNN_Colab` | Custom CNN baseline training |
| `Gym_CNN_Complete_Evaluation_Colab` | CNN evaluation and robustness analysis |
| `CNN_baseline_external_test` | CNN external evaluation |
| `Gym_ResNet50_Corrected_Splits_Colab` | ResNet-50 training using corrected partitions |
| `ViT_Base_original_test_set_dataset_test` | Baseline ViT internal evaluation |
| `ViT_Base_external_dataset_test` | Baseline ViT external evaluation |
| `01_Squat_Data_Preparation` | Additional squat data curation |
| `ResNet50_Squat_Enriched_Training_v2` | Enriched ResNet-50 training |
| `ResNet50_Squat_Enriched_Evaluation_Visuals` | Enriched ResNet-50 evaluation and visualization |
| `ViT_Base_Squat_Enriched_Training` | Enriched ViT training and evaluation |

## Environment and reproducibility

The experiments use Python, PyTorch, torchvision, Hugging Face Datasets, NumPy, pandas, scikit-learn, Pillow and Matplotlib in Google Colab. Individual notebooks contain their setup and configuration cells.

To inspect results, open an executed `.ipynb` file directly on GitHub or in Jupyter/Colab. Saved outputs provide evidence of the original experiments without requiring retraining.

To rerun experiments, use a GPU-enabled Colab runtime, install the dependencies specified in the relevant notebook, obtain the datasets and required split manifests/checkpoints, and update Google Drive paths to your own environment. Private API credentials must be supplied securely, not committed to the repository. Exact reproduction requires the original manifests, checkpoints and run configurations; their availability should be confirmed separately.

## Limitations

- Inferred visual groups reduce potential leakage but do not guarantee separation by original video or participant.
- The CNN baseline and corrected-split models were not evaluated under identical internal partition conditions.
- The external dataset informed the enrichment intervention and therefore is not an untouched final validation set.
- Training configuration differences and unverified cross-dataset overlap limit causal interpretation of the enrichment gains.
- Static images do not capture complete exercise motion or technique.

## Future work

Evaluate on independently collected, video-disjoint datasets; conduct controlled enrichment ablations with matched training configurations and multiple random seeds; investigate pose-based and temporal recognition methods.

## AI assistance and authorship

Generative AI assisted with code development, debugging, documentation and report preparation. The project authors are responsible for the experimental design, execution, data curation, interpretation and verification of the submitted work. Notebook documentation was edited with AI assistance without rerunning the experiments. Individual contributions and AI prompt records should be documented in accordance with the course submission requirements.
