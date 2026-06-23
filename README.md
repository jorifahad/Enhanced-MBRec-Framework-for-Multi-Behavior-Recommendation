# Enhanced MBRec Framework for Multi-Behavior Recommendation

This project implements an enhanced version of the MBRec framework for multi-behavior recommendation systems using Graph Neural Networks (GNNs).

The project aims to improve recommendation quality on the Taobao dataset by studying how different user behaviors contribute to recommendation performance and how noisy interactions affect the model.

---

# Project Idea

Most traditional recommender systems rely on a single interaction type such as purchases or clicks.

However, real e-commerce platforms contain multiple user behaviors, and each behavior reflects a different level of user interest.

In this project, we used four types of behaviors from the Taobao dataset:

| Behavior | Description | Interaction Strength |
|---|---|---|
| `pv` | Page View | Weak |
| `fav` | Favorite | Medium |
| `cart` | Add to Cart | Strong |
| `buy` | Purchase | Strongest |

The purchase behavior (`buy`) is treated as the target behavior, while the remaining behaviors are used as auxiliary information to help the model better understand user preferences.

---

# Project Structure

| File | Description |
|---|---|
| `labcode.py` | Main training and evaluation file |
| `DataHandler.py` | Loads and prepares the dataset |
| `NNLayers.py` | Neural network layers and utility functions |
| `Params.py` | Hyperparameter settings |
| `prepare_taobao.py` | Original Taobao dataset preprocessing |
| `prepare_taobao_improved.py` | Preprocessing with denoising and behavior weighting |
| `prepare_taobao_improved2.py` | Lighter denoising version |
| `prepare_taobao_tuned.py` | Final improved preprocessing version |
| `compare_saved_results.py` | Compares experimental results |

---

# Model Overview

The system is based on the following main components:

| Component | Purpose |
|---|---|
| Graph Neural Networks (GNNs) | Learn relationships between users and items |
| Attention Mechanisms | Learn the importance of different behaviors |
| Multi-Behavior Learning | Combine multiple types of user interactions |

The general workflow is:

```text
User Interactions
        ↓
Multi-Behavior Graph Construction
        ↓
GNN Message Passing
        ↓
Attention Mechanisms
        ↓
Recommendation Prediction
```

---

# Improvements Added
## 1. Denoising and Behavior-Aware Weighting

Different preprocessing versions were tested using strategies that combine denoising and behavior-aware weighting.

The preprocessing pipeline included:

- Removing weak and low-quality interactions
- Filtering unreliable users and items
- Assigning different importance weights to each behavior

Multiple weighting settings and filtering strengths were explored during the experiments. The final configuration was selected because it achieved the best performance results.

The best-performing weighting setting was:

| Behavior | Weight | Reason |
|---|---|---|
| `pv` | 0.3 | Weak and noisy signal |
| `fav` | 1 | Indicates moderate interest |
| `cart` | 2.0 | Indicates strong purchase intention |
| `buy` | 3.0 | Represents the strongest positive feedback |

These values were selected experimentally after comparing multiple weighting configurations and denoising strategies.

---

## 3. Hyperparameter Tuning

Several experiments were conducted using different hyperparameter settings.

The tuned parameters included:

| Parameter | Purpose |
|---|---|
| Learning Rate | Controls the optimization speed |
| Regularization | Reduces overfitting |
| Edge Dropout | Improves graph generalization |

Examples of tested configurations:

| Experiment | Learning Rate | Regularization | Keep Rate |
|---|---|---|---|
| `hyper_v1` | 0.0005 | 0.0001 | 0.9 |
| `hyper_v2` | 0.0003 | 0.00005 | 0.85 |

---

# Dataset

This project uses a processed subset of the Taobao User Behavior Dataset provided by Alibaba.

The dataset contains real-world e-commerce interactions, including:

| Interaction Type |
|---|
| Page Views |
| Favorites |
| Cart Actions |
| Purchases |

Due to hardware limitations, a filtered subset was used for training and evaluation.

After preprocessing and final filtering, the dataset used in the experiments contained:

| Dataset Detail | Value |
|---|---|
| Users | Approximately 200,000 |
| Items | Approximately 5,000 |
| Behavior Types | 4 |
| Dataset Type | Real-world multi-behavior e-commerce data |

A Leave-One-Out Split strategy was used. The last purchase interaction for each user was kept for testing, while the remaining interactions were used for training.

---

# Evaluation Metrics

The model was evaluated using the following metrics:

| Metric | Description |
|---|---|
| `HR@10` | Measures whether the correct item appears within the top 10 recommendations |
| `NDCG@10` | Measures the ranking quality of the recommendations |

---

# Experimental Results

The experiments showed that denoising weak interactions and applying behavior-aware weighting improved the reproduced MBRec performance on the same processed Taobao dataset.

This comparison was made within the same Taobao experimental setting, not against the original MBRec results on a different dataset.

The best results achieved were:

| Metric | Score |
|---|---|
| HR@10 | 0.3688 |
| NDCG@10 | 0.2630 |

---

# Technologies Used

| Technology |
|---|
| Python |
| TensorFlow v1 |
| NumPy |
| Pandas |
| SciPy |


# Reference

This project is based on:

> Multi-Behavior Graph Neural Networks for Recommender System (MBRec)

with additional improvements for denoising, behavior-aware weighting, and hyperparameter tuning.
