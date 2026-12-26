# Apar – İstifadəçi Rəylərinin Təsnifatı (DataRace.ai)

DataRace.ai platformasında keçirilən **Apar – İstifadəçi Rəylərinin Təsnifatı** (634 iştirakçı) yarışması üçün hazırladığım Machine Learning həlli. Yarışma qaydalarına uyğun olaraq dataset (`.csv`) repozitoriyaya əlavə edilməyib, yalnız təmizlənmiş kod (`prototype_2.ipynb`) yerləşdirilib.

## Nəticə
- **İctimai Xal (Public Score):** `0.90126`
- **Sıralama (Rank):** `232 / 634`
- **Yekun Model:** Hybrid Word + Char TF-IDF + Soft Voting Ensemble (`CalibratedClassifierCV(LinearSVC)` + `LogisticRegression`)

## Yanaşma və Eksperimentlər
| Mərhələ | Model / Texnika | Public Score |
|---|---|---|
| Baseline | TF-IDF (1–2 n-gram) + `LogisticRegression` | `0.82505` |
| v2 | TF-IDF + `LinearSVC` | `0.84141` |
| v3 | Üçdilli stop-words (AZ/RU/EN) + `LinearSVC` | `0.84560` |
| v4 | `Calibrated LinearSVC` + `LogisticRegression` Ensemble | `0.85270` |
| v5 | Hybrid Word + Char TF-IDF (`FeatureUnion`) + `LinearSVC` | `0.89821` |
| **Final** | **Hybrid TF-IDF + Soft Voting Ensemble (65% SVC / 35% LR)** | **`0.90126`** |

## İstifadə olunan texnologiyalar
- Python
- `scikit-learn` (`TfidfVectorizer`, `FeatureUnion`, `LinearSVC`, `CalibratedClassifierCV`, `LogisticRegression`)
- `pandas`, `numpy`, `re`
