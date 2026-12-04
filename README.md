# kaggle-playground-series-s6e12

## comp
Kaggle Playground Series - Season 6, Episode 12（Employee Attrition 予測コンペ）の実験・学習日記リポジトリ。
Notebook Expert（メダル獲得）も意識し、EDAによるデータ構造の解明からEnd-to-Endモデリングまでを体系的にまとめる。

## result
* public: TBD (実行後に記入)
* private: TBD
* CV (5-Fold OOF AUC): TBD
* Notebook: `[S6E12] Staircase EDA & GLM-Start Boosting`

## directory tree
```text
kaggle-playground-series-s6e12
├── README.md
├── data             <---- gitで管理する軽量データ・設定
├── data_ignore      <---- .gitignore対象（train/test.csv, OOF .npy, submission.csv）
├── nb               <---- 作業・公開用ノートブック（EDA + GLM-Start Boosting等）
├── nb_download      <---- 参考にした公開kagglenb
└── src              <---- 前処理・Nested TE・モデル学習用のPythonスクリプト
```

## Info
* **Evaluation Metric**: ROC-AUC
* **Validation Strategy**: 5-Fold StratifiedKFold（外側Fold内で内側5-FoldのNested OOF Target Encodingを実施）
* **Notebook UI設計**: HTML/CSSによるヒーローバナー、KPIカード、Quick Navigation（目次）、各セクションの `↑ Top` ボタン、Key Insightボックスを実装

## Timeline
```mermaid
gantt
    title S6E12 Timeline
    dateFormat YYYY-MM-DD
    section Official
    Competition Period : a1, 2026-12-01, 2026-12-31
    section Progress & Score
    Join & Top Solution Research : 2026-12-01, 2026-12-02
    EDA(6 Deep Dives) + GLM-Start Boost NB作成 : 2026-12-01, 2026-12-02
```

## EDA Findings
| No. | Analysis | Detail / Finding | Action |
| :--- | :--- | :--- | :--- |
| 2.1 | Univariate OOF AUC | 全27特徴量のPer-Value TE単変量AUCを算出。少数特徴量が強い単独シグナルを持つ**加法的構造**を確認。 | 線形モデル（GLM）＋浅い木（`num_leaves=4`）を主軸にする |
| 2.2 | Staircase Phenomenon | `burnout_score` や `engagement_score` 等の小数1桁スコアで、整数境界（`3.9 → 4.0`等）に階段状の離職率ジャンプが存在。 | 連続値としてだけでなく、全値をカテゴリキー化してTEする |
| 2.3 | Decimal Digit Pattern | 小数第1位（`.0`〜`.9`）単体でも離職率に周期的な偏り（Saw-tooth構造）を確認。 | 整数部（`i_`）と小数部（`d_`）トークンを明示的に作成 |
| 2.4 | `monthly_income` Tokens | LLMトークナイザ由来の左3桁チャンク（`inc_lead3`）が生の値や丸め処理より高い単変量AUCを記録。 | `inc_lead3`, `inc_tail`, 百の位・千の位キーを追加 |
| 2.5 | Pairwise Interactions | 相互作用の利得はごく一部のペア（`engagement_score × performance_rating` 等）に集中。 | 厳選ペアキーはStage-1のGLMにのみ投入し、木モデルの過学習を防ぐ |
| 2.6 | Train vs Test Drift | 全数値特徴量のKS統計量を確認。いずれも `0.05` を大きく下回り、分布シフトなし。 | 5-Fold CVをLBの信頼できる指標として採用 |

## Features
| Name | Scope | Detail | Ref |
| :--- | :--- | :--- | :--- |
| `v_{col}` | Single (GLM / LGBM) | 全27特徴量の完全一致値に対するNested Per-Value TE（`smooth=20.0`、`np.bincount`で高速化） | nb001 |
| `i_{col}`, `d_{col}` | Single (GLM / LGBM) | 小数1桁スコアの整数部・小数部トークンのNested TE | nb001 |
| `inc_lead3`, `inc_tail` | Single (GLM / LGBM) | `monthly_income` の左3桁・残り桁、百の位・千の位トークンのNested TE | nb001 |
| `vc_{key}` | Single (LGBM) | train+test全体での各キーの出現頻度（Value Count）。TEの信頼度判定用 | nb001 |
| `p_{c1}__{c2}` | Pair (GLM専用) | `engagement_score × performance_rating` 等の厳選8ペアの結合キーTE | nb001 |

## Models / Experiments
| Exp | Model | Features | CV (OOF AUC) | LB | Detail |
| :--- | :--- | :--- | :--- | :--- | :--- |
| exp001_s1 | Regularized GLM (`C=0.05`) | Single TE + Pair TE (Standardized) | TBD | - | Stage 1ベースライン。出力logitをStage 2の `init_score` に渡す |
| exp001_s2 | GLM-Start Boosting (`glm_boost`) | Raw + Single TE + Value Count | TBD | TBD | GLMのlogitを初期値に、`num_leaves=4`, `lr=0.03` の浅いLightGBMで残差学習 |
| exp002 (Todo) | Staircase Sparse GLM | One-Hot Sparse Matrix (`C=0.003`) | - | - | TEを使わず全値を同時最適化する線形モデル |
| exp003 (Todo) | RealMLP / Token NN | Integer/Decimal & 3-digit Tokens | - | - | 誤差構造の異なるNNモデルを追加し、Logit Stackingで多様性を確保 |

## References (Notebooks & Discussions)
| No. | Status | Name | Author | Detail | Url |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | Done | S6E12 Deep EDA: Synthetic Data Artifacts | Дворкин Евгений Владимирович (`@evgendvorkin`) | 合成データ特有のStaircase現象や数値トークン化のアーティファクト分析の参考 | [url](https://www.kaggle.com/code/evgendvorkin/s6e12-deep-eda-synthetic-data-artifacts) |
| 02 | Done | S6E12: 3 Pairs Carry 3/4 of Pair Gain | Georgy Mamarin (`@georgymamarin`) | 全351ペアのうち上位3ペアが相互作用利得の約74%を占めるという知見。GLM専用ペア設計の根拠 | [url](https://www.kaggle.com/code/georgymamarin/s6e12-lb-0-83733-3-pairs-carry-3-4-of-pair-gain) |
| 03 | Done | S6E12 Starter: EDA, Baselines & OOF Bank | Asterios Panoras (`@asteriospanoras`) | EDAからベースライン構築、OOF/Testアーティファクト保存までの綺麗なワークフロー構成 | [url](https://www.kaggle.com/code/asteriospanoras/s6e12-starter-eda-baselines-oof-bank) |

## 2026-12-01
### 効いたこと・重要仮説
* **浅い木（`num_leaves=3〜4`）が最強**: ほぼ加法的なデータ構造のため、深い木（31 leaves等）はノイズを拾ってCVが落ちる。
* **GLM-Start Boosting**: 線形モデルで加法成分と厳選ペアを一気に当てておき、浅いGBDTで残差だけを拾う2段階構成が単体モデルとして非常に強い。
* **End-to-End構成の徹底**: 外部の学習済み予測値データセット（`artifacts` 等）は混ぜず、コンペデータ単体で再現可能なパイプラインにすることでNotebookの学び・信頼性を担保する。

### 効かなかったこと（上位解法の知見メモ）
* 元データ（5,000行）のラベル率の直接流用。
* 木モデル単体への整数・小数トークン列の直接追加（Per-Value TEが既に情報を持つため冗長。ただしNNでは有効）。
* 深い木や一般的な特徴量エンジニアリング。

### Next Action
- [ ] Kaggle上で公開Notebookを実行し、実測のCV / LBスコアを `result`・`Models`・タイトルに反映
- [ ] 保存した `oof_glm_boost.npy` をベースに、Staircase Sparse GLM・Shallow XGBoost・RealMLPを追加
- [ ] 標準化Logitを用いた正則化Logistic Stack（Nested CV）および100% Refitブレンドを検証

--

# 2026-12-02 Kaggle日記（Playground Series S6E12）

## 実施したこと
- **上位解法と戦略の整理**: Staircase構造の重要性や、Originalデータ追加・5-Fold/10-Fold混在スタッキングの罠を確認。
- **モデル追加方針の決定**: 既存LGBM（5-Fold, seed=42）と同一基盤で、まずは多様性の大きい **PyTorch NN** を優先実装することに決定。
- **PyTorch GLM-Start Residual MLPの実装 ＆ 実行**:
  - 既存と同じ5-Fold＋Nested OOF TE＋Stage 1 GLMを基盤に、出力層ゼロ初期化のResidual MLPとFold別Plattキャリブレーションを実装。
  - 後段スタック用にLogit空間のOOF/Testを保存する構成とした。
  - **スコア結果**: 単体 **`0.83709`** を達成（既存LGBM `0.83771` に迫る精度で、多様性枠として十分有効な水準）。
- **UI統一 ＆ タイトル決定**: 既存LGBM Notebookと配色・HTMLデザインを統一し、スコアを反映したタイトル案を整理。

## 学び・気づき
- **GLM-StartはNNでも有効**: 出力層をゼロ初期化してGLMのLogitに足し込むことで、加法的ベースを壊さず非線形残差の学習に集中でき、単体でも高い精度が出た。
- **Fold一致のOOF管理が鍵**: 早い段階で複数ファミリーの5-Fold OOFを揃えることで、相関とブレンド効果を安全に検証できる。

## Next Action
- [x] PyTorch NN Notebookを実行し、スコア（`0.83709`）を記録
- [ ] 既存LGBM（`0.83771`）とNN（`0.83709`）のOOFをLogit空間でブレンドし、相関とCV改善幅を確認
- [ ] 同5-Fold基盤で **GLM-Start XGBoost / CatBoost** を追加

# 2026-12-04 Kaggle日記（Playground Series S6E12）

## 実施したこと
- **PyTorch GLM-Start Residual MLP（v1）の結果確認**
  - 単体スコア **`0.83709`** を達成（既存LGBM `0.83771` に迫る精度で、アンサンブルの多様性枠として十分機能する水準）。
- **Notebook v2（PLR + Multi-Seed）の設計・実装**
  - **Periodic Embeddings（PLR）の導入**: 数値・TE特徴量を学習可能な周期関数（$\sin / \cos$）で埋め込む層を追加し、NN単体でもStaircase構造の急峻な境界を捉えられるよう強化。
  - **Multi-Seed Averaging**: 各Foldで3シード（計15モデル）を学習してLogit平均を取る構成にし、NN特有の分散を抑制。
  - **UI・診断可視化の強化**: 4パネルの残差分析プロット（`NN Logit - GLM Logit` の分布・リスク帯別の補正量）と、5-Fold一致OOF（`oof_plr_nn_logit.npy`）の活用を訴求するInsight Boxを追加。

## 学び・気づき
- **PLRによる表現力向上**: 滑らかな関数しか近似しにくいMLPの弱点をPeriodic Embeddingsで補うことで、合成データ特有の階段境界への適応が期待できる。
- **可視化による説得力**: ゼロ初期化からスタートしたNNが「どのリスク帯の予測をどれだけ非線形に補正したか」を可視化することで、Notebookの分析価値が上がる。

## Next Action
- [ ] v2（PLR + 3-Seed ResMLP）をGPUで実行し、`0.83709` からの伸び幅を確認
- [ ] 既存LGBM（`0.83771`）とNNのOOFをLogit空間でブレンドし、相関係数とCV改善幅を検証
- [ ] 同5-Fold基盤で **GLM-Start XGBoost / CatBoost** を追加