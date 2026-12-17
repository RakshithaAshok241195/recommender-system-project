# TikTok-Style Video Recommender System

When you open TikTok, you don't search for anything: the app decides what you see first. This project is a small version of that idea. For each user, it produces a ranked list of 10 videos they are likely to engage with. I built it for the Recommender Systems elective, on a synthetic dataset.

**Result:** the final system reaches almost 4 times the NDCG@10 of a popularity baseline, and gives the most diverse lists of all nine models tested.

## 1. The assignment

The main question is not "will this user watch this video?" but "which videos belong at the top of the feed?" That makes it a **ranking problem**. The project asks for:

- a three-stage pipeline: candidate generation, ranking and reordering
- NDCG@10 and Recall@10 on a temporal split, against a popularity baseline
- a comparison with a different type of architecture
- at least one measure beyond accuracy
- a discussion of design choices and responsibility

## 2. The data

| File | Contents |
|---|---|
| `users.csv` | 500 users, with their preferred categories, age, country and activity level |
| `videos.csv` | 1,000 videos, with their category, length, creator and upload date |
| `interactions.csv` | 54,485 interactions from 2025: who watched what, for how long, and whether they skipped, liked, shared or commented |

**Implicit feedback.** There are no star ratings, only behaviour. A missing interaction does not mean dislike: most likely, the user never saw the video.

**Density.** In a table with users as rows and videos as columns, about 8% of the cells are filled. Real platforms are usually far below 1%, so this dataset is easier than reality.

### What the EDA basically showed me

| Finding | Design decision |
|---|---|
| 82% of interactions are in a user's preferred categories | Use category as a content-based signal |
| Videos watched for at least 80% get a like, share or comment 35% of the time, against 10% for the rest | Grade relevance instead of treating every view the same |
| There is no real long tail: the top 10% of videos get only 17% of interactions | Personalise instead of relying on popularity |
| The previous video does not predict the category of the next one | Expect little benefit from a model that learns from order |
| Every interaction has a timestamp | Train on the past, test on the future |

**Relevance grades:** 0 = skipped, 1 = watched less than 80%, 2 = watched at least 80%, 3 = liked, shared or commented.

## 3. How the models are evaluated

Each model trains on everything before a month and predicts that month. This is repeated for July to December 2025. A random split would let a model learn from the future, so the split is always by time. Only videos that are new to the user count.

November was also used to choose settings, such as the category limit. December was the final test: it was evaluated once, after the system was finished.

| Metric | Question it answers |
|---|---|
| NDCG@10 | Are the most relevant videos near the top of the list? |
| Recall@10 | How many of the relevant videos are in the top 10? |
| Recall@100 | Does candidate generation find enough good videos? Each model suggests 100. |
| Intra-list similarity | How many pairs of videos in the top 10 share a category? Lower is more diverse. |

**Why the scores look low.** A user watches about 17 new videos a month, out of roughly 900. Random recommendations score about 0.015 on NDCG@10, so the models should be compared with each other, not with a perfect score of 1.

## 4. Baseline and first models

**Popularity (baseline).** Everyone gets the most watched videos. It is simple and not personal, so any useful personalised model should beat it. It scores 0.017, close to random, because views are spread evenly across videos.

**Category preference (content-based filtering).** It recommends videos from the categories a user prefers, in random order within them. It scores 0.067.

**iALS (collaborative filtering, model-based).** Collaborative filtering ignores what a video is about and learns only from behaviour. iALS uses matrix factorisation: it describes each user and each video with 16 learned numbers, called latent factors. If they match well, the video scores high. Stronger actions, such as a share, get more confidence. It scores 0.062.

**Item-kNN (collaborative filtering, memory-based).** It compares videos directly: people who watched this also watched that. Each video keeps its 20 most similar videos. It scores 0.063.

All three personalised models score almost 4 times higher than the baseline. Each one uses a different signal, so the next step was to combine them.

## 5. The final system

The final system is a hybrid: it combines content-based and collaborative filtering in three stages.

```mermaid
flowchart LR
    V["907 available videos"] --> A["Category preference<br/>content-based"]
    V --> B["iALS<br/>matrix factorisation"]
    V --> C["Item-kNN<br/>item similarity"]
    A -->|top 100| P["About 162<br/>candidates"]
    B -->|top 100| P
    C -->|top 100| P
    P --> R["Ranking<br/>LightGBM + LambdaRank<br/>6 features"]
    R --> D["Reordering<br/>max 4 per category"]
    D --> T["Top 10"]
```

*The numbers are for November.*

### Stage 1: candidate generation

Each of the three models suggests its 100 best videos. Many overlap, so about 162 different videos remain per user. Platforms with millions of videos need this step, because scoring everything would be too slow.

### Stage 2: ranking

LightGBM puts the candidates in order. It builds 100 small decision trees, where each tree corrects the errors of the ones before it. The LambdaRank objective trains it to get the order right, especially at the top.

It uses six features: the iALS score, the item-kNN score, category match, category rank, recent popularity and video age. In November, category match helped the most (30%), followed by the item-kNN score (23%) and video age (22%). The ranker learns from the three months before each test month.

### Stage 3: reordering

The ranker scores every video separately, so it does not notice when a list becomes repetitive. The last stage therefore allows at most 4 videos per category.

For one user who likes four categories, sorting their preferred videos by popularity gave 10 News videos out of 10. The ranker gave 6 Technology videos. With the limit, all four categories appear and none has more than 4.


## 6. Comparison with SASRec

SASRec (Kang & McAuley, 2018) is a transformer with a very different idea: it learns from the **order** in which someone watches videos. It takes the last 50 interactions and turns each video into 32 learned numbers. Self-attention decides which past videos matter most, and the model predicts the next one.

| | Final system | SASRec |
|---|---|---|
| Architecture | Hybrid with boosted decision trees | Transformer |
| Learns from | Preferences, history and video information | The order of watched videos |
| Objective | Best order of the list (LambdaRank) | Next video |
| NDCG@10 | 0.066 | 0.056 |
| Intra-list similarity | 0.29 | 0.69 |

**Does order matter?** I shuffled every user's history and trained SASRec again. From July to November, the score went from 0.056 to 0.051. This difference is not statistically significant (95% CI from -0.002 to 0.012). It fits the exploratory analysis: this dataset shows no evidence that order helps.

I also tested two other neural models: NCF, which adds a neural network to matrix factorisation, and BERT4Rec, a transformer that learns by filling in hidden videos. Neither outperformed the ranker.

## 7. Results

Mean of six monthly tests, July to December 2025:

| Model | Type | NDCG@10 | Recall@10 | Recall@100 | Intra-list similarity | NDCG@10, December |
|---|---|---|---|---|---|---|
| Popularity | Baseline | 0.017 | 0.014 | 0.130 | 0.40 | 0.019 |
| Category preference | Content-based | 0.067 | 0.055 | 0.492 | 0.35 | 0.060 |
| iALS | Collaborative | 0.062 | 0.052 | 0.431 | 0.53 | 0.061 |
| Item-kNN | Collaborative | 0.063 | 0.052 | 0.453 | 0.52 | 0.065 |
| SASRec | Transformer | 0.056 | 0.046 | 0.319 | 0.69 | 0.059 |
| NCF | Neural network | 0.064 | 0.052 | 0.421 | 0.51 | 0.059 |
| BERT4Rec | Transformer | 0.046 | 0.038 | 0.266 | 0.41 | 0.046 |
| Ranker | Hybrid | 0.068 | 0.058 | 0.493 | 0.41 | 0.056 |
| **Final system** | **Ranker + limit of 4** | **0.066** | **0.055** | **0.493** | **0.29** | **0.056** |

![All models compared on NDCG@10 and same-category pairs](reports/figures/results.png)
*

### What the results show

**Personalisation matters most.** Every personalised model clearly beats the popularity baseline.

**More complex is not always better.** The final system is statistically tied with the simple category model on accuracy (difference -0.001, 95% CI from -0.006 to 0.004).

**Diversity costs little here.** The category limit lowers intra-list similarity from 0.41 to 0.29, for a loss of 0.002 in NDCG@10.

**One month can mislead.** In November, the ranker looked like the clear winner. Over six months, that lead disappeared. In December, the final system scored about 3 times the baseline, but did not outperform the other personalised models.

### Why this system, if it does not have the highest NDCG?

The goal was not accuracy alone. The final system is almost as accurate as the ranker and level with category preference, but its lists are clearly more diverse than both. For a feed that people use every day, I think that is the best balance. If only accuracy or simplicity mattered, category preference would be a good choice.

## 8. Responsibility and limitations

**Feedback loops.** A system that learns from past behaviour can keep showing more of the same, and the feed becomes narrower. The category limit reduces this, but I did not simulate it over time.

**Popularity bias.** In November, 25% of recommendations came from the most popular 20% of videos, against 48% for iALS. Still, only 299 of 907 videos reached anyone's top 10. The limit adds variety for each user, but does not give every creator a fair chance.

**Engagement is only a proxy.** People also finish videos that upset them, and a comment can be angry. The data cannot show whether a video was worth their time. This is the risk I find hardest to solve.

**Limitations**

- The data is synthetic, so the results show the method, not real-world performance.
- Offline tests cannot reward a good video that a user never saw.
- The neural models are small versions with light tuning.

**Next steps:** test with real users (A/B test), update the models in near real time, and give rarely shown videos more exposure.

## 9. project files

| Path | Contents |
|---|---|
| `notebooks/01_eda.ipynb` | Data exploration and design decisions |
| `notebooks/02_my_models.ipynb` | All models, results, the final test and responsibility |
| `src/recsys/` | Models, metrics and evaluation code |
| `tests/` | Automated tests |
| `demo/` | Interactive Streamlit demo |

## 10. Interactive demo

![The demo: a phone with a For You feed, next to the category limit and its effect](reports/figures/demo.png)

The demo shows the November recommendations of three users from the dataset in a TikTok-style feed. You can compare the popular feed with the final system, see what raised the score of each video, and change the category limit.

```bash
cd demo
streamlit run app.py
```

It works without the course data. The recommendations were calculated beforehand with `demo/export_data.py`, and the category limit is applied live in the page. The avatars are illustrations, not real people. The scores are for November only, so they differ from the six-month averages above.

## 11. research Papers referred 

- iALS: Hu, Koren & Volinsky (2008)
- Item-kNN: Sarwar et al. (2001)
- LightGBM: Ke et al. (2017); LambdaRank: Burges (2010)
- SASRec: Kang & McAuley (2018)
- NCF: He et al. (2017)
- BERT4Rec: Sun et al. (2019)

