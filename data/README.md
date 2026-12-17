# Data

The dataset is a **synthetic TikTok-style dataset** provided by the Recommender Systems
elective. It is not redistributed in this repository.

To run the project, place the three files in `data/raw/`:

```
data/raw/
├── users.csv          # 500 users: gender, age, country, preferred_categories, activity_level
├── videos.csv         # 1,000 videos: creator, category, views, likes, length, upload_date, hashtags
└── interactions.csv   # 54,485 interactions: session, timestamp, watch_time, completion_rate,
                       # interaction_type (view/like/skip/share/comment), liked, shared, commented
```

`data/raw/` and `data/processed/` are git-ignored.

