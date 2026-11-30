import lightgbm as lgb
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
years = [2010, 2014, 2018, 2022]
parties = ["Green", "Blue", "Red", "Yellow"]
n = 200

demo = pd.DataFrame(
    {
        "municipality": [f"M{i:03d}" for i in range(n)],
        "avg_income": rng.normal(35000, 7000, n).round(-2),
        "pct_university": rng.beta(3, 7, n).round(3),
    }
)
inc = (demo["avg_income"].values - 35000) / 7000
edu = (demo["pct_university"].values - 0.3) / 0.14
coef_inc = np.array([0.1, 0.5, -0.5, 0.0])
coef_edu = np.array([0.6, 0.1, -0.3, -0.2])
loyalty = rng.normal(0, 0.4, (n, 4))
turnout = rng.integers(800, 20000, n)

rows = []
for y in years:
    mood = rng.normal(0, 0.3, 4)
    noise = rng.normal(0, 0.15, (n, 4))
    score = inc[:, None] * coef_inc + edu[:, None] * coef_edu + loyalty + mood + noise
    share = np.exp(score) / np.exp(score).sum(axis=1, keepdims=True)
    votes = (share * turnout[:, None]).round().astype(int)
    for j, p in enumerate(parties):
        rows.append(
            pd.DataFrame(
                {
                    "municipality": demo["municipality"],
                    "year": y,
                    "party": p,
                    "votes": votes[:, j],
                }
            )
        )
results = pd.concat(rows, ignore_index=True)

nat = results.groupby(["year", "party"])["votes"].sum()
nat = nat / nat.groupby(level="year").transform("sum") * 100
polls = (nat + rng.normal(0, 1.5, len(nat))).round(1).rename("poll").reset_index()

totals = results.groupby(["municipality", "year"])["votes"].transform("sum")
results["share"] = (results["votes"] / totals * 100).round(1)

results = results.sort_values(["municipality", "year", "party"])
results["prev_share"] = results.groupby(["municipality", "party"])["share"].shift(1)

results = results.merge(demo, on="municipality", how="left", validate="many_to_one")

results = results.merge(polls, on=["year", "party"], how="left", validate="many_to_one")

data = pd.DataFrame(
    {
        "share": results["share"],
        "prev_share": results["prev_share"],
        "avg_income": results["avg_income"],
        "pct_university": results["pct_university"],
        "poll": results["poll"],
    }
)

print(data.shape)
print(len(data[data["prev_share"].isnull()]))
