import pandas as pd

results = pd.DataFrame(
    {
        "municipality": ["Oakville"] * 6 + ["Elmford"] * 4,
        "year": [2018, 2018, 2018, 2022, 2022, 2022, 2018, 2018, 2022, 2022],
        "party": [
            "Green",
            "Blue",
            "Red",
            "Green",
            "Blue",
            "Red",
            "Green",
            "Blue",
            "Green",
            "Blue",
        ],
        "votes": [90, 250, 60, 120, 300, 80, 55, 45, 40, 60],
    }
)
demo = pd.DataFrame(
    {
        "municipality": ["Oakville", "Oakville", "Elmford", "Elmford"],
        "year": [2018, 2022, 2018, 2022],
        "avg_income": [39000, 41000, 28000, 29000],
    }
)

totals = results.groupby(["municipality", "year"])["votes"].transform("sum")
results["share"] = (results["votes"] / totals * 100).round(1)

results = results.sort_values(["municipality", "party", "year"])
results["prev_share"] = results.groupby(["municipality", "party"])["share"].shift(1)

results["swing"] = results["share"] - results["prev_share"]

results = results.merge(
    demo, on=["municipality", "year"], how="left", validate="many_to_one"
)

print(results)
print(
    results[
        (results["municipality"] == "Elmford") & (results["year"] == 2022)
    ].sort_values(by="share", ascending=False)
)
