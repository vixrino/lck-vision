ZONES = ["blue base", "red base", "top", "bot", "mid", "river", "blue jungle", "red jungle"]


def zone(x, y):
    if x < 0.22 and y > 0.78:
        return "blue base"
    if x > 0.78 and y < 0.22:
        return "red base"
    if x < 0.14 or y < 0.14:
        return "top"
    if x > 0.86 or y > 0.86:
        return "bot"
    if abs(x + y - 1) < 0.1:
        return "mid"
    if abs(x - y) < 0.08:
        return "river"
    return "blue jungle" if y > x else "red jungle"


def add_zones(df):
    df = df.copy()
    df["zone"] = [zone(x, y) for x, y in zip(df["x"], df["y"])]
    return df


def occupancy(df):
    df = add_zones(df)
    table = df.groupby(["team", "role"])["zone"].value_counts(normalize=True).unstack(fill_value=0)
    return table.reindex(columns=ZONES, fill_value=0)
