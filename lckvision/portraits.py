ROLES = ["top", "jungle", "mid", "adc", "support"]


def players():
    return [("blue", role) for role in ROLES] + [("red", role) for role in ROLES]


