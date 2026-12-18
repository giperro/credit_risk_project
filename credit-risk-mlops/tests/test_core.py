import pandas as pd
from src.features import clean_schema, split_features_target
from src.monitoring import population_stability_index

def test_clean_schema_drops_exact_duplicates_and_maps_codes():
    df = pd.DataFrame({
        "id":[1,1], "education":[0,0], "marriage":[0,0],
        "default_next_month":[0,0], "age":[30,30]
    })
    out = clean_schema(df)
    assert len(out) == 1
    assert out.loc[0, "education"] == 4
    assert out.loc[0, "marriage"] == 3

def test_split_excludes_id_and_target():
    df = pd.DataFrame({"id":[1,2], "age":[30,40], "default_next_month":[0,1]})
    X, y = split_features_target(df)
    assert "id" not in X and "default_next_month" not in X
    assert y.tolist() == [0,1]

def test_psi_same_distribution_is_small():
    s = pd.Series(range(100))
    assert population_stability_index(s, s) < 1e-8
