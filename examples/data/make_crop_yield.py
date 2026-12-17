"""Regenerate crop_yield.csv -- a synthetic, non-cheminformatics example.

A generic tabular regression dataset (agronomy-flavored) with named numeric
features and ONE planted pairwise interaction, rainfall x fertilizer
(fertilizer only helps when there is enough water). It exists to show that the
bracket works on ANY feature matrix, not just molecular descriptors -- run it
through the `--features` path (no SMILES, no RDKit).

    python examples/data/make_crop_yield.py

Requires numpy + pandas only. Deterministic (fixed seed).
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(11)


def main():
    n = 600
    rain = RNG.uniform(300, 1200, n)          # mm/season
    temp = np.clip(RNG.normal(18, 5, n), 5, 32)     # deg C
    fert = RNG.uniform(0, 250, n)             # kg/ha
    soil = np.clip(RNG.normal(55, 18, n), 10, 95)   # quality index
    sun_hours = np.clip(RNG.normal(7, 1.5, n), 3, 11)     # hrs/day

    def z(v):
        return (v - v.mean()) / v.std()

    z_rain, z_temp, z_fert, z_soil, z_sun = z(rain), z(temp), z(fert), z(soil), z(sun_hours)
    additive = 0.80 * (
        0.9 * z_rain + 0.7 * z_soil + 0.5 * z_sun - 0.5 * (z_temp**2 - 1)
    )  # temp optimum
    interaction = (
        1.00 * np.tanh(1.4 * z_fert) * np.tanh(1.4 * z_rain)
    )  # planted rainfall x fertilizer
    noise = RNG.normal(0, 0.45, n)
    crop_yield = np.clip(6.5 + additive + interaction + noise, 1.5, 13.0)

    df = pd.DataFrame({
        "rainfall_mm": rain.round(1),
        "avg_temp_c": temp.round(2),
        "fertilizer_kg_ha": fert.round(1),
        "soil_quality": soil.round(1),
        "sunlight_hrs": sun_hours.round(2),
        "yield_t_ha": crop_yield.round(3),
    })
    df.to_csv("examples/data/crop_yield.csv", index=False)
    print(f"wrote examples/data/crop_yield.csv ({len(df)} rows, "
          f"{df.shape[1]-1} features)")


if __name__ == "__main__":
    # allow running from repo root or from examples/data/
    import os
    if os.path.basename(os.getcwd()) == "data":
        os.chdir("../..")
    main()
