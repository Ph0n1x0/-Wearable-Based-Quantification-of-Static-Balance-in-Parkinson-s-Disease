import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def calculate_total_cop(
    df: pd.DataFrame,
    walkway_sensor_size: float = 0.0127,
) -> pd.DataFrame:
    """
    Calculate the total center of pressure (CoP) from raw insole data,
    transformed into the walkway coordinate system.

    Parameters
    ----------
    df : pd.DataFrame
        Raw data containing both walkway and insole columns:
        WalkwayFoot, Walkway_X, Walkway_Y, LCoP_X, LCoP_Y, RCoP_X, RCoP_Y,
        LPressure1..16, RPressure1..16, GeneralEvent.
    walkway_sensor_size : float
        Size of one walkway sensor cell in meters (default 0.0127 m).

    Returns
    -------
    pd.DataFrame
        Copy of input with added columns:
        LCoP_Insoles_X/Y, RCoP_Insoles_X/Y (per-foot CoP in walkway coords),
        CoP_Insoles_X/Y (pressure-weighted total CoP).
    """
    df = df[df["GeneralEvent"] != "unlabeled"].copy()
    df = df.dropna(subset=["WalkwayFoot"])

    # --- Step 1: PCA-based transformation parameters per foot ---
    for side in ["L", "R"]:
        results = [_run_pca(row, side, walkway_sensor_size) for _, row in df.iterrows()]
        df[f"{side}ThetaPCA"] = [r[0] for r in results]
        df[f"{side}OriginInsolesSystem_X"] = [r[1] for r in results]
        df[f"{side}OriginInsolesSystem_Y"] = [r[2] for r in results]
        df[f"{side}SpreadPC1"] = [r[3] for r in results]

    df["foot_size"] = df[["LSpreadPC1", "RSpreadPC1"]].max(axis=1)

    # --- Step 2: Transform insole CoP into walkway coordinates ---
    for side in ["L", "R"]:
        results = [_transform_cop(row, side) for _, row in df.iterrows()]
        df[f"{side}CoP_Insoles_X"] = [r[0] for r in results]
        df[f"{side}CoP_Insoles_Y"] = [r[1] for r in results]

    # --- Step 3: Pressure-weighted combination of left + right ---
    l_pressure = df[[f"LPressure{i}" for i in range(1, 17)]].sum(axis=1)
    r_pressure = df[[f"RPressure{i}" for i in range(1, 17)]].sum(axis=1)
    total_pressure = l_pressure.fillna(0) + r_pressure.fillna(0)

    df["CoP_Insoles_X"] = (
        df["LCoP_Insoles_X"].fillna(0) * l_pressure.fillna(0)
        + df["RCoP_Insoles_X"].fillna(0) * r_pressure.fillna(0)
    ) / total_pressure

    df["CoP_Insoles_Y"] = (
        df["LCoP_Insoles_Y"].fillna(0) * l_pressure.fillna(0)
        + df["RCoP_Insoles_Y"].fillna(0) * r_pressure.fillna(0)
    ) / total_pressure

    # Clean up intermediate columns
    df = df.drop(columns=[
        "LThetaPCA", "RThetaPCA",
        "LOriginInsolesSystem_X", "LOriginInsolesSystem_Y",
        "ROriginInsolesSystem_X", "ROriginInsolesSystem_Y",
        "LSpreadPC1", "RSpreadPC1",
        "foot_size",
    ])

    return df


def _run_pca(row, side: str, walkway_sensor_size: float) -> tuple:
    """Extract PCA transformation parameters from walkway sensor positions."""
    if pd.isna(row["WalkwayFoot"]):
        return np.nan, np.nan, np.nan, np.nan

    foot_labels = np.array(row["WalkwayFoot"].split("|"))
    indices = np.where(foot_labels == side)[0]
    if len(indices) < 2:
        return np.nan, np.nan, np.nan, np.nan

    x = np.array(row["Walkway_X"].split("|"))[indices].astype(float) * walkway_sensor_size
    y = np.array(row["Walkway_Y"].split("|"))[indices].astype(float) * walkway_sensor_size

    try:
        pca = PCA(n_components=2)
        pca.fit(np.column_stack((x, y)))
        transformed = pca.transform(np.column_stack((x, y)))
        theta = np.arctan2(pca.components_[0][1], pca.components_[0][0])
        spread = transformed[:, 0].max() - transformed[:, 0].min()
        return theta, pca.mean_[0], pca.mean_[1], spread
    except Exception:
        return np.nan, np.nan, np.nan, np.nan


def _transform_cop(row, side: str) -> tuple:
    """Transform a single insole CoP reading into walkway coordinates."""
    theta = row[f"{side}ThetaPCA"]
    x_origin = row[f"{side}OriginInsolesSystem_X"]
    y_origin = row[f"{side}OriginInsolesSystem_Y"]
    foot_size = row["foot_size"]

    if np.isnan(theta):
        return np.nan, np.nan

    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])

    point = np.array([row[f"{side}CoP_X"], row[f"{side}CoP_Y"]])

    # Flip y-axis for the left foot (insole vs walkway convention)
    if side == "L":
        point[1] = -point[1]

    rotated = rotation @ point
    scaled = rotated * foot_size
    cop = np.array([x_origin, y_origin]) + scaled

    return cop[0], cop[1]
