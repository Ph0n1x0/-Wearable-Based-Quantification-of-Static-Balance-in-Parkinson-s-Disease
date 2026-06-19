
import os 
import numpy as np
import pandas as pd
from ahrs.filters import Madgwick
from ahrs.common.orientation import q2euler
from ahrs.common.orientation import q2R
from cop import calculate_total_cop
from sklearn.decomposition import PCA  # necesario para calculate_total_cop
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import pingouin as pg
import re
import seaborn as sns




def preprocess_event_IMU(event_name, folder_path):
    balance_data = []
    skipped = []  

    for filename in os.listdir(folder_path):
        if filename.endswith("balance.parquet"):
            file_path = os.path.join(folder_path, filename)
            data = pd.read_parquet(file_path)
            data["Time"] = pd.to_numeric(data["Time"].astype(str).str.replace(" sec", "", regex=False), errors="coerce")
            data = data.set_index("Time")

            # extract sensor data
            sensor = "LowerBack"
            cop_cols = ["RCoP_X", "RCoP_Y", "LCoP_X", "LCoP_Y"]
            pressure_cols = ["L Foot Pressure", "R Foot Pressure"]
            walkway_cols = ["WalkwayFoot", "Walkway_X", "Walkway_Y", "WalkwayPressureLevel"]
            pressure_cell_cols = [f"LPressure{i}" for i in range(1, 17)] + \
                                  [f"RPressure{i}" for i in range(1, 17)]

            required_cols = [
                f"{sensor}_Acc_X", f"{sensor}_Acc_Y", f"{sensor}_Acc_Z",
                f"{sensor}_Gyr_X", f"{sensor}_Gyr_Y", f"{sensor}_Gyr_Z",
                *cop_cols,
                *pressure_cols,
                "GeneralEvent"
            ]

            # walkway 
            available_walkway = [c for c in walkway_cols + pressure_cell_cols if c in data.columns]
            use_walkway = all(c in data.columns for c in ["WalkwayFoot", "Walkway_X", "Walkway_Y"] + pressure_cell_cols)

            # check for missing required data
            missing = [col for col in required_cols if col not in data.columns]
            if missing:
                print(f"Skipping {filename} — columns missing: {missing}")
                skipped.append(filename)
                continue  

            data_sub = data[required_cols + available_walkway]

            # plane alignment
            acc = data_sub[[f"{sensor}_Acc_X", f"{sensor}_Acc_Y", f"{sensor}_Acc_Z"]].to_numpy(dtype=float)
            gyr = data_sub[[f"{sensor}_Gyr_X", f"{sensor}_Gyr_Y", f"{sensor}_Gyr_Z"]].to_numpy(dtype=float)
            madgwick = Madgwick(gyr=gyr, acc=acc, Dt=0.01)
            T_GL = q2R(madgwick.Q.copy())
            acc_global = (T_GL @ acc[..., np.newaxis]).squeeze(-1)
            acc_global_df = pd.DataFrame(acc_global, index=data_sub.index, columns=["Acc_X", "Acc_Y", "Acc_Z"])
            acc_global_df["GeneralEvent"] = data_sub["GeneralEvent"]

            # add raw CoP cols y pressure cols
            for col in cop_cols + pressure_cols + available_walkway:
                acc_global_df[col] = data_sub[col]

            #  CoP calculation
            if use_walkway:
                try:
                    acc_global_df = calculate_total_cop(acc_global_df)
                    acc_global_df = acc_global_df.rename(columns={
                        "CoP_Insoles_X": "CoP_X",
                        "CoP_Insoles_Y": "CoP_Y"
                    })
                except Exception as e:
                    print(f"  ⚠ Walkway CoP failed ({e}), falling back to weighted CoP")
                    use_walkway = False

            if not use_walkway:
                # replace zeros with NaN and interpolate
                acc_global_df[cop_cols] = acc_global_df[cop_cols].replace(0, np.nan)
                acc_global_df[cop_cols] = (acc_global_df[cop_cols]
                                           .interpolate(method='cubic')
                                           .ffill()
                                           .bfill())

                total_pressure = acc_global_df["L Foot Pressure"] + acc_global_df["R Foot Pressure"]
                total_pressure = total_pressure.replace(0, np.nan)

                acc_global_df["CoP_X"] = (
                    acc_global_df["RCoP_X"] * acc_global_df["R Foot Pressure"] +
                    acc_global_df["LCoP_X"] * acc_global_df["L Foot Pressure"]
                ) / total_pressure
                acc_global_df["CoP_Y"] = (
                    acc_global_df["RCoP_Y"] * acc_global_df["R Foot Pressure"] +
                    acc_global_df["LCoP_Y"] * acc_global_df["L Foot Pressure"]
                ) / total_pressure

            # interpolate remaining NaNs en CoP_X/Y
            acc_global_df[["CoP_X", "CoP_Y"]] = (
                acc_global_df[["CoP_X", "CoP_Y"]]
                .interpolate(method='cubic')
                .ffill()
                .bfill()
            )

            signal = acc_global_df[acc_global_df["GeneralEvent"] == event_name]
            signal.index = signal.index - signal.index.min()
            balance_data.append(signal)
            print(f"  Patient: {filename} - shape: {signal.shape} - time: {signal.index.min():.2f} to {signal.index.max():.2f}")

    # summary
    print(f"\n--- Preprocessing Summary ---")
    print(f"Processed: {len(balance_data)} | Skipped: {len(skipped)}")
    if skipped:
        print("Skipped Patients:")
        for s in skipped:
            print(f"  - {s}")

    return balance_data, skipped

def trim_signal(df, col, start_search, window_duration, threshold):

    time = df.index.values
    signal = df[col].values
    
    # start search
    mask_after_start = time >= start_search
    
    # just thresh
    mask_stable = (signal >= -threshold) & (signal <= threshold)
    
    # both conditions
    valid_indices = np.where(mask_after_start & mask_stable)[0]
    
    if len(valid_indices) == 0:
        print(f"No stable point found {start_search}s")
        return None
    
    start_idx = valid_indices[0]
    t_start = time[start_idx]
    t_end = t_start + window_duration
    
    # Extraer ventana y resetear índice a 0
    df_trimmed = df[(time >= t_start) & (time <= t_end)].copy()
    df_trimmed.index = df_trimmed.index - t_start  # tiempo relativo desde 0
    df_trimmed.index = df_trimmed.index.round(2)    # limpiar decimales flotantes
    
    return df_trimmed

def bland_altman_graph(df_feat_together, list_features):
    show_trend = True
    for feat in list_features:
        col_imu = feat + "_IMU"
        col_insole = feat + "_INSOLE"

        print("\n" + "="*80)
        print(f"Feature: {feat}")

        data = df_feat_together[[col_imu, col_insole]].dropna().copy()

        if len(data) < 3:
            print(f"Not enough valid data for {feat}")
            continue

        imu_values = data[col_imu]
        insole_values = data[col_insole]

        # 1. Correlations
        pearson = pg.corr(imu_values, insole_values, method="pearson")
        spearman = pg.corr(imu_values, insole_values, method="spearman")

        print("\nPearson correlation:")
        print(pearson)

        print("\nSpearman correlation:")
        print(spearman)

        # 2. Bland-Altman calculations
        differences = imu_values - insole_values
        means = (imu_values + insole_values) / 2

        mean_diff = differences.mean()
        std_diff = differences.std(ddof=1)

        loa_upper = mean_diff + 1.96 * std_diff
        loa_lower = mean_diff - 1.96 * std_diff

        print(f"\nBias: {mean_diff:.4f}")
        print(f"LoA: [{loa_lower:.4f}, {loa_upper:.4f}]")

        # 3. Proportional bias trend
        if show_trend:
            trend_slope, trend_intercept = np.polyfit(means, differences, 1)
            trend_stats = pg.corr(means, differences, method="pearson")
            trend_r = trend_stats["r"].iloc[0]
            trend_p = trend_stats["p_val"].iloc[0]

            print(f"Proportional bias trend slope: {trend_slope:.4f}")
            print(f"Trend p-value: {trend_p:.4f}")

        # 4. ICC
        icc_long = data.reset_index().melt(
            id_vars="patient_id",
            value_vars=[col_imu, col_insole],
            var_name="method",
            value_name="value"
        )

        icc = pg.intraclass_corr(
            data=icc_long,
            targets="patient_id",
            raters="method",
            ratings="value",
            nan_policy="omit"
        )

        print("\nICC:")
        print(
            icc[icc["Type"].isin(["ICC(A,1)", "ICC(C,1)"])]
            [["Type", "ICC", "CI95", "pval"]]
        )

        # 5. Bland-Altman plot
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.scatter(
            means,
            differences,
            alpha=0.7,
            s=50,
            label="Individual measurements"
        )

        # Bias line
        ax.axhline(
            mean_diff,
            color="blue",
            linestyle="-",
            linewidth=2,
            label=f"Bias = {mean_diff:.4f}"
        )

        # Limits of agreement
        ax.axhline(
            loa_upper,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Upper LoA = {loa_upper:.4f}"
        )

        ax.axhline(
            loa_lower,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Lower LoA = {loa_lower:.4f}"
        )

        # Perfect agreement line
        ax.axhline(
            0,
            color="black",
            linestyle=":",
            linewidth=1.5,
            alpha=0.7,
            label="Zero difference"
        )

        # Trend line
        if show_trend:
            x_trend = np.linspace(means.min(), means.max(), 100)
            y_trend = trend_intercept + trend_slope * x_trend

            ax.plot(
                x_trend,
                y_trend,
                color="purple",
                linewidth=2,
                label=f"Trend: slope = {trend_slope:.4f}, p = {trend_p:.4f}"
            )

        ax.set_xlabel(f"Mean of IMU and INSOLE - {feat}")
        ax.set_ylabel(f"Difference IMU - INSOLE - {feat}")
        ax.set_title(f"Bland-Altman Plot: {feat}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

def boxplots(df_control, df_PD, task):
    df = pd.concat([df_control, df_PD])

    features = [
    "path_length", "sway_area", "rms",
    "peak_freq", "total_power", "sample_entropy"
    ]
    severity_order = ["Control", "Mild", "Moderate", "Severe"]

    n = len(features)
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        ax = axes[i]

        # Boxplot base
        sns.boxplot(
            data=df,
            x="Severity",
            y=feat,
            hue="Severity",        
            legend=False,  
            order=severity_order,
            palette="Set2",
            width=0.5,
            linewidth=1.2,
            flierprops=dict(marker="o", markersize=3, alpha=0.4),
            ax=ax,
        )

        sns.stripplot(
            data=df,
            x="Severity",
            y=feat,
            hue="Severity",        
            legend=False,          
            order=severity_order,
            palette='dark:black',
            size=3,
            alpha=0.35,
            jitter=True,
            ax=ax,
        )

        ax.set_title(feat, fontsize=11)
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=9)

    #axes[-1].set_visible(False)

    plt.suptitle("Features and level of severity - " + task, fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()

def scatterplots(df_control, df_PD, task):
    df = pd.concat([df_control, df_PD])

    features = [
        "path_length", "sway_area", "rms",
        "peak_freq", "total_power", "sample_entropy"
    ]

    severity_order = ["Control", "Mild", "Moderate", "Severe"]

    palette = {
        "Control":  "#4CAF50",
        "Mild":     "#2196F3",
        "Moderate": "#F3A634",
        "Severe":   "#FC1100",
    }

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        ax = axes[i]

        for severity in severity_order:
            subset = df[df["Severity"] == severity]
            ax.scatter(
                subset["Total_Score"],
                subset[feat],
                label=severity,
                color=palette[severity],
                #alpha=0.55,
                s=35,
                edgecolors="white",
                linewidths=0.4,
            )

        ax.set_title(feat, fontsize=11)
        ax.set_xlabel("Total Score", fontsize=9)
        ax.set_ylabel(feat, fontsize=9)
        ax.tick_params(axis="both", labelsize=8)

    handles = [
        plt.Line2D(
            [0], [0],
            marker="o", color="w",
            markerfacecolor=palette[s],
            markersize=8,
            label=s
        )
        for s in severity_order
    ]
    fig.legend(
        handles=handles,
        title="Severity",
        loc="lower center",
        ncol=len(severity_order),
        fontsize=9,
        title_fontsize=10,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )

    plt.suptitle("Score vs Features by Severity — " + task, fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()

def boxplots_comparison_b_task(features_dataset, task_names, desire_feat):
    severity_order = ["Control", "Mild", "Moderate", "Severe"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()
    
    for i, ((df_ctrl, df_pd), task) in enumerate(zip(features_dataset, task_names)):
        df = pd.concat([df_ctrl, df_pd])
        ax = axes[i]

        sns.boxplot(
            data=df,
            x="Severity",
            y=desire_feat,          
            hue="Severity",
            legend=False,
            order=severity_order,
            palette="Set2",
            width=0.5,
            linewidth=1.2,
            flierprops=dict(marker="o", markersize=3, alpha=0.4),
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x="Severity",
            y=desire_feat,       
            hue="Severity",
            legend=False,
            order=severity_order,
            palette='dark:black',
            size=3,
            alpha=0.35,
            jitter=True,
            ax=ax,
        )

        ax.set_title(task, fontsize=11)  
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=9)

    plt.suptitle(f"Feature: {desire_feat}", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()

def add_severity(balance_df, severity_df):

    # extract index
    def extract_patient_id(raw: str) -> str:
        match = re.match(r"([a-zA-Z]+\d+)", raw)
        return match.group(1).upper() if match else raw.upper()

    
    severity_map = (
        severity_df[["Subject ID", "Severity"]]
        .drop_duplicates(subset="Subject ID")
        .set_index("Subject ID")["Severity"]
        .to_dict()
    )

    Total_score = (
        severity_df[["Subject ID", "Total_Score"]]
        .drop_duplicates(subset="Subject ID")
        .set_index("Subject ID")["Total_Score"]
        .to_dict()
    )

    # apply map
    balance_df = balance_df.copy()
    balance_df["Severity"] = (
        balance_df.index
        .map(extract_patient_id)
        .map(severity_map)
        .fillna("No info")
    )

    balance_df["Total_Score"] = (
        balance_df.index
        .map(extract_patient_id)
        .map(Total_score)
        .fillna("No info")
    )

    return balance_df