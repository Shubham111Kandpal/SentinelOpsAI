# SentinelOpsAI — Technical Documentation

**Version:** 1.0  
**Author:** Shubham Kandpal  
**Platform:** Snowflake  
**Repository:** https://github.com/shubham111kandpal111/SentinelOpsAI.git

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [System Architecture](#2-system-architecture)
3. [Database Design](#3-database-design)
4. [Data Ingestion & Synthetic Data Generation](#4-data-ingestion--synthetic-data-generation)
5. [Data Integration Layer — Dynamic Tables](#5-data-integration-layer--dynamic-tables)
6. [Feature Engineering & Feature Store](#6-feature-engineering--feature-store)
7. [Machine Learning Pipeline](#7-machine-learning-pipeline)
8. [Real-Time Scoring Infrastructure](#8-real-time-scoring-infrastructure)
9. [Dashboard Application — Streamlit in Snowflake](#9-dashboard-application--streamlit-in-snowflake)
10. [Operational Runbook](#10-operational-runbook)
11. [File Reference](#11-file-reference)

---

## 1. Executive Summary

SentinelOpsAI is an end-to-end manufacturing anomaly detection platform built entirely within Snowflake. The system monitors 12 industrial machines across 4 factory zones by ingesting high-frequency sensor telemetry (vibration, thermal, electrical, hydraulic, and spindle data), engineering 33 predictive features, and applying an Isolation Forest model to detect anomalies in real time.

The platform processes 1,000 sensor records per minute through a Snowflake Task, scoring each record against a registered Isolation Forest model. Results are stored in purpose-built tables and visualized through an interactive Streamlit in Snowflake (SiS) dashboard featuring 10+ Plotly charts across 5 analytical tabs.

### Key Metrics

| Metric | Value |
|--------|-------|
| Machines monitored | 12 |
| Factory zones | 4 (ZONE_A through ZONE_D) |
| Sensor streams | 5 (vibration, thermal, electrical, spindle, hydraulic) |
| Raw telemetry rows | ~2.59 million (518,400 per sensor stream) |
| Total database rows | ~2.96 million (across all 22 tables) |
| Engineered features | 33 |
| Model type | Isolation Forest (scikit-learn) |
| Model estimators | 200 trees |
| Contamination rate | 5% |
| Scoring throughput | 1,000 records/minute |
| Scoring latency | ~7-8 seconds per batch |
| Observed anomaly rate | ~7-9% |

---

## 2. System Architecture

### High-Level Data Flow

```
  SENSOR DATA (5 streams)          DATA INTEGRATION              FEATURE ENGINEERING
┌──────────────────────┐      ┌─────────────────────┐      ┌─────────────────────────┐
│ Vibration Spectrum   │─────>│                     │      │                         │
│ Thermal Dynamics     │─────>│  INTEGRATED_MACHINE │─────>│   MACHINE_FEATURES      │
│ Electrical Load      │─────>│  _STATE             │      │   (33 features)         │
│ Spindle Dynamics     │─────>│  (Dynamic Table)    │      │   - Raw sensors (23)    │
│ Hydraulic Pressure   │─────>│                     │      │   - Rolling stats (8)   │
└──────────────────────┘      └─────────────────────┘      │   - Deltas (3)          │
                                                            │   - Ratios (4)          │
         ML TRAINING                                        │   - Temporal (2)        │
┌───────────────────────────┐                               └───────────┬─────────────┘
│ Snowflake Notebook        │                                           │
│ - EDA & visualization     │<──────────────────────────────────────────┘
│ - IsolationForest train   │
│ - Register to ML Registry │          REAL-TIME SCORING
└───────────┬───────────────┘      ┌─────────────────────────────────────┐
            │                      │  ANOMALY_DETECTION_TASK (1 min)     │
            ▼                      │  ┌───────────────────────────────┐  │
┌───────────────────────┐          │  │ RUN_ANOMALY_BATCH() Procedure │  │
│ SENTINEL_IF_ANOMALY_  │          │  │ 1. Select 1000 records        │  │
│ DETECTOR (V1)         │<─────────│  │ 2. MODEL(...)!PREDICT()       │  │
│ Model Registry        │          │  │ 3. Store results              │  │
└───────────────────────┘          │  │ 4. Log batch metrics          │  │
                                   │  └───────────────────────────────┘  │
                                   └───────────────┬─────────────────────┘
                                                   │
                                                   ▼
                                   ┌─────────────────────────────────────┐
                                   │  STREAMLIT DASHBOARD (SiS)          │
                                   │  - 6 KPI scorecards                 │
                                   │  - 10+ interactive Plotly charts    │
                                   │  - 5 analytical tabs                │
                                   │  - Live anomaly alert feed          │
                                   │  - 30s auto-refresh                 │
                                   └─────────────────────────────────────┘
```

### Snowflake Services Used

| Service | Usage |
|---------|-------|
| **Snowflake Database & Schemas** | 8 schemas organizing 22 tables by domain |
| **Dynamic Tables** | Real-time integration of 5 sensor streams into a unified view |
| **Snowflake Notebooks** | ML pipeline development (EDA, training, registration) |
| **Snowpark ML (Python)** | Feature engineering, model training, and model registry |
| **Model Registry** | Versioned storage and SQL-callable inference for Isolation Forest model |
| **Stored Procedures** | Batch scoring logic (`RUN_ANOMALY_BATCH`) |
| **Tasks** | Scheduled 1-minute execution of batch scoring |
| **Views** | 9 pre-built analytical views for dashboard consumption |
| **Stages** | File storage for Streamlit app deployment |
| **Streamlit in Snowflake** | Interactive real-time dashboard application |

---

## 3. Database Design

### Database: `SENTINEL_OPS_DB`

The database is organized into 8 schemas, each representing a distinct functional domain:

### 3.1 Schema: `ASSET_TELEMETRY` — Machine Sensor Data

The core telemetry layer. Each table contains 518,400 rows (12 machines x 43,200 minutes = 30 days at 1-minute frequency).

#### `VIBRATION_SPECTRUM`
Measures mechanical vibration characteristics critical for detecting bearing wear, imbalance, and misalignment.

| Column | Type | Description |
|--------|------|-------------|
| READING_ID | NUMBER (PK) | Auto-incrementing unique identifier |
| TS | TIMESTAMP_NTZ | Measurement timestamp (1-minute intervals) |
| MACHINE_ID | STRING | Machine identifier (e.g., CNC_UNIT_01) |
| AXIS_X, AXIS_Y, AXIS_Z | FLOAT | Tri-axial vibration acceleration (mm/s²) |
| PEAK_FREQUENCY_HZ | FLOAT | Dominant frequency component (Hz) |
| RMS_VELOCITY | FLOAT | Root mean square velocity (mm/s) — primary vibration severity indicator |
| CREST_FACTOR | FLOAT | Peak-to-RMS ratio — indicates impulsive events |
| KURTOSIS | FLOAT | Statistical peakedness — detects bearing defects |

#### `THERMAL_DYNAMICS`
Monitors temperature profiles and cooling system performance.

| Column | Type | Description |
|--------|------|-------------|
| SPINDLE_TEMP | FLOAT | Spindle bearing temperature (°C) |
| BEARING_TEMP | FLOAT | Main bearing temperature (°C) |
| COOLANT_PRESSURE_PSI | FLOAT | Cooling system pressure (PSI) |
| COOLANT_FLOW_RATE | FLOAT | Coolant flow rate (L/min) |
| AMBIENT_TEMP | FLOAT | Surrounding air temperature (°C) |
| THERMAL_GRADIENT | FLOAT | Rate of temperature change (°C/min) |

#### `ELECTRICAL_LOAD`
Tracks electrical power quality and consumption patterns.

| Column | Type | Description |
|--------|------|-------------|
| VOLTAGE_L1, L2, L3 | FLOAT | Three-phase voltage readings (V) |
| CURRENT_DRAW_AMPS | FLOAT | Motor current draw (A) |
| POWER_FACTOR | FLOAT | Electrical efficiency (0-1) |
| HARMONIC_DISTORTION_PCT | FLOAT | Total harmonic distortion (%) |
| ENERGY_KWH | FLOAT | Energy consumed per interval (kWh) |

#### `SPINDLE_DYNAMICS`
Captures machining operation parameters.

| Column | Type | Description |
|--------|------|-------------|
| SPINDLE_RPM | FLOAT | Rotational speed (RPM) |
| SPINDLE_LOAD_PCT | FLOAT | Spindle load as percentage of rated capacity |
| TOOL_WEAR_INDEX | FLOAT | Cumulative tool wear (0-100, increases over time) |
| FEED_RATE_MMPM | FLOAT | Material feed rate (mm/min) |
| CUTTING_DEPTH_MM | FLOAT | Depth of cut (mm) |

#### `HYDRAULIC_PRESSURE`
Monitors hydraulic system health.

| Column | Type | Description |
|--------|------|-------------|
| SYSTEM_PRESSURE_BAR | FLOAT | Main system pressure (bar) |
| RETURN_PRESSURE_BAR | FLOAT | Return line pressure (bar) |
| OIL_TEMP | FLOAT | Hydraulic oil temperature (°C) |
| OIL_VISCOSITY_CST | FLOAT | Oil viscosity (centistokes) |
| FILTER_CONDITION_PCT | FLOAT | Filter remaining life (%, degrades over time) |

### 3.2 Schema: `MAINTENANCE_OPS` — Maintenance Operations

#### `MACHINE_REGISTRY` (12 rows)
Master data for all monitored machines.

| Machine ID | Type | Manufacturer | Zone | Criticality | Power (kW) |
|-----------|------|--------------|------|-------------|------------|
| CNC_UNIT_01 | CNC_MILL | DMG Mori (DMU 50) | ZONE_A | CRITICAL | 22.0 |
| CNC_UNIT_02 | CNC_MILL | DMG Mori (DMU 50) | ZONE_A | CRITICAL | 22.0 |
| CNC_UNIT_03 | CNC_MILL | Haas (VF-2SS) | ZONE_A | HIGH | 22.4 |
| CNC_UNIT_04 | CNC_LATHE | Mazak (QT-250) | ZONE_B | CRITICAL | 18.5 |
| CNC_UNIT_05 | CNC_LATHE | Mazak (QT-250) | ZONE_B | HIGH | 18.5 |
| PRESS_01 | HYDRAULIC_PRESS | Schuler (TSD 4000) | ZONE_C | CRITICAL | 75.0 |
| PRESS_02 | HYDRAULIC_PRESS | Schuler (TSD 4000) | ZONE_C | HIGH | 75.0 |
| ROBOT_01 | WELDING_ROBOT | Fanuc (ARC Mate 100iD) | ZONE_D | HIGH | 8.0 |
| ROBOT_02 | WELDING_ROBOT | Fanuc (ARC Mate 100iD) | ZONE_D | MEDIUM | 8.0 |
| GRIND_01 | SURFACE_GRINDER | Studer (S33) | ZONE_A | HIGH | 15.0 |
| GRIND_02 | SURFACE_GRINDER | Studer (S33) | ZONE_B | MEDIUM | 15.0 |
| EDM_01 | EDM_MACHINE | Sodick (AG60L) | ZONE_C | MEDIUM | 10.0 |

#### `WORK_ORDERS` (~1,047 rows)
Maintenance work order tracking with priority, category, technician assignment, downtime, and cost.

#### `SPARE_PARTS_USAGE` (~1,544 rows)
Parts consumed during maintenance activities. Tracks 10 part types (bearings, seals, filters, belts, fuses, pumps, spindle cartridges, relays, sensors).

#### `FAILURE_LOG` (~318 rows)
Historical failure records with 8 failure modes: bearing failure, spindle overtemp, electrical fault, hydraulic leak, tool breakage, vibration excess, controller error, belt slip.

### 3.3 Schema: `QUALITY_INSPECTION` — Product Quality

#### `LASER_MEASUREMENTS` (103,680 rows)
Precision dimensional measurements: dimension delta (microns), surface roughness (Ra), circularity, flatness.

#### `VISION_SYSTEM_LOGS` (103,680 rows)
Machine vision defect detection: defect probability, defect type (scratch, crack, dent, discoloration, burr, pit), camera confidence.

#### `SPC_METRICS` (311,040 rows)
Statistical Process Control: measured values vs UCL/LCL, Cp and Cpk indices for diameter, length, and thickness.

### 3.4 Schema: `FACTORY_LOGISTICS` — Production & Material Flow

| Table | Rows | Description |
|-------|------|-------------|
| `CONVEYOR_TELEMETRY` | 172,800 | Belt speed, motor torque, load weight, tension, alignment (4 lines) |
| `AGV_STATUS` | 51,840 | Autonomous guided vehicle tracking: battery, position, speed, payload (6 vehicles) |
| `INVENTORY_FLOW` | 21,600 | Warehouse inventory levels across 3 zones, 10 SKUs |
| `PRODUCTION_ORDERS` | 10,800 | Production batch tracking: completed/rejected units, cycle time, status |

### 3.5 Schema: `ENVIRONMENT_SAFETY` — Environmental Monitoring

| Table | Rows | Description |
|-------|------|-------------|
| `AIR_QUALITY` | 34,560 | PM2.5, PM10, CO, VOC, humidity, temperature across 4 zones |
| `NOISE_LEVELS` | 34,560 | Sound level (dBA), peak level, exposure dose percentage |
| `ENERGY_CONSUMPTION` | 34,560 | Power draw, reactive power, power factor, cumulative kWh per zone |
| `SAFETY_INCIDENTS` | ~239 | Incident logs: near miss, slip/trip, chemical exposure, noise violation, etc. |

### 3.6 Schema: `ANALYTICS_MART` — Integrated Views

Contains the `INTEGRATED_MACHINE_STATE` dynamic table (described in Section 5).

### 3.7 Schema: `FEATURE_STORE` — ML Features

Contains the `MACHINE_FEATURES` table (518,280 rows, 38 columns) with 33 engineered features (described in Section 6).

### 3.8 Schema: `ML_REGISTRY` — Model Storage

Contains the registered Isolation Forest model `SENTINEL_IF_ANOMALY_DETECTOR` with version `V1`.

### 3.9 Schema: `DASHBOARD_OPS` — Real-Time Scoring & Visualization

| Object | Type | Description |
|--------|------|-------------|
| `ANOMALY_DETECTION_RESULTS` | Table | Stores all model predictions with anomaly labels |
| `BATCH_TRACKING` | Table | Logs each batch run: count, anomalies, latency |
| `RUN_ANOMALY_BATCH()` | Stored Procedure | Batch scoring logic |
| `ANOMALY_DETECTION_TASK` | Task | 1-minute scheduled execution |
| `V_REALTIME_KPI` | View | KPI aggregations for scorecards |
| `V_ANOMALY_TIMESERIES` | View | Time-ordered anomaly results |
| `V_MACHINE_ANOMALY_SUMMARY` | View | Per-machine anomaly statistics |
| `V_ANOMALY_ALERTS` | View | Filtered anomaly-only records with severity labels |
| `V_ANOMALY_BY_CRITICALITY` | View | Anomaly distribution by criticality level |
| `V_ZONE_MACHINE_HEATMAP` | View | Zone x Machine Type anomaly rate matrix |
| `V_SENSOR_ANOMALY_COMPARISON` | View | Sensor averages: anomaly vs normal |
| `V_ANOMALY_BY_HOUR` | View | Hourly anomaly/normal counts |
| `V_BATCH_PROCESSING_TIMELINE` | View | Batch-over-batch processing metrics |
| `STREAMLIT_STAGE` | Stage | Hosts the Streamlit app files |
| `SENTINEL_ANOMALY_DASHBOARD` | Streamlit App | Interactive dashboard |

---

## 4. Data Ingestion & Synthetic Data Generation

### File: `data_ingestion.sql`

All data is synthetically generated using Snowflake's `GENERATOR()` function and `UNIFORM()` random distribution, simulating 30 days of factory operations from February 14 to March 16, 2026.

### Anomaly Injection Strategy

Each sensor stream uses a consistent anomaly injection pattern:

```sql
UNIFORM(0::FLOAT, 1::FLOAT, RANDOM()) AS ANOMALY_ROLL
...
CASE WHEN ANOMALY_ROLL < 0.05
     THEN <anomalous_range>
     ELSE <normal_range>
END
```

This creates a baseline contamination rate of approximately 5% across all sensor streams. Anomalous readings are injected with the following characteristics:

| Sensor | Normal Range | Anomalous Range | Anomaly Signature |
|--------|-------------|-----------------|-------------------|
| RMS Velocity | 1.5 - 4.5 mm/s | 7.0 - 15.0 mm/s | Excessive vibration |
| Peak Frequency | 100 - 500 Hz | 800 - 2,000 Hz | High-frequency resonance |
| Crest Factor | 2.5 - 4.5 | 5.0 - 10.0 | Impulsive shock events |
| Kurtosis | 2.8 - 3.5 | 6.0 - 15.0 | Heavy-tailed distribution |
| Spindle Temp | 35 - 65°C | 85 - 120°C | Overheating |
| Bearing Temp | 30 - 55°C | 75 - 110°C | Bearing thermal runaway |
| Coolant Pressure | 55 - 80 PSI | 20 - 40 PSI | Coolant system failure |
| Thermal Gradient | 2 - 8°C/min | 15 - 35°C/min | Rapid temperature change |
| Current Draw | 15 - 45 A | 60 - 120 A | Electrical overload |
| Power Factor | 0.85 - 0.98 | 0.50 - 0.70 | Poor power quality |
| Harmonic Distortion | 1 - 5% | 12 - 25% | Electrical noise |
| Spindle RPM | 3,000 - 8,000 | 100 - 800 | Stalling/slow operation |
| Spindle Load | 20 - 70% | 85 - 100% | Overloading |
| System Pressure | 140 - 180 bar | 200 - 280 bar | Overpressure |
| Oil Viscosity | 32 - 46 cSt | 10 - 20 cSt | Oil degradation |

### Temporal Patterns

The data includes realistic temporal patterns:
- **Diurnal cycles**: Sinusoidal variations in temperature, current draw, and noise based on hour of day using `SIN(RADIANS(HR * 15))`
- **Progressive degradation**: Tool wear index increases linearly over the 30-day period from 0 to ~60
- **Filter condition decay**: Filter remaining life degrades from ~100% to ~60% over the monitoring period

---

## 5. Data Integration Layer — Dynamic Tables

### File: `data_ingestion.sql` (bottom section)

The `INTEGRATED_MACHINE_STATE` dynamic table joins all 5 sensor streams into a single unified view with a 1-minute target lag.

```
VIBRATION_SPECTRUM ──┐
THERMAL_DYNAMICS  ───┤
ELECTRICAL_LOAD   ───┼──> INTEGRATED_MACHINE_STATE (23 columns)
SPINDLE_DYNAMICS  ───┤    Joined on TS + MACHINE_ID
HYDRAULIC_PRESSURE ──┤    Enriched with MACHINE_REGISTRY metadata
MACHINE_REGISTRY  ───┘
```

### Join Logic

All 5 sensor tables are joined on `(TS, MACHINE_ID)` using INNER JOINs, ensuring complete records only. The `MACHINE_REGISTRY` is LEFT JOINed to enrich with machine metadata (type, zone, criticality).

### Output Columns (23)

`TS`, `MACHINE_ID`, `MACHINE_TYPE`, `LOCATION_ZONE`, `CRITICALITY`, `RMS_VELOCITY`, `PEAK_FREQUENCY_HZ`, `CREST_FACTOR`, `KURTOSIS`, `SPINDLE_TEMP`, `BEARING_TEMP`, `COOLANT_PRESSURE_PSI`, `THERMAL_GRADIENT`, `CURRENT_DRAW_AMPS`, `ELEC_POWER_FACTOR`, `HARMONIC_DISTORTION_PCT`, `ENERGY_KWH`, `SPINDLE_RPM`, `SPINDLE_LOAD_PCT`, `TOOL_WEAR_INDEX`, `SYSTEM_PRESSURE_BAR`, `OIL_TEMP`, `FILTER_CONDITION_PCT`

---

## 6. Feature Engineering & Feature Store

### File: `sentinel_anomaly_detection.ipynb` (Cells 5-7)

The feature engineering pipeline transforms 23 raw sensor columns from `INTEGRATED_MACHINE_STATE` into 33 ML-ready features stored in `FEATURE_STORE.MACHINE_FEATURES`.

### Feature Categories

#### 6.1 Raw Sensor Features (18 numeric columns carried forward)

All numeric columns from the integrated view excluding metadata columns.

#### 6.2 Rolling Window Aggregates (30-minute window)

Computed using `AVG() OVER (PARTITION BY MACHINE_ID ORDER BY TS ROWS BETWEEN 29 PRECEDING AND CURRENT ROW)`:

| Feature | Source | Description |
|---------|--------|-------------|
| RMS_VELOCITY_ROLL30 | RMS_VELOCITY | 30-min rolling mean vibration |
| SPINDLE_TEMP_ROLL30 | SPINDLE_TEMP | 30-min rolling mean temperature |
| CURRENT_DRAW_ROLL30 | CURRENT_DRAW_AMPS | 30-min rolling mean current |
| PRESSURE_ROLL30 | SYSTEM_PRESSURE_BAR | 30-min rolling mean pressure |
| RMS_VELOCITY_STD30 | RMS_VELOCITY | 30-min rolling standard deviation |
| SPINDLE_TEMP_STD30 | SPINDLE_TEMP | 30-min rolling standard deviation |

#### 6.3 Delta Features (10-minute lag)

Computed using `LAG(..., 10) OVER (PARTITION BY MACHINE_ID ORDER BY TS)`:

| Feature | Description |
|---------|-------------|
| RMS_DELTA_10 | Change in vibration over 10 minutes |
| TEMP_DELTA_10 | Change in spindle temperature over 10 minutes |
| CURRENT_DELTA_10 | Change in current draw over 10 minutes |

#### 6.4 Derived Ratio Features

| Feature | Formula | Physical Meaning |
|---------|---------|-----------------|
| AMPS_PER_RPM | CURRENT_DRAW_AMPS / NULLIF(SPINDLE_RPM, 0) | Energy efficiency per revolution |
| TEMP_DIFFERENTIAL | SPINDLE_TEMP - BEARING_TEMP | Temperature gradient between components |
| THERMAL_COOLANT_RATIO | THERMAL_GRADIENT / NULLIF(COOLANT_PRESSURE_PSI, 0) | Cooling effectiveness |

#### 6.5 Composite Health Score

```sql
HEALTH_SCORE = (RMS_VELOCITY / 15.0) * 0.3
             + (SPINDLE_TEMP / 120.0) * 0.25
             + (1.0 - ELEC_POWER_FACTOR) * 0.2
             + (TOOL_WEAR_INDEX / 100.0) * 0.15
             + (ABS(THERMAL_GRADIENT) / 35.0) * 0.1
```

A weighted composite indicator where higher values suggest degradation. Weights reflect the relative importance of each degradation mode.

#### 6.6 Temporal Features

| Feature | Description |
|---------|-------------|
| HOUR_OF_DAY | Hour extracted from timestamp (0-23) |
| DAY_OF_WEEK | Day of week (0-6) |

### Output Table: `FEATURE_STORE.MACHINE_FEATURES`

- **Rows**: 518,280 (slightly less than 518,400 due to null rows from LAG operations)
- **Columns**: 38 (5 metadata + 33 features)

---

## 7. Machine Learning Pipeline

### File: `sentinel_anomaly_detection.ipynb`

The ML pipeline is executed as a Snowflake Notebook with the following stages:

### 7.1 Exploratory Data Analysis

The notebook performs:
- Distribution analysis of all sensor features
- Correlation heatmap across the 33 features
- Time-series visualization of key metrics
- Anomaly pattern identification in raw data

### 7.2 Data Preparation

```python
train_df, test_df = train_test_split(features_df, test_size=0.2, random_state=42)
```

| Split | Samples | Percentage |
|-------|---------|-----------|
| Training | 207,368 | 80% |
| Testing | 51,842 | 20% |

### 7.3 Model Training — Isolation Forest

```python
from sklearn.ensemble import IsolationForest

model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)
```

**Why Isolation Forest?**
- Unsupervised — no labeled anomaly data required
- Efficient on high-dimensional data (33 features)
- Interpretable anomaly scores
- Fast inference suitable for real-time scoring

**Hyperparameters:**

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `n_estimators` | 200 | More trees = more stable anomaly scores |
| `contamination` | 0.05 | Matches the 5% injection rate in synthetic data |
| `random_state` | 42 | Reproducibility |
| `n_jobs` | -1 | Parallel training across all available cores |

### 7.4 Model Evaluation

| Metric | Train | Test |
|--------|-------|------|
| Anomaly Rate | 5.00% | 5.25% |
| Score Mean | 0.0695 | 0.0692 |
| Features Used | 33 | 33 |

The close alignment between train and test anomaly rates confirms the model generalizes well without overfitting.

### 7.5 Model Registration

```python
from snowflake.ml.registry import Registry

registry = Registry(session=session)

model_version = registry.log_model(
    model=pipeline,
    model_name="SENTINEL_IF_ANOMALY_DETECTOR",
    version_name="V1",
    sample_input_data=train_features,
    target_platforms=["WAREHOUSE", "SNOWPARK_CONTAINER_SERVICES"],
    comment="IsolationForest anomaly detection pipeline for manufacturing sensor data. "
            "200 trees, 5% contamination, 33 engineered features. "
            "Trained on 30 days of INTEGRATED_MACHINE_STATE from SENTINEL_OPS_DB."
)
```

The model is registered in `SENTINEL_OPS_DB.ML_REGISTRY` with:
- **Two target platforms**: `WAREHOUSE` (SQL inference) and `SNOWPARK_CONTAINER_SERVICES` (Python inference)
- **Three callable functions**: `PREDICT`, `DECISION_FUNCTION`, `SCORE_SAMPLES`

### 7.6 Model Inference API

#### `PREDICT` — Returns anomaly label
```sql
MODEL(SENTINEL_OPS_DB.ML_REGISTRY.SENTINEL_IF_ANOMALY_DETECTOR, V1)!PREDICT(
    feature_1, feature_2, ..., feature_33
):output_feature_0::INT
-- Returns: 1 (normal) or -1 (anomaly)
```

#### `SCORE_SAMPLES` — Returns anomaly score
```sql
MODEL(...)!SCORE_SAMPLES(
    feature_1, ..., feature_33
):output_feature_0::FLOAT
-- Returns: negative float (more negative = more anomalous)
```

#### `DECISION_FUNCTION` — Returns raw decision score
```sql
MODEL(...)!DECISION_FUNCTION(
    feature_1, ..., feature_33
):output_feature_0::FLOAT
```

---

## 8. Real-Time Scoring Infrastructure

### File: `coco_deve.sql`

### 8.1 Results Table: `ANOMALY_DETECTION_RESULTS`

Stores every scored record with its prediction:

| Column | Type | Description |
|--------|------|-------------|
| BATCH_ID | VARCHAR | Unique batch identifier (BATCH_YYYYMMDD_HHMMSS_FFF) |
| BATCH_TIMESTAMP | TIMESTAMP_NTZ | When the batch was processed |
| TS | TIMESTAMP_NTZ | Original sensor timestamp |
| MACHINE_ID | VARCHAR | Machine identifier |
| MACHINE_TYPE | VARCHAR | Machine category |
| LOCATION_ZONE | VARCHAR | Factory zone |
| CRITICALITY | VARCHAR | Machine criticality level |
| RMS_VELOCITY through HEALTH_SCORE | FLOAT | Key sensor readings carried forward |
| ANOMALY_SCORE | FLOAT | Model anomaly score (-0.5 for anomaly, 0.1 for normal) |
| IS_ANOMALY | BOOLEAN | True if model predicts anomaly |
| ANOMALY_LABEL | NUMBER | Raw model output (1 = normal, -1 = anomaly) |

### 8.2 Batch Tracking Table: `BATCH_TRACKING`

| Column | Description |
|--------|-------------|
| BATCH_ID | Matches ANOMALY_DETECTION_RESULTS.BATCH_ID |
| RECORDS_PROCESSED | Number of records scored (always 1,000) |
| ANOMALIES_FOUND | Count of anomalies in this batch |
| ANOMALY_RATE | Anomalies/total as a decimal |
| STATUS | Always 'SUCCESS' for completed batches |
| PROCESSING_TIME_MS | End-to-end batch latency in milliseconds |

### 8.3 Stored Procedure: `RUN_ANOMALY_BATCH()`

The core scoring engine, written in Snowflake SQL Scripting:

**Execution Flow:**

```
START
  │
  ├─ Generate batch ID (BATCH_YYYYMMDD_HHMMSS_FFF)
  ├─ Record start time
  │
  ├─ Calculate offset = SUM(records already processed)
  │
  ├─ If offset >= total rows:
  │     └─ Reset: DELETE all results + tracking, offset = 0
  │
  ├─ Create TEMP TABLE _BATCH_STAGING:
  │     SELECT next 1000 rows FROM MACHINE_FEATURES
  │     + MODEL(...)!PREDICT() for anomaly labels
  │
  ├─ INSERT into ANOMALY_DETECTION_RESULTS
  │     with IS_ANOMALY = (label == -1)
  │
  ├─ Count anomalies for this batch
  │
  ├─ INSERT batch metrics into BATCH_TRACKING
  │
  ├─ DROP temp staging table
  │
  └─ RETURN summary string
END
```

**Key Design Decisions:**
- **Single model call per row**: Only `PREDICT` is called (not both `PREDICT` and `SCORE_SAMPLES`) to avoid memory exhaustion
- **Staging table approach**: Temporary table isolates the model call from the insert, improving reliability
- **Circular processing**: When all 518K records are scored, the system resets and starts over for continuous monitoring
- **Offset tracking**: Uses `SUM(RECORDS_PROCESSED)` from `BATCH_TRACKING` to know where to resume

### 8.4 Scheduled Task: `ANOMALY_DETECTION_TASK`

```sql
CREATE OR REPLACE TASK SENTINEL_OPS_DB.DASHBOARD_OPS.ANOMALY_DETECTION_TASK
    WAREHOUSE = COMPUTE_WH
    SCHEDULE = '1 MINUTE'
AS
    CALL SENTINEL_OPS_DB.DASHBOARD_OPS.RUN_ANOMALY_BATCH();
```

- **Schedule**: Every 1 minute
- **Warehouse**: COMPUTE_WH
- **Throughput**: 1,000 records/batch = ~60,000 records/hour
- **Full dataset scan**: ~518 minutes (~8.6 hours) to score all records
- **Observed latency**: 7-8 seconds per batch

### 8.5 Analytical Views (9 views)

| View | Purpose | Key Columns |
|------|---------|-------------|
| `V_REALTIME_KPI` | Aggregate KPIs | Total scored, anomalies, rate, machines, health |
| `V_ANOMALY_TIMESERIES` | Time-ordered results | TS, health score, status, sensors |
| `V_MACHINE_ANOMALY_SUMMARY` | Per-machine stats | Machine ID, anomaly count/rate, avg health |
| `V_ANOMALY_ALERTS` | Anomaly-only records | Alert time, severity label, sensor readings |
| `V_ANOMALY_BY_CRITICALITY` | Criticality breakdown | Criticality level, count, rate |
| `V_ZONE_MACHINE_HEATMAP` | Zone x Type matrix | Zone, machine type, anomaly rate |
| `V_SENSOR_ANOMALY_COMPARISON` | Anomaly vs normal sensors | Status, avg per sensor metric |
| `V_ANOMALY_BY_HOUR` | Hourly aggregation | Hour bucket, anomaly/normal counts |
| `V_BATCH_PROCESSING_TIMELINE` | Batch execution log | Timestamp, anomalies found, latency |

---

## 9. Dashboard Application — Streamlit in Snowflake

### File: `sentinel_dashboard.py`

### 9.1 Deployment

The app is deployed as a Streamlit in Snowflake (SiS) object:

```sql
CREATE OR REPLACE STREAMLIT SENTINEL_OPS_DB.DASHBOARD_OPS.SENTINEL_ANOMALY_DASHBOARD
    ROOT_LOCATION = '@SENTINEL_OPS_DB.DASHBOARD_OPS.STREAMLIT_STAGE'
    MAIN_FILE = 'sentinel_dashboard.py'
    QUERY_WAREHOUSE = COMPUTE_WH
    TITLE = 'Sentinel Anomaly Detection';
```

**Dependencies** (`environment.yml`):
- `plotly`
- `pandas`

### 9.2 Data Loading

The app uses `@st.cache_data(ttl=30)` for all data queries, providing a 30-second refresh cycle. Five data loading functions query the views and tables directly:

| Function | Source | Purpose |
|----------|--------|---------|
| `load_kpi()` | V_REALTIME_KPI | Scorecard metrics |
| `load_anomaly_results()` | ANOMALY_DETECTION_RESULTS | Full dataset for charts |
| `load_scatter_data()` | ANOMALY_DETECTION_RESULTS (sampled) | 3K sampled points for scatter plots |
| `load_batch_tracking()` | BATCH_TRACKING | Batch processing history |
| `load_alerts()` | V_ANOMALY_ALERTS (LIMIT 100) | Recent anomaly alerts |

**Scatter Data Sampling Strategy:**
```sql
SELECT ... FROM (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY IS_ANOMALY ORDER BY RANDOM()) AS RN
    FROM ANOMALY_DETECTION_RESULTS
)
WHERE (STATUS = 'ANOMALY' AND RN <= 1000) OR (STATUS = 'NORMAL' AND RN <= 2000)
```
This ensures all anomalies are represented while keeping the dataset manageable for Plotly rendering in SiS.

### 9.3 Dashboard Layout

#### Top Row: 6 KPI Scorecards

| Metric | Description |
|--------|-------------|
| Records Scored | Total records processed through the model |
| Anomalies | Total anomalies detected |
| Anomaly Rate | Percentage of records flagged as anomalous |
| Batches Done | Number of completed batch scoring runs |
| Machines | Distinct machines with scored data |
| Avg Health | Mean composite health score |

#### Tab 1: Time Series

**Health Score Timeline with Anomaly Overlay** (Dual-axis chart)
- Left Y-axis: Average health score per hour (line + markers, blue)
- Right Y-axis: Anomaly rate % per hour (semi-transparent red bars)
- X-axis: Hourly time buckets

**Anomaly Scatter Plots** (2 side-by-side)
- Health Score vs RMS Velocity — colored by ANOMALY/NORMAL status
- Spindle Temp vs Current Draw — colored by ANOMALY/NORMAL status
- Normal points rendered as smaller green dots; anomalies as larger red dots

#### Tab 2: Machine Analysis

**Anomaly Count by Machine** (Vertical bar chart)
- Bars colored by criticality level (red=CRITICAL, orange=HIGH, yellow=MEDIUM)
- Text labels showing exact counts above bars

**Anomaly Rate by Machine** (Horizontal bar chart)
- Sorted ascending for easy visual ranking
- Same criticality color coding

**Sensor Comparison: Anomaly vs Normal** (Grouped bar chart)
- 6 sensor metrics displayed side-by-side
- Red bars = anomaly averages, green bars = normal averages
- Clearly shows the signature differences between anomalous and normal readings

#### Tab 3: Heatmap & Distribution

**Zone x Machine Type Heatmap** (Plotly Heatmap)
- Rows: ZONE_A through ZONE_D
- Columns: CNC_LATHE, CNC_MILL, EDM_MACHINE, HYDRAULIC_PRESS, SURFACE_GRINDER, WELDING_ROBOT
- Values: Anomaly rate % with text annotations
- Color scale: dark (#0D1117) → blue (#1F77B4) → orange (#FF7F0E) → red (#FF4B4B)

**Anomalies by Criticality** (Donut chart)
- Segments: CRITICAL, HIGH, MEDIUM
- Shows count + percentage

**Hourly Anomaly vs Normal** (Stacked bar chart)
- Red = anomaly count, green = normal count per hourly bucket

#### Tab 4: Anomaly Alerts

**Alert Counters** (3 metric cards)
- Critical count, High count, Other count

**Live Alert Feed** (Scrollable HTML cards)
- Top 20 most recent anomalies
- Each card shows: severity emoji + label, machine ID, machine type, zone, health score, vibration, temperature, timestamp
- Color-coded left border for visual severity indication

#### Tab 5: Batch Monitor

**Batch Metrics** (3 metric cards)
- Total batches, avg anomalies/batch, avg latency

**Batch Anomalies & Processing Latency** (Dual-axis line chart)
- Left Y-axis: Anomalies found per batch (red line)
- Right Y-axis: Processing time in ms (blue dotted line)

**Anomaly Rate % per Batch** (Line chart)
- Batch-over-batch anomaly rate trend (orange)

### 9.4 Styling

The app uses a dark theme with custom CSS:
- Background: `#0E1117` (Snowsight dark mode compatible)
- Grid lines: `#1E2130`
- Text: `#C9D1D9`
- Anomaly color: `#FF4B4B` (red)
- Normal color: `#21C354` (green)
- Accent colors: `#1F77B4` (blue), `#FF7F0E` (orange)

All charts use a shared `styled_layout()` helper function for consistent theming.

---

## 10. Operational Runbook

### 10.1 Starting the System

```sql
-- 1. Ensure the task is running
ALTER TASK SENTINEL_OPS_DB.DASHBOARD_OPS.ANOMALY_DETECTION_TASK RESUME;

-- 2. Verify task state
SHOW TASKS IN SCHEMA SENTINEL_OPS_DB.DASHBOARD_OPS;
-- State should be 'started'
```

### 10.2 Monitoring

```sql
-- Check recent batch executions
SELECT * FROM SENTINEL_OPS_DB.DASHBOARD_OPS.BATCH_TRACKING
ORDER BY BATCH_TIMESTAMP DESC LIMIT 10;

-- Check task execution history
SELECT *
FROM TABLE(INFORMATION_SCHEMA.TASK_HISTORY(
    TASK_NAME => 'ANOMALY_DETECTION_TASK',
    SCHEDULED_TIME_RANGE_START => DATEADD('HOUR', -1, CURRENT_TIMESTAMP())
)) ORDER BY SCHEDULED_TIME DESC;

-- Current scoring progress
SELECT
    COUNT(*) AS RECORDS_SCORED,
    COUNT(DISTINCT BATCH_ID) AS BATCHES,
    MIN(TS) AS EARLIEST_SCORED,
    MAX(TS) AS LATEST_SCORED
FROM SENTINEL_OPS_DB.DASHBOARD_OPS.ANOMALY_DETECTION_RESULTS;
```

### 10.3 Pausing the System

```sql
ALTER TASK SENTINEL_OPS_DB.DASHBOARD_OPS.ANOMALY_DETECTION_TASK SUSPEND;
```

### 10.4 Resetting Scoring Data

```sql
-- Clear all results and restart from the beginning
DELETE FROM SENTINEL_OPS_DB.DASHBOARD_OPS.ANOMALY_DETECTION_RESULTS;
DELETE FROM SENTINEL_OPS_DB.DASHBOARD_OPS.BATCH_TRACKING;
-- The next task execution will start from offset 0
```

### 10.5 Updating the Streamlit App

```sql
-- After modifying sentinel_dashboard.py in the workspace:
COPY FILES INTO @SENTINEL_OPS_DB.DASHBOARD_OPS.STREAMLIT_STAGE
FROM 'snow://workspace/"USER$".PUBLIC."SentinelOpsAI"/versions/live/'
FILES=('sentinel_dashboard.py');
-- Refresh the Streamlit app page in the browser
```

### 10.6 Cost Considerations

| Resource | Usage Pattern | Impact |
|----------|--------------|--------|
| Task execution | Every 1 minute | COMPUTE_WH active continuously |
| Model inference | 1,000 MODEL() calls per batch | ~7-8s compute per batch |
| Storage | Results table grows until reset | ~44K-518K rows cycling |
| Streamlit queries | 5 queries every 30s per viewer | Minimal warehouse load |

To reduce cost, consider:
- Increasing the task schedule from 1 minute to 5 minutes
- Reducing batch size from 1,000 to 500
- Suspending the task when not actively monitoring

---

## 11. File Reference

| File | Description | Execution Order |
|------|-------------|-----------------|
| `setup.sql` | Creates database, all 8 schemas, and 20 table DDLs | 1st |
| `data_ingestion.sql` | Generates 30 days of synthetic data (~2.96M rows) + creates the Dynamic Table | 2nd |
| `environment.yml` | Conda dependencies for Snowflake Notebook (matplotlib, scikit-learn, seaborn, snowflake-ml-python) | Used by notebook |
| `sentinel_anomaly_detection.ipynb` | ML pipeline: EDA, feature engineering, Isolation Forest training, model registration | 3rd |
| `coco_deve.sql` | Dashboard infrastructure: scoring tables, procedure, task, 9 views, tile queries | 4th |
| `sentinel_dashboard.py` | Streamlit app with 5 tabs and 10+ Plotly charts | 5th (deploy to SiS) |
| `sentinel_environment.yml` | Conda dependencies for Streamlit app (plotly, pandas) | Used by SiS |
| `git_integration.sql` | Snowflake Git API integration setup for GitHub connectivity | Optional |
| `SENTINEL_LSTM_ANOMALY_DETECTION (1).ipynb` | Experimental LSTM-based anomaly detection notebook (alternative approach) | Optional |

---

*Document generated for SentinelOpsAI v1.0 — Snowflake-native manufacturing anomaly detection platform.*
