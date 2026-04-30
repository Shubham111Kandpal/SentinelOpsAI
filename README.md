# SentinelOpsAI

**Real-time manufacturing anomaly detection platform built entirely on Snowflake.**

SentinelOpsAI monitors 12 industrial machines across 4 factory zones, ingesting telemetry from vibration, thermal, electrical, hydraulic, and spindle sensors. An Isolation Forest model scores 1,000 records per minute to detect anomalies in real time, with results surfaced through an interactive Streamlit dashboard.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SENTINEL_OPS_DB                              │
├──────────────────┬──────────────────┬───────────────────────────────┤
│  ASSET_TELEMETRY │  ANALYTICS_MART  │       DASHBOARD_OPS           │
│  ├ vibration     │  └ integrated    │  ├ anomaly_detection_results  │
│  ├ thermal       │    machine_state │  ├ batch_tracking             │
│  ├ electrical    │    (dynamic tbl) │  ├ run_anomaly_batch() proc   │
│  ├ spindle       │                  │  ├ anomaly_detection_task     │
│  └ hydraulic     ├──────────────────┤  └ 9 dashboard views          │
├──────────────────┤  FEATURE_STORE   ├───────────────────────────────┤
│  + 5 more schemas│  └ machine_      │       ML_REGISTRY             │
│    (quality,     │    features      │  └ sentinel_if_anomaly_       │
│     maintenance, │    (33 features) │    detector (IF, 200 trees)   │
│     logistics,   │                  │                               │
│     environment) │                  │                               │
└──────────────────┴──────────────────┴───────────────────────────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │  Streamlit in       │
                   │  Snowflake (SiS)    │
                   │  sentinel_dashboard │
                   └─────────────────────┘
```

## Dataset

| Schema | Tables | Description |
|--------|--------|-------------|
| `ASSET_TELEMETRY` | 5 | Vibration, thermal, electrical, spindle, hydraulic sensors (518K rows each, 1-min frequency) |
| `QUALITY_INSPECTION` | 3 | Laser measurements, vision system logs, SPC metrics |
| `MAINTENANCE_OPS` | 4 | Machine registry, work orders, spare parts, failure log |
| `FACTORY_LOGISTICS` | 4 | Conveyor telemetry, AGV status, inventory flow, production orders |
| `ENVIRONMENT_SAFETY` | 4 | Air quality, noise levels, energy consumption, safety incidents |
| `ANALYTICS_MART` | 1 | `INTEGRATED_MACHINE_STATE` — dynamic table joining all 5 telemetry streams |
| `FEATURE_STORE` | 1 | `MACHINE_FEATURES` — 33 engineered features (rolling stats, deltas, ratios) |
| `ML_REGISTRY` | 1 | Registered Isolation Forest model |
| `DASHBOARD_OPS` | 2 + task + proc + 9 views | Real-time scoring infrastructure |

**12 machines** across 6 types: CNC Mill, CNC Lathe, Hydraulic Press, Welding Robot, Surface Grinder, EDM Machine.

## ML Pipeline

### Feature Engineering (33 features)

- **Raw sensors**: RMS velocity, spindle temp, bearing temp, coolant pressure, current draw, power factor, harmonic distortion, energy, spindle RPM/load, tool wear, system pressure, oil temp, filter condition
- **Rolling aggregates** (30-min window): mean & std for RMS velocity, spindle temp, current draw, pressure
- **Deltas** (10-min lag): RMS velocity, temperature, current draw
- **Derived ratios**: amps-per-RPM, temperature differential, thermal-coolant ratio, composite health score
- **Temporal**: hour of day, day of week

### Model: Isolation Forest

| Parameter | Value |
|-----------|-------|
| Algorithm | `sklearn.ensemble.IsolationForest` |
| Estimators | 200 |
| Contamination | 5% |
| Training samples | 207,368 (80/20 split) |
| Features | 33 |
| Train anomaly rate | 5.00% |
| Test anomaly rate | 5.25% |
| Registered as | `SENTINEL_IF_ANOMALY_DETECTOR / V1` |
| Target platforms | WAREHOUSE, SNOWPARK_CONTAINER_SERVICES |

### Real-Time Scoring

A Snowflake **Task** runs every 1 minute, calling the `RUN_ANOMALY_BATCH()` stored procedure:

1. Selects the next 1,000 unscored records from `MACHINE_FEATURES`
2. Calls the registered model via `MODEL(...)!PREDICT()` for anomaly labels
3. Calls `MODEL(...)!SCORE_SAMPLES()` for anomaly scores
4. Inserts results into `ANOMALY_DETECTION_RESULTS`
5. Logs batch metrics to `BATCH_TRACKING`
6. Cycles back to the beginning once all 518K records are scored

## Dashboard (Streamlit in Snowflake)

The Streamlit app (`sentinel_dashboard.py`) provides 5 tabs with interactive Plotly charts:

| Tab | Visualizations |
|-----|---------------|
| **Time Series** | Dual-axis health score + anomaly rate timeline; scatter plots (health vs vibration, temp vs current) colored by anomaly status |
| **Machine Analysis** | Bar chart of anomaly counts per machine by criticality; horizontal anomaly rate ranking; grouped bar sensor comparison (anomaly vs normal) |
| **Heatmap & Distribution** | Zone × Machine Type anomaly rate heatmap; criticality donut chart; hourly stacked bar trend |
| **Anomaly Alerts** | Live alert feed with severity indicators, critical/high/other counters, machine details |
| **Batch Monitor** | Dual-axis batch anomalies + processing latency; anomaly rate trend per batch |

Top row: 6 KPI scorecards (records scored, anomalies, rate, batches, machines, avg health).

## Project Structure

```
SentinelOpsAI/
├── setup.sql                              # Database, schemas, table DDL
├── data_ingestion.sql                     # Synthetic data generation (30 days, 12 machines)
├── sentinel_anomaly_detection.ipynb       # ML pipeline: EDA → features → model training → registry
├── coco_deve.sql                          # Dashboard infrastructure: tables, proc, task, views, tile queries
├── sentinel_dashboard.py                  # Streamlit app (deployed to SiS)
├── environment.yml                        # Conda dependencies for notebook
├── sentinel_environment.yml               # Conda dependencies for Streamlit app (plotly, pandas)
├── git_integration.sql                    # Snowflake Git integration setup
└── README.md
```

## Quick Start

### Prerequisites

- Snowflake account with `ACCOUNTADMIN` role
- Warehouse (e.g., `COMPUTE_WH`)

### Setup

```sql
-- 1. Create database, schemas, and tables
-- Run setup.sql

-- 2. Generate synthetic telemetry data
-- Run data_ingestion.sql

-- 3. Train and register the model
-- Run sentinel_anomaly_detection.ipynb in Snowflake Notebooks

-- 4. Deploy real-time scoring + dashboard infrastructure
-- Run coco_deve.sql (creates task, proc, views)

-- 5. Launch the Streamlit dashboard
CREATE OR REPLACE STREAMLIT SENTINEL_OPS_DB.DASHBOARD_OPS.SENTINEL_ANOMALY_DASHBOARD
    ROOT_LOCATION = '@SENTINEL_OPS_DB.DASHBOARD_OPS.STREAMLIT_STAGE'
    MAIN_FILE = 'sentinel_dashboard.py'
    QUERY_WAREHOUSE = COMPUTE_WH;
```

### Managing the Scoring Task

```sql
-- Check status
SHOW TASKS IN SCHEMA SENTINEL_OPS_DB.DASHBOARD_OPS;

-- Pause
ALTER TASK SENTINEL_OPS_DB.DASHBOARD_OPS.ANOMALY_DETECTION_TASK SUSPEND;

-- Resume
ALTER TASK SENTINEL_OPS_DB.DASHBOARD_OPS.ANOMALY_DETECTION_TASK RESUME;

-- View execution history
SELECT * FROM TABLE(INFORMATION_SCHEMA.TASK_HISTORY(
    TASK_NAME => 'ANOMALY_DETECTION_TASK',
    SCHEDULED_TIME_RANGE_START => DATEADD('HOUR', -1, CURRENT_TIMESTAMP())
)) ORDER BY SCHEDULED_TIME DESC;
```

## Tech Stack

- **Snowflake**: Database, Dynamic Tables, Tasks, Stored Procedures, Model Registry
- **Snowpark ML**: Model training and registration (`snowflake-ml-python`)
- **Streamlit in Snowflake**: Interactive dashboard
- **Plotly**: Charts and visualizations
- **scikit-learn**: Isolation Forest algorithm

## License

MIT
