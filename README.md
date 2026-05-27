# Comprehensive Technical Documentation & Data Dictionary
## Use Case WH-001: Warehouse Space Utilization Forecasting
### King Abdulaziz International Airport (JED) – Jeddah Air Cargo Terminal

---

## 1. Executive Project Overview
In a high-throughput hub like the Jeddah (JED) Air Cargo Terminal, warehouse space is highly dynamic and constrained. Over-allocating space leads to empty racks and lost revenue, while under-allocating results in physical congestion, aircraft groundings, and hazardous safety violations.

**Use Case Objective:** Predict the exact `occupancy_rate` across 5 distinct warehouse zones for a rolling **24-to-72-hour window**. This equips Warehouse Managers and Shift Supervisors with the predictive intelligence needed to execute dynamic zone reallocation, streamline freighter offloading, and proactively mitigate terminal saturation bottlenecks.

---

## 2. Structural Ground Truth & Mathematical Identities

To prevent machine learning models from learning invalid or impossible operational states, the dataset enforces **absolute mathematical integrity** across every row. The system volume balance is governed by a set of deterministic physical laws:

### The Master Space Equation:
$$\text{available\_space\_m3}_{t} = \text{zone\_capacity\_m3} - \text{occupied\_volume\_m3}_{t}$$

### The Target Variable Equation:
$$\text{occupancy\_rate}_{t} = \left( \frac{\text{occupied\_volume\_m3}_{t}}{\text{zone\_capacity\_m3}} \right) \times 100$$

### Zone Profiles and Rigid Hardware Constraints:
Each warehouse zone possesses fixed structural constraints. Models must evaluate occupancy relative to these absolute physical maximums:

1. **Import Zone (`zone_capacity_m3` = 5,500 m³):** The largest footprint. Characterized by high-volume, rapid-turnover cargo processing through customs clearance.
2. **Export Zone (`zone_capacity_m3` = 4,500 m³):** Driven entirely by scheduled outbound departures, requiring manual "build-up" sequencing before flight departure windows.
3. **Cold Chain Zone (`zone_capacity_m3` = 1,500 m³):** Capped capacity dedicated to temperature-sensitive pharma and perishables. Exhibits high volatility and low acceptable tolerance for storage delays.
4. **Dangerous Goods (DG) Zone (`zone_capacity_m3` = 1,000 m³):** Heavily restricted, isolated storage for hazardous materials. Strictly bound by safety regulations; cannot accept overflowing general cargo.
5. **VIP Zone (`zone_capacity_m3` = 600 m³):** A compact, high-security space designated for high-value valuables, fashion items, and diplomatic shipments.

---

## 3. Deep-Dive Categorical Dictionary & Domain Logic

Categorical features in this dataset are **not** independent variables assigned via random uniform distribution. They represent a highly coupled multi-entity framework reflecting actual IATA definitions and terminal operating mechanics.

### A. Feature: `zone`
* **Data Type:** String / Categorical
* **Allowed Values:** `Import`, `Export`, `Cold Chain`, `DG`, `VIP`
* **Why We Need It:** It acts as the primary grouping axis for the entire time-series architecture. Because space utilization patterns do not correlate linearly across different physical areas (e.g., a surge in perishables does not fill up the DG zone), tree-based models require this feature to establish zone-specific splitting thresholds.
* **Operational Impact:** Determines which downstream constraints (`zone_capacity_m3`) and IATA rules are enforced on the row.

### B. Feature: `route`
* **Data Type:** String / Categorical (Format: `ORIGIN-DESTINATION`)
* **Allowed Values:** Combined 3-letter IATA airport pairs (e.g., `AMS-JED`, `NBO-JED`, `JED-LHR`, `JED-FRA`, `DXB-JED`, `PVG-JED`, `HKG-JED`)
* **Why We Need It:** It establishes the directionality of cargo velocity. 
    * For **Import flows**, the destination is *always* `JED` (e.g., `AMS-JED`). This signifies incoming terminal demand.
    * For **Export flows**, the origin is *always* `JED` (e.g., `JED-LHR`). This signifies outgoing terminal relief.
* **Downstream Mathematical Interaction:** The route choice acts as a deterministic conditional driver for cargo types, average processing times, and special handling mandates.

### C. Feature: `iata_shc` (Special Handling Code)
* **Data Type:** String / Categorical
* **Allowed Values:** `PER`, `PIL`, `DGR`, `VAL`, `GEN`
* **Why We Need It:** It reflects industry-standard IATA Special Handling Codes. Cargo cannot be mixed arbitrarily. 
* **Operational Rules & Mappings:**
    * `PER` (Perishable Cargo) $\rightarrow$ Must map strictly to `zone` = `Cold Chain` and `temp_range` = `2-8°C`. Driven heavily by flights originating from `AMS` (Flora/Flowers) or `NBO` (Fresh Produce).
    * `PIL` (Pharmaceuticals) $\rightarrow$ Must map strictly to `zone` = `Cold Chain` and `temp_range` = `15-25°C`. Driven by European trade lanes (`FRA`, `CDG`).
    * `DGR` (Dangerous Goods) $\rightarrow$ Must map strictly to `zone` = `DG`. Driven heavily by chemical and industrial transshipments from regional hubs (`DXB`, `DOH`).
    * `VAL` (Valuable Cargo) $\rightarrow$ Must map strictly to `zone` = `VIP`. Driven by tech-heavy or high-value manufacturing lines (`PVG`, `HKG`).
    * `GEN` (General Cargo) $\rightarrow$ Maps broadly to standard `Import` or `Export` zones requiring ambient storage.

### D. Feature: `temp_range`
* **Data Type:** String / Categorical
* **Allowed Values:** `Ambient`, `2-8°C`, `15-25°C`
* **Why We Need It:** Enforces climate tracking. While `Ambient` applies to General, DG, and VIP cargo, the sub-divisions within the Cold Chain zone (`2-8°C` vs `15-25°C`) dictate different physical racking footprints and storage turnover patterns.

### E. Feature: `aircraft_type`
* **Data Type:** String / Categorical
* **Allowed Values:** `Belly`, `Freighter`
* **Why We Need It:** Differentiates between passenger aircraft freight (`Belly`) and dedicated cargo aircraft (`Freighter`). 
* **Mathematical Weighting:** * `Belly` flights carry a low, steady volume profile bounded between **1,000 kg and 5,000 kg**. They arrive consistently throughout the day, creating smooth, incremental cargo inflows.
    * `Freighter` flights carry massive payloads bounded between **40,000 kg and 100,000 kg**. They arrive in concentrated, low-frequency windows (primarily night waves), causing immediate step-function spikes in `occupied_volume_m3`.

### F. Feature: `build_up_status`
* **Data Type:** String / Categorical
* **Allowed Values:** `Not Started`, `In Progress`, `Completed`, `Not Applicable`
* **Why We Need It:** Tracks warehouse preparation mechanics. Before an export flight departs, cargo containers (ULDs) must be manually organized, weighed, and staged. 
* **Operational Logic:** * For any row where `zone` == `Import`, this feature is strictly defaulted to `Not Applicable`.
    * For `Export` rows, when `hours_until_departure` $\le$ 6, this transitions from `Not Started` to `In Progress`. This status transition acts as a primary operational driver that correlates with a steady build-up of physical volume within the export staging area.

---

## 4. Full Feature Dictionary & Engineering Logic

The complete dataset contains **20 features** capturing the comprehensive operational state of the terminal.

| No. | Feature Name | Data Type | Feature Type | Value Range | Interaction & Contribution Logic (Over 100% Core Impact) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `timestamp` | Datetime | Index / Temporal | March 1, 2025 to Feb 28, 2026 | Explicit hourly chronological anchor. Baseline for engineering cyclical lags. |
| 2 | `zone` | Categorical | Structural ID | 5 Distinct Zones | **Dominant Zone Key.** Combined with `timestamp`, it determines the hard capacity constraints. |
| 3 | `route` | Categorical | Operational Origin | IATA Airport Pairs | Bounded strictly by zone direction. Controls trade lane characteristic injection. |
| 4 | `iata_shc` | Categorical | IATA Quality Code | `PER`, `PIL`, `DGR`, `VAL`, `GEN` | **100% Isolated Impact on Specialty Zones.** Controls target storage destinations. |
| 5 | `temp_range` | Categorical | Temperature Tier | `Ambient`, `2-8°C`, `15-25°C` | Sub-zone partition feature. Prevents cross-contamination modeling inside Cold Chain. |
| 6 | `aircraft_type` | Categorical | Logistics Mode | `Belly`, `Freighter` | **Volume Scaling Multiplier.** Regulates the intensity of incoming operational waves. |
| 7 | `build_up_status` | Categorical | Process Tracker | 4 Distinct States | **Staging Driver.** Directly impacts immediate export volume distribution trends. |
| 8 | `zone_capacity_m3` | Integer | Constant Metric | 600 to 5,500 | Fixed physical constraint denominator used to calculate the final target. |
| 9 | `uld_count` | Integer | Discrete Numeric | 8 to 195 | **Volume Derivative.** Tied directly to physical footprint via $\text{uld\_count} \approx \frac{\text{occupied\_volume\_m3}}{32}$. |
| 10 | `expected_flight_volume_kg` | Integer | Continuous Numeric | 1,000 to 100,000 | Inbound payload volume indicator derived from scheduled flight manifests. |
| 11 | `hours_until_arrival` | Integer | Continuous Numeric | 0 to 24 Hours | Countdown feature. When $\le 4$, drives leading indicators for import zone congestion. |
| 12 | `hours_until_departure` | Integer | Continuous Numeric | 0 to 24 Hours | Countdown feature. When $\le 6$, drives leading indicators for export staging occupancy. |
| 13 | `historical_dwell_lag_24h` | Float | Continuous Numeric | 6.0 to 48.0 Hours | **Baseline Logistics Velocity.** Reflects clearing speed. Bounded by zone profile and weekends. |
| 14 | `congestion_index` | Float | Calculated Ratio | 0.00 to 1.00 | **Dynamic Bottleneck Indicator.** Interaction logic: $0.4(\text{ULD ratio}) + 0.4(\text{Occupancy Lag}) + 0.2(\text{Shift Factor})$. |
| 15 | `forecasted_demand_next_24h` | Float | Advanced Numeric | Continuous Volume | Sum of scheduled flight manifests over 24h window $\times$ density scale factor ($0.0032$). |
| 16 | `forecasted_demand_next_48h` | Float | Advanced Numeric | Continuous Volume | Sum of scheduled flight manifests over 48h window $\times$ density scale factor ($0.0032$). |
| 17 | `forecasted_demand_next_72h` | Float | Advanced Numeric | Continuous Volume | Sum of scheduled flight manifests over 72h window $\times$ density scale factor ($0.0032$). |
| 18 | `occupied_volume_m3` | Float | Physical Metric | 80.0 to 5,450.0 | **Deterministic System Numerator.** Derived directly via operational inflow/outflow logic. |
| 19 | `available_space_m3` | Float | Physical Metric | Continuous Space | Enforced via exact physical space balance: $\text{Capacity} - \text{Occupied Volume}$. |
| 20 | **`occupancy_rate`** | Float | **Target Variable** | **5.0% to 100.0%** | **The Final Modeling Target.** Continuous percentage representing physical storage saturation. |

---

## 5. Non-Linear Interaction Logics & Seasonality Math

This dataset features specific mathematical couplings designed to challenge and evaluate predictive algorithms:

### The Q4 Peak Season Shift (November – December):
During this interval, global e-commerce and retail holiday shipping surges. The dataset injects an automated **1.35$\times$ volume multiplier** onto `expected_flight_volume_kg` and `occupied_volume_m3`. This tests whether time-series validation frameworks can adapt to structural demand shifts without throwing out-of-distribution errors.

### The Weekend Bottleneck Logic (Friday 12:00 to Saturday 23:59):
Local customs clearances and outbound distribution lines scale back operations over the weekend. This is modeled by a **40% reduction in cargo processing speed**, causing an artificial increase in `historical_dwell_lag_24h`. Consequently, warehouse occupancy rates rise steadily over the weekend, independent of actual flight frequencies.

### Compounding Congestion Feedback Loop:
When `congestion_index` breaches **0.80**, a non-linear feedback loop activates:

$$\text{historical\_dwell\_lag\_24h} = \text{historical\_dwell\_lag\_24h} \times 1.4$$

This behavior accurately reflects yard gridlock, where high density slows down forklift movement and extends overall processing times.

---

## 6. Machine Learning Pipeline Instructions

### Preventing Data Leakage with Time-Series Cross-Validation:
Because this dataset contains distinct operational phases (such as the Q4 peak), using a standard random train-test split will leak future trends into past rows, leading to over-optimistic validation metrics that fail in production.

* **Mandatory Approach:** Utilize an expanding or rolling window strategy via `scikit-learn`'s `TimeSeriesSplit`.
* **Feature Processing Guardrail:** Compute all scaling operations (`StandardScaler`, `MinMaxScaler`) and target encoding **strictly within each cross-validation training fold**. Never call `.fit_transform()` across the entire consolidated dataset.

```python
# Validation Pipeline Blueprint
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

tscv = TimeSeriesSplit(n_splits=5)
for train_idx, val_idx in tscv.split(df):
    train_fold = df.iloc[train_idx]
    val_fold = df.iloc[val_idx]
    
    # Scaler fits ONLY on the active historical training fold
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_fold[['occupied_volume_m3', 'uld_count']])
    X_val_scaled = scaler.transform(val_fold[['occupied_volume_m3', 'uld_count']])