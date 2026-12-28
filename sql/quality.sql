-- Run with DuckDB in the project root. One vehicle per validation decision.
WITH fleet AS (
    SELECT vehicle_id, count(*) AS n_obs, max(time_step) AS age
    FROM 'data/validation_operational_readouts.parquet'
    GROUP BY vehicle_id
)
SELECT class_label, count(*) AS vehicles, median(n_obs) AS median_readouts,
       median(age) AS median_relative_age
FROM fleet JOIN 'data/raw/validation_labels.csv' USING (vehicle_id)
GROUP BY class_label ORDER BY class_label;
