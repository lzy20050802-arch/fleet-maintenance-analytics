-- Run on one vehicle partition at a time. Never join future events here.
SELECT *, row_number() OVER w AS n_obs,
       time_step - lag(time_step) OVER w AS gap,
       time_step - first_value(time_step) OVER w AS span,
       avg(missing) OVER w AS history_missing
FROM input_rows
WINDOW w AS (PARTITION BY vehicle_id ORDER BY time_step
             ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
ORDER BY vehicle_id,time_step
