-- One row per player, with the group renamed to control / treatment so the rest of the
-- analysis does not depend on the game's own labels.
CREATE OR REPLACE VIEW players AS
SELECT
    userid,
    CASE version WHEN 'gate_30' THEN 'control' WHEN 'gate_40' THEN 'treatment' END AS grp,
    sum_gamerounds AS rounds,
    retention_1::INTEGER AS retained_1,
    retention_7::INTEGER AS retained_7
FROM raw;
