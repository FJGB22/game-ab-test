-- The numbers every test below starts from: group sizes, retained players and engagement.
CREATE OR REPLACE VIEW group_summary AS
SELECT
    grp,
    count(*) AS players,
    sum(retained_1)::BIGINT AS retained_1,
    sum(retained_7)::BIGINT AS retained_7,
    round(avg(retained_1), 4) AS rate_1,
    round(avg(retained_7), 4) AS rate_7,
    round(avg(rounds), 2) AS mean_rounds,
    median(rounds) AS median_rounds,
    -- Share of players who installed and never finished a round: they never reach either gate.
    round(avg((rounds = 0)::INTEGER), 4) AS share_zero_rounds
FROM players
GROUP BY grp
ORDER BY grp;
