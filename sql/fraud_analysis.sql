
-- 1. Total transaction count
SELECT COUNT(*) AS total_transactions
FROM fraud_transactions;


-- 2. Fraud versus legitimate transactions
SELECT
    Class,
    COUNT(*) AS transaction_count,
    ROUND(
        COUNT(*) * 100.0 /
        (SELECT COUNT(*) FROM fraud_transactions),
        4
    ) AS percentage
FROM fraud_transactions
GROUP BY Class;


-- 3. Fraud transaction amount statistics
SELECT
    COUNT(*) AS fraud_count,
    ROUND(AVG(Amount), 2) AS average_fraud_amount,
    ROUND(MIN(Amount), 2) AS minimum_fraud_amount,
    ROUND(MAX(Amount), 2) AS maximum_fraud_amount,
    ROUND(SUM(Amount), 2) AS total_fraud_amount
FROM fraud_transactions
WHERE Class = 1;


-- 4. Compare average transaction amounts
SELECT
    Class,
    COUNT(*) AS transaction_count,
    ROUND(AVG(Amount), 2) AS average_amount
FROM fraud_transactions
GROUP BY Class;


-- 5. Fraud transaction count by time period
SELECT
    CAST(Time / 3600 AS INTEGER) AS hour_number,
    COUNT(*) AS fraud_count,
    ROUND(SUM(Amount), 2) AS fraud_amount
FROM fraud_transactions
WHERE Class = 1
GROUP BY hour_number
ORDER BY hour_number;


-- 6. Highest-value fraud transactions
SELECT
    Time,
    Amount,
    Class
FROM fraud_transactions
WHERE Class = 1
ORDER BY Amount DESC
LIMIT 10;


-- 7. Validate missing values in target column
SELECT COUNT(*) AS missing_target_records
FROM fraud_transactions
WHERE Class IS NULL;
