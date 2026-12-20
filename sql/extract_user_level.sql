-- One row per customer, using only transactions before the cutoff date.
SELECT
    customer_id,
    COUNT(DISTINCT invoice)   AS n_orders,
    SUM(quantity * price)     AS total_spend,
    AVG(quantity * price)     AS avg_line_value,
    MIN(invoice_date)         AS first_purchase,
    MAX(invoice_date)         AS last_purchase
FROM transactions
WHERE customer_id IS NOT NULL
  AND quantity > 0
  AND price > 0
  AND invoice_date < :cutoff
GROUP BY customer_id;