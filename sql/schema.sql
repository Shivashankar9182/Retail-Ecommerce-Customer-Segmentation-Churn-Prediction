CREATE TABLE IF NOT EXISTS transactions (
    invoice       VARCHAR(20),
    stock_code    VARCHAR(20),
    description   TEXT,
    quantity      INTEGER,
    invoice_date  TIMESTAMP,
    price         NUMERIC(10, 2),
    customer_id   INTEGER,
    country       VARCHAR(60)
);