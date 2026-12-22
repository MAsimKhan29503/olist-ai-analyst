CREATE SCHEMA IF NOT EXISTS ai_views;

CREATE OR REPLACE VIEW ai_views.fct_orders AS
SELECT o.order_id, o.order_status, o.purchased_at, o.purchase_date,
       o.approved_at, o.shipped_at, o.delivered_at, o.estimated_delivery_at,
       o.items_count, o.items_value_brl, o.freight_value_brl,
       o.items_value_usd, o.freight_value_usd, o.payment_value_brl,
       o.avg_review_score, o.days_to_deliver, o.is_delivered_late,
       c.city  AS customer_city,
       c.state AS customer_state
FROM marts.fct_orders o
LEFT JOIN marts.dim_customers c ON c.customer_key = o.customer_key;

CREATE OR REPLACE VIEW ai_views.fct_order_items AS
SELECT i.order_item_key, i.order_id, i.order_item_id, i.product_key, i.seller_key,
       i.purchase_date, i.purchased_at, i.order_status,
       i.item_price_brl, i.freight_value_brl, i.brl_to_usd_rate,
       i.item_price_usd, i.freight_value_usd, i.total_value_usd,
       c.city  AS customer_city,
       c.state AS customer_state
FROM marts.fct_order_items i
LEFT JOIN marts.dim_customers c ON c.customer_key = i.customer_key;

CREATE OR REPLACE VIEW ai_views.dim_products AS
SELECT product_key, category_name_pt, category_name_en, photos_qty,
       weight_g, length_cm, height_cm, width_cm
FROM marts.dim_products;

CREATE OR REPLACE VIEW ai_views.dim_sellers AS
SELECT seller_key, city, state
FROM marts.dim_sellers;

CREATE OR REPLACE VIEW ai_views.dim_date AS
SELECT date_day, year, quarter, month, month_name, year_month,
       day_of_month, day_of_week, day_name, is_weekend
FROM marts.dim_date;