CREATE SCHEMA IF NOT EXISTS ml;

CREATE OR REPLACE VIEW ml.v_late_delivery_features AS
WITH item_totals AS (
    SELECT i.order_id,
           count(DISTINCT i.seller_key)                              AS n_sellers,
           coalesce(sum(p.weight_g), 0)                              AS total_weight_g,
           coalesce(sum(p.length_cm * p.height_cm * p.width_cm), 0)  AS total_volume_cm3
    FROM marts.fct_order_items i
    JOIN marts.dim_products p ON p.product_key = i.product_key
    GROUP BY i.order_id
),
main_item AS (
    SELECT DISTINCT ON (order_id) order_id, product_key, seller_key
    FROM marts.fct_order_items
    ORDER BY order_id, item_price_brl DESC, order_item_id
)
SELECT o.order_id,
       o.purchased_at,
       o.purchase_date,
       o.order_status,
       extract(epoch FROM o.estimated_delivery_at - o.purchased_at) / 86400.0 AS promised_days,
       extract(dow  FROM o.purchased_at)::int  AS purchase_dow,
       extract(hour FROM o.purchased_at)::int  AS purchase_hour,
       o.items_count,
       o.items_value_brl,
       o.freight_value_brl,
       o.freight_value_brl / nullif(o.items_value_brl, 0) AS freight_ratio,
       t.n_sellers,
       t.total_weight_g,
       t.total_volume_cm3,
       mp.category_name_en AS main_category,
       c.state AS customer_state,
       s.state AS seller_state,
       (c.state = s.state) AS same_state,
       CASE WHEN o.order_status = 'delivered' THEN o.is_delivered_late::int END AS is_late
FROM marts.fct_orders o
LEFT JOIN marts.dim_customers c  ON c.customer_key  = o.customer_key
LEFT JOIN item_totals t          ON t.order_id      = o.order_id
LEFT JOIN main_item mi           ON mi.order_id     = o.order_id
LEFT JOIN marts.dim_products mp  ON mp.product_key  = mi.product_key
LEFT JOIN marts.dim_sellers s    ON s.seller_key    = mi.seller_key;