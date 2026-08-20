-- Analysis/training table for sponsored-product ranking.
-- SQL is intentionally warehouse-neutral and should be adapted to Spark SQL / Trino / BigQuery.

WITH impressions AS (
    SELECT
        request_id,
        session_id,
        user_id,
        product_id,
        advertiser_id,
        is_sponsored,
        position,
        bid_eur,
        impression_at
    FROM commerce.ad_impressions
    WHERE impression_at >= :start_date
      AND impression_at <  :end_date
),

labels AS (
    SELECT
        i.request_id,
        i.product_id,

        MAX(CASE
            WHEN e.event_type = 'click'
             AND e.event_at >= i.impression_at
             AND e.event_at < i.impression_at + INTERVAL '30' MINUTE
            THEN 1 ELSE 0
        END) AS clicked,

        MAX(CASE
            WHEN e.event_type = 'purchase'
             AND e.event_at >= i.impression_at
             AND e.event_at < i.impression_at + INTERVAL '7' DAY
            THEN 1 ELSE 0
        END) AS purchased,

        COALESCE(SUM(CASE
            WHEN e.event_type = 'purchase'
             AND e.event_at >= i.impression_at
             AND e.event_at < i.impression_at + INTERVAL '7' DAY
            THEN e.revenue_eur ELSE 0
        END), 0) AS attributed_revenue_eur

    FROM impressions i
    LEFT JOIN commerce.events e
        ON e.user_id = i.user_id
       AND e.product_id = i.product_id
       AND e.event_at >= i.impression_at
       AND e.event_at < i.impression_at + INTERVAL '7' DAY
    GROUP BY 1, 2
),

user_features AS (
    SELECT
        user_id,
        COUNT(DISTINCT session_id) AS session_count_28d,
        COUNT(DISTINCT CASE
            WHEN event_type = 'purchase' THEN product_id
        END) AS purchased_products_28d,
        AVG(price_eur) AS avg_viewed_price_28d
    FROM commerce.events
    WHERE event_at >= :start_date - INTERVAL '28' DAY
      AND event_at < :end_date
    GROUP BY 1
)

SELECT
    i.request_id,
    i.session_id,
    i.user_id,
    i.product_id,
    i.advertiser_id,
    i.is_sponsored,
    i.position,
    i.bid_eur,

    pf.category_id,
    pf.brand_id,
    pf.price_eur,
    pf.semantic_relevance,
    pf.category_affinity,
    pf.brand_affinity,

    uf.session_count_28d,
    uf.purchased_products_28d,
    uf.avg_viewed_price_28d,

    l.clicked,
    l.purchased,
    l.attributed_revenue_eur

FROM impressions i
JOIN commerce.product_features pf
  ON pf.product_id = i.product_id
LEFT JOIN user_features uf
  ON uf.user_id = i.user_id
JOIN labels l
  ON l.request_id = i.request_id
 AND l.product_id = i.product_id;
