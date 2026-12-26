# Supply Chain: Demand Forecasting, Warehouse Network Design & Inventory Policy

End-to-end supply-chain planning for a fictional Indian packaged-foods company (same simulated data as project demand pricing analytics : 12 products, 15 cities, 60 million units a year): forecast demand, decide where to put warehouses, then set inventory levels and test them in simulation.

## Part A: Demand forecasting
Weekly national demand per product. Models are trained on 2022–23 and tested out-of-sample on 2024:
- **Seasonal naive:** same week last year × last year's growth (the benchmark any model must beat)
- **Holt-Winters:** exponential smoothing with trend and multiplicative yearly seasonality

**Result:** average weekly MAPE is 8.4% (seasonal naive) vs 8.3% (Holt-Winters). Holt-Winters wins on 7 of 12 products, with the biggest gains on Staples (Basmati 6.6% → 4.8%). **An honest finding:** a simple benchmark is hard to beat when seasonality is stable, so always report one.

## Part B: Warehouse network design (Mixed-Integer Linear Programme, PuLP)
Choose which of 8 candidate sites to open and which cities each one serves:

- **Minimise:** fixed warehouse cost + transport cost (units × road km × ₹/unit-km)
- **Subject to:** every city served by exactly one warehouse; warehouse capacity; a city can only be served from an open site

| Warehouses | Sites | Transport (₹ cr) | Fixed (₹ cr) | Total (₹ cr) |
|---|---|---|---|---|
| 3 (optimal) | Hyderabad, Lucknow, Ahmedabad | 8.57 | 7.70 | **16.27** |
| 4 | + Kolkata | 6.18 | 10.70 | 16.88 |
| 5 | Kolkata, Bengaluru, Nagpur, Lucknow, Ahmedabad | 5.41 | 13.20 | 18.61 |
| 6 | + Delhi | 3.49 | 17.20 | 20.69 |

- 2 warehouses can't meet demand within capacity.
- The optimal network is **9% cheaper (₹1.6 cr a year) than the "obvious" metro network** of Delhi, Mumbai and Bengaluru. It uses cheaper tier-2 sites near the big demand centres.
- **The trade-off:** each extra warehouse saves transport but adds fixed cost (see `figures/network_tradeoff.png`).

## Part C: Inventory policy (safety stock, reorder point, EOQ)
For each warehouse × product (36 policies):
- **Safety stock** = z(95%) × σ(forecast error) × √(lead time of 2 weeks)
- **Reorder point** = forecast demand over the lead time + safety stock
- **Order quantity** = EOQ = √(2 × annual demand × order cost / holding cost)

The policy is then **simulated week by week through 2024** against actual demand.

**Results:** average fill rate 99.9% (lowest 98.7%), with about ₹6.7 crore of inventory held on average.

**Notes on the results:**
- **Why the fill rate is above the 95% target:** 95% is the *cycle service level* (the probability of no stock-out in an order cycle). The fill rate (the share of demand served) is higher because large EOQ batches also act as a buffer. A next step would be to tune safety stock down to cut inventory.
- **Risk pooling:** holding safety stock centrally would need 41% less of it (the square-root law), but deliveries take longer. That's the classic centralisation trade-off, and it links back to Part B.

## Assumptions (all stated, all editable at the top of the code)
Warehouse rents and capacities, ₹0.0025 per unit-km transport cost, road distance = 1.3 × straight-line distance, ₹15,000 per order, 20% annual holding cost, 2-week lead time.

## Charts
![Optimal warehouse network](figures/network_map.png)
![Network cost trade-off](figures/network_tradeoff.png)
![Demand forecast example](figures/forecast_example.png)

## Run
```
pip install pandas numpy scipy statsmodels matplotlib "pulp==2.9.0"
python optimise.py
```
(PuLP is pinned to 2.9 because version 3+ changed its interface.)
