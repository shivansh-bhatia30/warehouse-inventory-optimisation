"""
Supply Chain: Demand Forecasting, Warehouse Network Design & Inventory Policy
------------------------------------------------------------------------------
Uses the same simulated "Desi Pantry Foods" sales data as project 03.
  Part A  Forecast weekly demand per product (seasonal naive vs Holt-Winters), test on 2024
  Part B  Choose which warehouses to open and which cities each serves
          (capacitated facility-location MILP, solved with PuLP)
  Part C  Set safety stock and reorder points per warehouse x product at a 95% service level,
          then simulate 2024 to check the fill rate we actually achieve
Run:  python optimise.py   (expects data/ from project 03; copies are included)
"""
import os
import json
import numpy as np
import pandas as pd
import pulp
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
pd.set_option("display.width", 160)

sales = pd.read_csv(os.path.join(DATA, "sales.csv"), parse_dates=["week"])
products = pd.read_csv(os.path.join(DATA, "products.csv"))
cities = pd.read_csv(os.path.join(DATA, "cities.csv"))

# ======================================================================
# PART A: demand forecasting (national weekly units per product)
# ======================================================================
weekly = sales.pivot_table(index="week", columns="sku_id", values="units", aggfunc="sum")
train, test = weekly[weekly.index < "2024-01-01"], weekly[weekly.index >= "2024-01-01"]


def mape(actual, pred):
    return np.mean(np.abs(actual - pred) / actual) * 100


rows, hw_forecasts = [], {}
for sku in weekly.columns:
    y = train[sku]
    # Model 1, seasonal naive: same week last year x last year's growth
    growth = y.iloc[-52:].sum() / y.iloc[-104:-52].sum()
    snaive = y.iloc[-52:].values * growth
    snaive = np.resize(snaive, len(test))      # 2024 has 53 weeks: wrap around
    # Model 2, Holt-Winters: level + trend + multiplicative yearly seasonality
    hw = ExponentialSmoothing(y, trend="add", seasonal="mul", seasonal_periods=52).fit()
    hw_fc = hw.forecast(len(test)).values
    hw_forecasts[sku] = hw_fc
    rows.append({"sku_id": sku, "MAPE seasonal-naive %": round(mape(test[sku].values, snaive), 1),
                 "MAPE Holt-Winters %": round(mape(test[sku].values, hw_fc), 1)})
fc_res = pd.DataFrame(rows).merge(products[["sku_id", "product"]], on="sku_id")
print("PART A: 2024 out-of-sample forecast accuracy (weekly, national):")
print(fc_res[["product", "MAPE seasonal-naive %", "MAPE Holt-Winters %"]].to_string(index=False))
print(f"Average MAPE: seasonal naive {fc_res['MAPE seasonal-naive %'].mean():.1f}%, "
      f"Holt-Winters {fc_res['MAPE Holt-Winters %'].mean():.1f}%")
fc_res.to_csv(os.path.join(OUT, "forecast_accuracy.csv"), index=False)

# forecast-error share used later for safety stock (relative error std, per product)
rel_err_sd = {sku: np.std((test[sku].values - hw_forecasts[sku]) / hw_forecasts[sku]) for sku in weekly.columns}

# ======================================================================
# PART B: warehouse network design (facility location MILP)
# ======================================================================
def km(lat1, lon1, lat2, lon2):
    """Great-circle distance x 1.3 road-circuity factor."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 1.3 * 6371 * 2 * np.arcsin(np.sqrt(a))


# Candidate warehouse sites: annual fixed cost (Rs crore) and capacity (million units / year).
# Assumptions, stated openly: rents are higher in metros.
cand = pd.DataFrame([
    ("Delhi", 4.0, 30), ("Mumbai", 4.5, 30), ("Kolkata", 3.0, 25), ("Bengaluru", 3.5, 25),
    ("Hyderabad", 3.0, 25), ("Nagpur", 2.0, 30), ("Lucknow", 2.2, 20), ("Ahmedabad", 2.5, 20),
], columns=["site", "fixed_cost_cr", "capacity_m"]).merge(
    cities[["city", "lat", "lon"]], left_on="site", right_on="city").drop(columns="city")

demand = (sales[sales.week >= "2024-01-01"].groupby("city_id")["units"].sum() / 1e6)  # million units, 2024
demand = cities.set_index("city_id").join(demand.rename("demand_m"))
COST_PER_UNIT_KM = 0.0025      # Rs per unit per km (assumption: ~Rs 2.5 to move a unit 1,000 km)

dist = {(w, c): km(cand.loc[i, "lat"], cand.loc[i, "lon"], demand.loc[c, "lat"], demand.loc[c, "lon"])
        for i, w in enumerate(cand["site"]) for c in demand.index}
cand = cand.set_index("site")


def solve_network(max_warehouses=None, force_sites=None):
    prob = pulp.LpProblem("warehouse_network", pulp.LpMinimize)
    open_ = pulp.LpVariable.dicts("open", cand.index, cat="Binary")
    # assign[w, c] = 1 if city c is served from warehouse w (single sourcing)
    assign = pulp.LpVariable.dicts("assign", dist.keys(), cat="Binary")
    transport = pulp.lpSum(assign[w, c] * demand.loc[c, "demand_m"] * 1e6 * dist[w, c] * COST_PER_UNIT_KM / 1e7
                           for (w, c) in dist)                                  # Rs crore
    fixed = pulp.lpSum(open_[w] * cand.loc[w, "fixed_cost_cr"] for w in cand.index)
    prob += transport + fixed
    for c in demand.index:                                   # every city served exactly once
        prob += pulp.lpSum(assign[w, c] for w in cand.index) == 1
    for w in cand.index:                                     # capacity, and only if open
        prob += pulp.lpSum(assign[w, c] * demand.loc[c, "demand_m"] for c in demand.index) <= cand.loc[w, "capacity_m"] * open_[w]
    if max_warehouses:
        prob += pulp.lpSum(open_.values()) == max_warehouses
    if force_sites:                                          # evaluate a given network
        for w in cand.index:
            prob += open_[w] == (1 if w in force_sites else 0)
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    opened = [w for w in cand.index if open_[w].value() > 0.5]
    mapping = {demand.loc[c, "city"]: w for (w, c) in dist if assign[w, c].value() > 0.5}
    return {"opened": opened, "transport_cr": pulp.value(transport), "fixed_cr": pulp.value(fixed),
            "total_cr": pulp.value(prob.objective), "mapping": mapping, "status": pulp.LpStatus[prob.status]}


scen = []
for k in [2, 3, 4, 5, 6]:
    r = solve_network(k)
    if r["status"] != "Optimal":
        print(f"{k} warehouses: infeasible (not enough capacity for {demand.demand_m.sum():.1f}m units)")
        continue
    scen.append({"warehouses": k, "sites": ", ".join(r["opened"]), "transport_cr": round(r["transport_cr"], 2),
                 "fixed_cr": round(r["fixed_cr"], 2), "total_cr": round(r["total_cr"], 2)})
best = solve_network()
metro = solve_network(force_sites=["Delhi", "Mumbai", "Bengaluru"])   # the "obvious" choice
saving = 100 * (1 - best["total_cr"] / metro["total_cr"])
scen_df = pd.DataFrame(scen)
print(f"\nPART B: network cost by number of warehouses (Rs crore / year):\n{scen_df.to_string(index=False)}")
print(f"Unconstrained optimum: {len(best['opened'])} warehouses at {best['opened']}, "
      f"total Rs {best['total_cr']:.2f} cr ({best['status']})")
print(f"Benchmark: 3 metro warehouses (Delhi, Mumbai, Bengaluru) cost Rs {metro['total_cr']:.2f} cr -> "
      f"optimised network saves {saving:.0f}%")
scen_df.to_csv(os.path.join(OUT, "network_scenarios.csv"), index=False)
pd.Series(best["mapping"], name="warehouse").rename_axis("city").to_csv(os.path.join(OUT, "city_assignment.csv"))

# ======================================================================
# PART C: inventory policy (reorder point + safety stock) and simulation
# ======================================================================
SERVICE, LEAD_WEEKS = 0.95, 2
z = stats.norm.ppf(SERVICE)
ORDER_COST = 15000                 # Rs per replenishment order (assumption)
HOLDING_RATE = 0.20                # 20% of unit cost per year

city_to_wh = {cities.set_index("city").loc[c, "city_id"]: w for c, w in best["mapping"].items()}
s24 = sales[sales.week >= "2024-01-01"].copy()
s24["warehouse"] = s24["city_id"].map(city_to_wh)
wh_weekly = s24.groupby(["warehouse", "sku_id", "week"])["units"].sum()

# split the national Holt-Winters forecast to warehouses by their 2023 demand share
s23 = sales[(sales.week >= "2023-01-01") & (sales.week < "2024-01-01")].copy()
s23["warehouse"] = s23["city_id"].map(city_to_wh)
share = s23.groupby(["warehouse", "sku_id"])["units"].sum() / s23.groupby("sku_id")["units"].sum()

policy_rows = []
for (wh, sku), actual in wh_weekly.groupby(level=[0, 1]):
    actual = actual.values
    fc = hw_forecasts[sku] * share.loc[(wh, sku)]
    unit_cost = products.set_index("sku_id").loc[sku, "unit_cost"]
    sigma = rel_err_sd[sku] * fc.mean() * 1.5          # warehouse-level noise is higher than national
    ss = z * sigma * np.sqrt(LEAD_WEEKS)
    annual = fc.sum()
    eoq = np.sqrt(2 * annual * ORDER_COST / (HOLDING_RATE * unit_cost))
    # simulate a (reorder point, EOQ) policy through 2024
    on_hand, pipeline, served, inv_track = fc[:LEAD_WEEKS].sum() + ss, [], 0.0, []
    for t in range(len(actual)):
        on_hand += sum(q for (arr, q) in pipeline if arr == t)
        pipeline = [(a, q) for (a, q) in pipeline if a != t]
        sold = min(on_hand, actual[t]); served += sold; on_hand -= sold
        position = on_hand + sum(q for _, q in pipeline)
        rop = fc[t:t + LEAD_WEEKS].sum() + ss
        if position <= rop:
            pipeline.append((t + LEAD_WEEKS, max(eoq, rop - position)))
        inv_track.append(on_hand)
    policy_rows.append({"warehouse": wh, "sku_id": sku, "safety_stock": round(ss), "eoq": round(eoq),
                        "fill_rate_%": round(100 * served / actual.sum(), 2),
                        "avg_inventory_value_lakh": round(np.mean(inv_track) * unit_cost / 1e5, 2)})
pol = pd.DataFrame(policy_rows).merge(products[["sku_id", "product"]], on="sku_id")
pol.to_csv(os.path.join(OUT, "inventory_policy.csv"), index=False)
fill = 100 * (pol["fill_rate_%"] / 100).mean()
inv_cr = pol["avg_inventory_value_lakh"].sum() / 100
print(f"\nPART C: {len(pol)} warehouse-product policies, target service {SERVICE:.0%}, lead time {LEAD_WEEKS} weeks")
print(f"Average simulated fill rate {fill:.1f}% (min {pol['fill_rate_%'].min():.1f}%); "
      f"average inventory held Rs {inv_cr:.1f} crore")
print(pol.groupby("warehouse")[["fill_rate_%", "avg_inventory_value_lakh"]]
      .agg({"fill_rate_%": "mean", "avg_inventory_value_lakh": "sum"}).round(2).to_string())

# risk pooling: total safety stock if each warehouse holds its own vs pooled (square-root law)
ss_by_wh = pol.groupby("sku_id")["safety_stock"].apply(lambda s: s.sum())
ss_pooled = pol.groupby("sku_id")["safety_stock"].apply(lambda s: np.sqrt((s ** 2).sum()))
pool_saving = 100 * (1 - ss_pooled.sum() / ss_by_wh.sum())
print(f"Risk pooling: holding all safety stock centrally would need {pool_saving:.0f}% less of it "
      f"(the square-root law), at the cost of longer delivery distances")

with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump({"avg_mape_snaive": round(fc_res["MAPE seasonal-naive %"].mean(), 1),
               "avg_mape_hw": round(fc_res["MAPE Holt-Winters %"].mean(), 1),
               "network_scenarios": scen, "optimal_sites": best["opened"],
               "optimal_total_cost_cr": round(best["total_cr"], 2),
               "metro_benchmark_cost_cr": round(metro["total_cr"], 2), "saving_vs_metro_pct": round(saving, 1),
               "avg_fill_rate_pct": round(fill, 1), "min_fill_rate_pct": float(pol["fill_rate_%"].min()),
               "avg_inventory_cr": round(inv_cr, 2), "risk_pooling_ss_saving_pct": round(pool_saving, 1)},
              f, indent=2, default=str)

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(scen_df["warehouses"], scen_df["transport_cr"], "o-", label="Transport")
ax.plot(scen_df["warehouses"], scen_df["fixed_cr"], "o-", label="Fixed (rent, staff)")
ax.plot(scen_df["warehouses"], scen_df["total_cr"], "o-", lw=2.5, label="Total")
ax.set(title="Network cost trade-off", xlabel="Number of warehouses", ylabel="Rs crore / year"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG, "network_tradeoff.png"), dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(6, 6.5))
for c, w in best["mapping"].items():
    a, b = cities.set_index("city").loc[c], cand.loc[w]
    ax.plot([a.lon, b.lon], [a.lat, b.lat], color="grey", lw=0.8)
ax.scatter(cities.lon, cities.lat, s=cities.population_m * 8, alpha=0.5, label="Demand city (size = population)")
ax.scatter(cand.loc[best["opened"], "lon"], cand.loc[best["opened"], "lat"], marker="s", s=120, color="red", label="Open warehouse")
for c in cities.itertuples():
    ax.annotate(c.city, (c.lon, c.lat), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set(title="Optimal warehouse network", xlabel="Longitude", ylabel="Latitude"); ax.legend(fontsize=7, loc="upper right")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "network_map.png"), dpi=130); plt.close()

sku0 = weekly.columns[4]
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(weekly.index, weekly[sku0], label="Actual")
ax.plot(test.index, hw_forecasts[sku0], label="Holt-Winters forecast (2024)")
ax.set(title=f"Weekly demand: {products.set_index('sku_id').loc[sku0, 'product']}", ylabel="Units"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG, "forecast_example.png"), dpi=130); plt.close()
print("\nSaved results/ and figures/")
