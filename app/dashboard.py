from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
FAVICON = Path(__file__).resolve().parent / "assets" / "favicon.png"

REGIONS = ["United Kingdom", "Europe", "Rest of World"]
REGION_COLORS = {"United Kingdom": "#2E5A88", "Europe": "#E07B39", "Rest of World": "#6BA368"}
BLUE, ORANGE, GREY = "#2E5A88", "#E07B39", "#8C8C8C"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NON_PRODUCT = {"POST", "DOT", "C2", "M", "D", "S", "B", "BANK CHARGES", "ADJUST", "ADJUST2",
               "AMAZONFEE", "CRUK", "TEST001", "TEST002"}
TEMPLATE = "plotly_white"
TEXT_COLUMNS = ["Invoice", "StockCode", "Description", "Country", "Region", "Weekday"]
SALES_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "CustomerID",
                 "Country", "IsGuest", "Revenue", "Weekday", "Hour", "Region"]

st.set_page_config(page_title="Online Retail Sales Dashboard", page_icon=str(FAVICON), layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem;}
div[data-testid="stMetricValue"] {font-size: 1.6rem;}
.insight {background: rgba(46, 90, 136, 0.10); border-left: 4px solid #2E5A88; padding: 0.55rem 0.8rem;
          border-radius: 4px; font-size: 0.9rem; margin: 0.2rem 0 1rem 0; display: flex; gap: 0.6rem;}
.insight-icon {font-family: "Material Symbols Rounded"; font-size: 1.25rem; line-height: 1.35rem; color: #2E5A88;
               font-feature-settings: "liga"; white-space: nowrap; user-select: none; flex: none;}
[role="tab"] [data-testid="stIconMaterial"] {margin-right: 0.3rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    sales = pd.read_parquet(CLEAN / "sales_clean.parquet", columns=SALES_COLUMNS,
                            read_dictionary=TEXT_COLUMNS)
    sales["Date"] = sales["InvoiceDate"].dt.normalize()
    for c in TEXT_COLUMNS:
        sales[c] = sales[c].astype("category")
    ret = pd.read_parquet(CLEAN / "returns.parquet")
    ret = ret[~ret["StockCode"].isin(NON_PRODUCT) & ~ret["StockCode"].str.startswith("GIFT_")
              & (ret["Quantity"].abs() <= 50000)].copy()
    ret["Value"] = -ret["Quantity"] * ret["Price"]
    ret["IsGuest"] = ret["CustomerID"].isna()
    ret["Date"] = ret["InvoiceDate"].dt.normalize()
    region_of = sales.groupby("Country", observed=True)["Region"].first().astype(str).to_dict()
    ret["Region"] = ret["Country"].map(region_of).fillna("Rest of World")
    return sales, ret


def money(v):
    if abs(v) >= 1e6:
        return f"£{v / 1e6:,.2f}M"
    if abs(v) >= 1e3:
        return f"£{v / 1e3:,.1f}k"
    return f"£{v:,.0f}"


def insight(text):
    st.markdown('<div class="insight"><span class="insight-icon" aria-hidden="true">lightbulb</span>'
                f'<div>{text}</div></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner="Updating charts…", max_entries=20)
def compute(start, end, regions, countries, ctypes):
    sales, ret = load()
    guest_values = [c == "Guest" for c in ctypes]

    def mask(frame):
        m = (frame["Date"] >= start) & (frame["Date"] <= end)
        m &= frame["Region"].isin(regions)
        m &= frame["Country"].isin(countries) if countries else True
        m &= frame["IsGuest"].isin(guest_values)
        return m

    df = sales[mask(sales)]
    rt = ret[mask(ret)]
    if df.empty:
        return None

    invoices = df.groupby("Invoice", observed=True).agg(
        Value=("Revenue", "sum"), Units=("Quantity", "sum"), Lines=("StockCode", "size"),
        Region=("Region", "first"), IsGuest=("IsGuest", "first"),
        Weekday=("Weekday", "first"), Hour=("Hour", "first"),
    )
    invoices["Region"] = invoices["Region"].astype(str)
    invoices["Weekday"] = invoices["Weekday"].astype(str)

    known = df[~df["IsGuest"]]
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    customers = known.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda d: (snapshot - d.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
        Region=("Region", "first"),
        Country=("Country", "first"),
    ).reset_index()
    customers["Region"] = customers["Region"].astype(str)
    customers["Country"] = customers["Country"].astype(str)

    daily = df.groupby("Date").agg(Revenue=("Revenue", "sum"), Orders=("Invoice", "nunique"))

    products = df.groupby("Description", observed=True).agg(
        Revenue=("Revenue", "sum"), Units=("Quantity", "sum"), Orders=("Invoice", "nunique"),
        MedianPrice=("Price", "median"),
    ).reset_index()

    country_sales = df.groupby("Country", observed=True)["Revenue"].sum()
    country_ret = rt.groupby("Country")["Value"].sum()
    countries_tbl = pd.DataFrame({"Revenue": country_sales, "Cancelled": country_ret}).fillna(0)
    countries_tbl = countries_tbl[countries_tbl["Revenue"] > 0]
    countries_tbl["CancelRate"] = countries_tbl["Cancelled"] / countries_tbl["Revenue"] * 100
    countries_tbl = countries_tbl.reset_index().rename(columns={"index": "Country"})

    returned_products = rt.groupby("Description").agg(
        ReturnedValue=("Value", "sum"), ReturnedUnits=("Quantity", lambda q: -q.sum())
    ).reset_index()

    kpi = {
        "revenue": df["Revenue"].sum(),
        "orders": df["Invoice"].nunique(),
        "customers": known["CustomerID"].nunique(),
        "units": int(df["Quantity"].sum()),
        "aov": invoices["Value"].mean(),
        "median_order": invoices["Value"].median(),
        "cancelled": rt["Value"].sum(),
        "cancelled_orders": rt["Invoice"].nunique(),
    }
    kpi["cancel_rate"] = kpi["cancelled"] / kpi["revenue"] * 100

    return {
        "kpi": kpi,
        "daily": daily,
        "region": df.groupby("Region", observed=True)["Revenue"].sum().reindex(REGIONS).dropna(),
        "countries": countries_tbl,
        "products": products,
        "invoices": invoices.reset_index(),
        "customers": customers,
        "returned_products": returned_products,
        "first": df["InvoiceDate"].min(),
        "last": df["InvoiceDate"].max(),
    }


sales, returns = load()
min_date, max_date = sales["Date"].min().date(), sales["Date"].max().date()

with st.sidebar:
    st.header("Filters")
    st.caption("All tabs respond to these filters.")
    picked = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date,
                           format="DD/MM/YYYY")
    start, end = (picked if isinstance(picked, (list, tuple)) and len(picked) == 2 else (min_date, max_date))
    regions = st.multiselect("Region", REGIONS, default=REGIONS)
    country_options = sorted(sales.loc[sales["Region"].isin(regions), "Country"].astype(str).unique())
    countries = st.multiselect("Country", country_options, placeholder="All countries in the selected regions")
    ctypes = st.multiselect("Customer type", ["Identified", "Guest"], default=["Identified", "Guest"],
                            help="Guest = orders with no Customer ID (about 7% of orders).")
    st.divider()
    st.caption(f"Data: UCI Online Retail II · {min_date:%d %b %Y} to {max_date:%d %b %Y} · "
               f"{len(sales):,} cleaned sales lines")

st.title("Online Retail Sales Dashboard")
st.markdown("UK-based online giftware wholesaler · Dec 2009 to Dec 2011 · "
            "Use the filters on the left to focus on a period, market or customer type.")

if not regions or not ctypes:
    st.warning("Select at least one region and one customer type.")
    st.stop()

data = compute(pd.Timestamp(start), pd.Timestamp(end), tuple(regions), tuple(countries), tuple(ctypes))
if data is None:
    st.warning("No sales match the current filters. Widen the date range or add more regions/countries.")
    st.stop()

k = data["kpi"]
row1, row2 = st.columns(3), st.columns(3)
row1[0].metric("Revenue", money(k["revenue"]), border=True)
row1[1].metric("Orders", f"{k['orders']:,}", border=True)
row1[2].metric("Customers", f"{k['customers']:,}", help="Identified customers only", border=True)
row2[0].metric("Avg order value", money(k["aov"]), help=f"Median order: {money(k['median_order'])}", border=True)
row2[1].metric("Units sold", f"{k['units'] / 1e6:,.2f}M" if k["units"] >= 1e6 else f"{k['units']:,}", border=True)
row2[2].metric("Cancellation rate", f"{k['cancel_rate']:.1f}%", help=f"{money(k['cancelled'])} cancelled", border=True)

tab_over, tab_prod, tab_cust, tab_time, tab_ret, tab_data = st.tabs(
    [":material/monitoring: Sales overview", ":material/inventory_2: Products", ":material/group: Customers",
     ":material/schedule: When people buy", ":material/assignment_return: Returns", ":material/info: About the data"]
)

with tab_over:
    left, right = st.columns([2.2, 1])
    with left:
        grain = st.radio("Time granularity", ["Monthly", "Weekly", "Daily"], horizontal=True, key="grain")
        rule = {"Monthly": "MS", "Weekly": "W-MON", "Daily": "D"}[grain]
        trend = data["daily"].resample(rule).sum().reset_index()
        fig = px.line(trend, x="Date", y="Revenue", markers=grain != "Daily", template=TEMPLATE,
                      title=f"{grain} revenue", labels={"Revenue": "Revenue (£)", "Date": ""})
        fig.update_traces(line_color=BLUE, hovertemplate="%{x|%d %b %Y}<br>£%{y:,.0f}<extra></extra>")
        fig.update_layout(height=380, margin=dict(t=50, b=10), yaxis_tickprefix="£")
        st.plotly_chart(fig, width="stretch")
        if grain == "Monthly":
            complete = (trend["Date"] >= pd.Timestamp(start)) & (trend["Date"] + pd.offsets.MonthEnd(0) <= pd.Timestamp(end))
            full = trend[complete]
            full = full if len(full) > 1 else trend
            peak = full.loc[full["Revenue"].idxmax()]
            low = full.loc[full["Revenue"].idxmin()]
            text = (f"Among complete months, peak: <b>{peak['Date']:%B %Y}</b> ({money(peak['Revenue'])}); lowest: "
                    f"<b>{low['Date']:%B %Y}</b> ({money(low['Revenue'])}).")
            if (trend["Date"].dt.month == 11).any():
                text += " Revenue builds from September and peaks in November as shops stock up for Christmas."
            if len(full) < len(trend):
                text += " Partial months at the edges of the date range are left out of this comparison."
            insight(text)
    with right:
        reg = data["region"].reset_index()
        fig = px.pie(reg, names="Region", values="Revenue", hole=0.55, title="Revenue share by region",
                     color="Region", color_discrete_map=REGION_COLORS, template=TEMPLATE)
        fig.update_traces(textinfo="percent", hovertemplate="%{label}<br>£%{value:,.0f}<br>%{percent}<extra></extra>",
                          sort=False)
        fig.update_layout(height=380, margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.05))
        st.plotly_chart(fig, width="stretch")

    cnt = data["countries"].sort_values("Revenue", ascending=False)
    exclude_uk = st.checkbox("Exclude United Kingdom from the country ranking", value=True)
    if exclude_uk:
        cnt = cnt[cnt["Country"] != "United Kingdom"]
    top = cnt.head(15).iloc[::-1]
    if top.empty:
        st.info("No countries to rank with the current filters.")
    else:
        fig = px.bar(top, x="Revenue", y="Country", orientation="h", template=TEMPLATE,
                     title="Top markets by revenue" + (" (UK excluded)" if exclude_uk else ""),
                     labels={"Revenue": "Revenue (£)", "Country": ""})
        fig.update_traces(marker_color=ORANGE, hovertemplate="%{y}<br>£%{x:,.0f}<extra></extra>",
                          text=[money(v) for v in top["Revenue"]], textposition="outside", cliponaxis=False)
        fig.update_layout(height=120 + 28 * len(top), margin=dict(t=50, b=10), xaxis_tickprefix="£",
                          xaxis_range=[0, top["Revenue"].max() * 1.1])
        st.plotly_chart(fig, width="stretch")
        total = data["countries"]["Revenue"].sum()
        leader = cnt.iloc[0]
        insight(f"<b>{leader['Country']}</b> is the largest market in this ranking with {money(leader['Revenue'])} "
                f"({leader['Revenue'] / total:.1%} of filtered revenue).")

with tab_prod:
    c1, c2 = st.columns([1, 1])
    metric = c1.selectbox("Rank products by", ["Revenue", "Units", "Orders"])
    n = c2.slider("Number of products", 5, 30, 10)
    prod = data["products"].nlargest(n, metric).iloc[::-1]
    fig = px.bar(prod, x=metric, y="Description", orientation="h", template=TEMPLATE,
                 title=f"Top {n} products by {metric.lower()}",
                 labels={"Description": "", "Revenue": "Revenue (£)", "Units": "Units sold", "Orders": "Orders containing product"},
                 hover_data={"Revenue": ":,.0f", "Units": ":,", "Orders": ":,", "Description": False})
    fig.update_traces(marker_color=BLUE)
    fig.update_layout(height=140 + 26 * n, margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")
    by_rev = data["products"].nlargest(1, "Revenue").iloc[0]
    by_units = data["products"].nlargest(1, "Units").iloc[0]
    insight(f"Top by revenue: <b>{by_rev['Description'].title()}</b> ({money(by_rev['Revenue'])}). "
            f"Top by units: <b>{by_units['Description'].title()}</b> ({by_units['Units']:,.0f} units, "
            f"{money(by_units['Revenue'])}). The two rankings differ: high volume does not always mean high revenue.")

    p = data["products"].copy()
    p = p[(p["MedianPrice"] > 0) & (p["Units"] > 0)]
    fig = px.scatter(p, x="MedianPrice", y="Units", color=np.log10(p["Revenue"].clip(lower=1)), log_x=True, log_y=True,
                     hover_name="Description", template=TEMPLATE, color_continuous_scale="Viridis", opacity=0.7,
                     title="Price vs units sold for every product (colour = revenue)",
                     labels={"MedianPrice": "Median unit price (£, log scale)", "Units": "Units sold (log scale)", "color": "Revenue"},
                     hover_data={"Revenue": ":,.0f", "MedianPrice": ":.2f", "Units": ":,"})
    fig.update_traces(marker_size=6)
    fig.update_layout(height=480, margin=dict(t=50, b=10),
                      coloraxis_colorbar=dict(title="Revenue", tickvals=[1, 2, 3, 4, 5],
                                              ticktext=["£10", "£100", "£1k", "£10k", "£100k"]))
    st.plotly_chart(fig, width="stretch")
    rho = p["MedianPrice"].rank().corr(p["Units"].rank())
    insight(f"Cheaper products sell in larger volumes (Spearman ρ = {rho:.2f}). The highest-revenue products "
            f"(yellow) are mostly priced between £1 and £15 and sell in high volume.")

with tab_cust:
    cust = data["customers"]
    if cust.empty:
        st.info("Customer analysis needs identified customers. Add 'Identified' to the Customer type filter.")
    else:
        c1, c2 = st.columns([1.3, 1])
        with c1:
            fig = px.scatter(cust, x="Frequency", y="Monetary", color="Region", color_discrete_map=REGION_COLORS,
                             log_x=True, log_y=True, opacity=0.55, template=TEMPLATE,
                             category_orders={"Region": REGIONS},
                             hover_data={"CustomerID": True, "Country": True, "Recency": True, "Monetary": ":,.0f"},
                             title="Customer order frequency vs total spend",
                             labels={"Frequency": "Number of orders (log scale)", "Monetary": "Total spend (£, log scale)",
                                     "Recency": "Days since last order"})
            fig.update_traces(marker_size=6)
            fig.update_layout(height=450, margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.18))
            st.plotly_chart(fig, width="stretch")
        with c2:
            s = cust["Monetary"].sort_values(ascending=False).to_numpy()
            x = np.arange(1, len(s) + 1) / len(s) * 100
            y = s.cumsum() / s.sum() * 100
            top20 = y[max(int(len(s) * 0.2) - 1, 0)]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Customers", line=dict(color=BLUE, width=3),
                                     hovertemplate="Top %{x:.0f}% of customers<br>%{y:.0f}% of revenue<extra></extra>"))
            fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Equal share",
                                     line=dict(color=GREY, dash="dot")))
            fig.add_trace(go.Scatter(x=[20], y=[top20], mode="markers+text", marker=dict(size=10, color=ORANGE),
                                     text=[f"  top 20% → {top20:.0f}%"], textposition="middle right", showlegend=False))
            fig.update_layout(template=TEMPLATE, title="Revenue concentration (Pareto curve)", height=450,
                              xaxis_title="% of customers (ranked by spend)", yaxis_title="Cumulative % of revenue",
                              margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.18))
            st.plotly_chart(fig, width="stretch")
        rho = cust["Frequency"].rank().corr(cust["Monetary"].rank())
        insight(f"The top 20% of customers bring in <b>{top20:.0f}%</b> of revenue. Order frequency and total spend are "
                f"strongly linked (Spearman ρ = {rho:.2f}): keeping regular customers ordering is worth more than "
                f"chasing one-off buyers.")

        c3, c4 = st.columns(2)
        with c3:
            seg = pd.cut(cust["Frequency"], [0, 1, 3, 10, np.inf], labels=["1 order", "2–3 orders", "4–10 orders", "11+ orders"])
            segments = cust.groupby(seg, observed=False).agg(Customers=("Monetary", "size"), Revenue=("Monetary", "sum"))
            segments = (segments / segments.sum() * 100).reset_index(names="Segment")
            long = segments.melt(id_vars="Segment", var_name="Measure", value_name="Share")
            long["Measure"] = long["Measure"].map({"Customers": "% of customers", "Revenue": "% of revenue"})
            fig = px.bar(long, x="Segment", y="Share", color="Measure", barmode="group", template=TEMPLATE,
                         color_discrete_map={"% of customers": GREY, "% of revenue": BLUE},
                         title="Customer segments by number of orders", text_auto=".0f",
                         labels={"Share": "Share (%)", "Segment": "", "Measure": ""})
            fig.update_traces(textposition="outside", textangle=0, cliponaxis=False)
            fig.update_layout(height=400, margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig, width="stretch")
        with c4:
            inv = data["invoices"]
            fig = px.box(inv, x="Region", y="Value", color="Region", color_discrete_map=REGION_COLORS, log_y=True,
                         category_orders={"Region": REGIONS}, template=TEMPLATE, points="outliers",
                         title="Order value by region", labels={"Value": "Order value (£, log scale)", "Region": ""})
            fig.update_layout(height=400, margin=dict(t=50, b=10), showlegend=False)
            st.plotly_chart(fig, width="stretch")
        med = data["invoices"].groupby("Region")["Value"].median()
        parts = [f"{r}: <b>{money(med[r])}</b>" for r in REGIONS if r in med]
        insight("Median order value · " + " · ".join(parts) + ". International customers place larger orders, "
                "which makes shipping abroad worthwhile.")

with tab_time:
    inv = data["invoices"]
    measure = st.radio("Show", ["Orders", "Revenue"], horizontal=True, key="heat")
    agg = inv.groupby(["Weekday", "Hour"]).agg(Orders=("Value", "size"), Revenue=("Value", "sum")).reset_index()
    heat = agg.pivot(index="Weekday", columns="Hour", values=measure).reindex(WEEKDAYS).reindex(columns=range(6, 21)).fillna(0)
    fig = px.imshow(heat, aspect="auto", color_continuous_scale="Blues", template=TEMPLATE,
                    labels=dict(x="Hour of day", y="", color=measure),
                    title=f"{measure} by day of week and hour")
    fig.update_xaxes(dtick=1)
    fig.update_layout(height=380, margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")
    if heat.values.sum() > 0:
        d, h = np.unravel_index(np.argmax(heat.values), heat.shape)
        sat = heat.loc["Saturday"].sum()
        sat_text = f"{sat:,.0f} orders" if measure == "Orders" else money(sat)
        insight(f"Busiest slot: <b>{heat.index[d]} at {heat.columns[h]}:00</b>. Activity follows office hours and "
                f"Saturday is almost empty ({sat_text} in the period): "
                f"customers are mostly businesses buying during the working week.")

    c1, c2 = st.columns(2)
    with c1:
        vals = np.log10(inv["Value"].clip(lower=0.01))
        fig = px.histogram(x=vals, nbins=60, template=TEMPLATE, title="Distribution of order values",
                           labels={"x": "Order value (£, log scale)"}, color_discrete_sequence=[BLUE])
        fig.update_xaxes(tickvals=[0, 1, 2, 3, 4], ticktext=["£1", "£10", "£100", "£1k", "£10k"])
        fig.add_vline(x=np.log10(inv["Value"].median()), line_dash="dash", line_color=ORANGE,
                      annotation_text=f"median {money(inv['Value'].median())}")
        fig.update_layout(height=380, margin=dict(t=50, b=10), yaxis_title="Number of orders", bargap=0.05)
        st.plotly_chart(fig, width="stretch")
    with c2:
        day = inv.groupby("Weekday").agg(Orders=("Value", "size"), Revenue=("Value", "sum")).reindex(WEEKDAYS).fillna(0).reset_index()
        fig = px.bar(day, x="Weekday", y=measure, template=TEMPLATE, title=f"{measure} by day of week",
                     labels={"Weekday": "", "Revenue": "Revenue (£)"}, color_discrete_sequence=[BLUE])
        fig.update_layout(height=380, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    insight("Order values are spread over several orders of magnitude, so a log scale is used. Most orders "
            "fall between £100 and £1,000, typical of small shops restocking.")

with tab_ret:
    c1, c2, c3 = st.columns(3)
    c1.metric("Cancelled value", money(k["cancelled"]), border=True)
    c2.metric("Cancelled orders", f"{k['cancelled_orders']:,}", border=True)
    c3.metric("Cancelled as % of sales", f"{k['cancel_rate']:.2f}%", border=True)
    min_rev = st.slider("Only show markets with at least this much revenue (£k)", 0, 500, 50, step=10)
    ct = data["countries"][data["countries"]["Revenue"] >= min_rev * 1000].sort_values("CancelRate").tail(15)
    if ct.empty:
        st.info("No market reaches that revenue with the current filters. Lower the threshold.")
    else:
        avg = k["cancel_rate"]
        ct["Above average"] = np.where(ct["CancelRate"] > avg, "Above overall rate", "At or below overall rate")
        fig = px.bar(ct, x="CancelRate", y="Country", orientation="h", color="Above average", template=TEMPLATE,
                     color_discrete_map={"Above overall rate": ORANGE, "At or below overall rate": BLUE},
                     title="Cancellation rate by market (cancelled value ÷ sales value)",
                     labels={"CancelRate": "Cancellation rate (%)", "Country": "", "Above average": ""},
                     hover_data={"Revenue": ":,.0f", "Cancelled": ":,.0f", "Above average": False})
        fig.add_vline(x=avg, line_dash="dash", line_color=GREY, annotation_text=f"overall {avg:.1f}%",
                      annotation_position="top")
        fig.update_layout(height=140 + 28 * len(ct), margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.12))
        st.plotly_chart(fig, width="stretch")
        worst = ct.iloc[-1]
        insight(f"<b>{worst['Country']}</b> has the highest cancellation rate among these markets "
                f"({worst['CancelRate']:.1f}% vs {avg:.1f}% overall). High-cancellation markets are worth checking for "
                f"delivery or order-entry problems.")
    rp = data["returned_products"].nlargest(10, "ReturnedValue").iloc[::-1]
    if not rp.empty:
        fig = px.bar(rp, x="ReturnedValue", y="Description", orientation="h", template=TEMPLATE,
                     title="Most-cancelled products by value",
                     labels={"ReturnedValue": "Cancelled value (£)", "Description": ""},
                     hover_data={"ReturnedUnits": ":,"}, color_discrete_sequence=[GREY])
        fig.update_layout(height=420, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")

with tab_data:
    st.subheader("About this dashboard")
    st.markdown(f"""
**Purpose.** Help the retailer's management decide *where* (markets), *what* (products), *who* (customers) and
*when* (seasons, days, hours) to focus sales, stock and retention effort.

**Data source.** UCI Machine Learning Repository, *Online Retail II* (Chen, 2019), licensed CC BY 4.0.
All transactions of a UK-based online giftware retailer, many of whose customers are wholesalers.

**Pre-processing** (see `notebooks/01_preprocessing.ipynb`):
1,067,371 raw rows → **{len(sales):,} clean sales lines** (94% kept). Removed: 34,335 duplicates, cancellations
(kept separately for the Returns tab), bad-debt adjustments, postage/fee/test lines, zero or negative quantities and prices,
and two erroneous orders of 74k and 81k units that were reversed within minutes. Orders without a Customer ID are kept
as *Guest* orders because they are real sales.

**Reading the charts.**
* Revenue = quantity × unit price, in GBP, after removing cancellations.
* *Customers* counts identified customers only.
* Money values are very skewed, so several charts use **log scales**: each gridline is 10× the previous one.
* December 2011 is a partial month (data ends 9 Dec 2011).
""")
    st.subheader("Filtered data download")
    trend = data["daily"].resample("MS").sum()
    trend.index = trend.index.strftime("%Y-%m")
    st.dataframe(trend.rename_axis("Month").style.format({"Revenue": "£{:,.0f}", "Orders": "{:,}"}), height=300)
    c1, c2 = st.columns(2)
    c1.download_button("Download monthly summary (CSV)", trend.rename_axis("Month").to_csv().encode(),
                       "monthly_summary.csv", "text/csv")
    c2.download_button("Download product summary (CSV)",
                       data["products"].sort_values("Revenue", ascending=False).to_csv(index=False).encode(),
                       "product_summary.csv", "text/csv")

st.caption(f"Showing {data['first']:%d %b %Y} to {data['last']:%d %b %Y} · Regions: {', '.join(regions)} · "
           f"Countries: {', '.join(countries) if countries else 'all'} · Customer types: {', '.join(ctypes)}")
