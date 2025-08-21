"""
1.Store Sales and Profit Analysis using Python 
Problem Statement: Analyzing the sales and profit performance of a
 retail store is a crucial task for businesses aiming to optimize
 operations, refine pricing strategies, enhance marketing efforts, and
 improve inventory management. This challenge requires leveraging
 data-driven insights to identify areas for improvement and drive
 revenue and growth. If you aspire to learn how to conduct a
 comprehensive analysis of store sales and profits, this article
 provides a guide. The task involves delving into the intricacies of
 storing data, employing Python for analysis, and deriving actionable
 insights for strategic decision-making.
"""
import streamlit as st
import pandas as pd
import plotly.express as px

# ───── LOAD & CLEAN DATA ─────
FILE_PATH = r"C:\Users\pujar\OneDrive\Desktop\Intenship_Folder\Intermediate_Folder\SuperStore\Sample - Superstore.csv"

@st.cache_data
def load_and_prepare_data():
    try:
        df = pd.read_csv(FILE_PATH, parse_dates=["Order Date", "Ship Date"], encoding="latin1")
    except:
        df = pd.read_csv(FILE_PATH, parse_dates=["Order Date", "Ship Date"], encoding="cp1252")
    df = df.drop_duplicates()
    df = df.dropna(subset=['Sales', 'Profit', 'Quantity', 'Discount'])
    df = df[df['Ship Date'] >= df['Order Date']]
    df['Order_Year'] = df['Order Date'].dt.year
    df['Order_Month'] = df['Order Date'].dt.to_period('M').astype(str)
    return df

df_global = load_and_prepare_data()

def filter_data(df, year=None, category=None, region=None):
    filtered = df.copy()
    if year:
        filtered = filtered[filtered['Order_Year'] == int(year)]
    if category:
        filtered = filtered[filtered['Category'] == category]
    if region:
        filtered = filtered[filtered['Region'] == region]
    return filtered

# ───── STREAMLIT CONFIG ─────
st.set_page_config(page_title="📊 Superstore Dashboard", layout="wide")
st.markdown("""
    <style>
        .stApp { background: linear-gradient(to right, #eef2f3, #d9e4ec); }
        h1 { text-align: center; color: #2c3e50; }
        div[data-testid="metric-container"] {
            background: white; border-radius: 12px; padding: 15px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.1);
        }
    </style>
""", unsafe_allow_html=True)

st.title("📊 Superstore Sales & Profit Dashboard")

# ───── FILTERS WITH DYNAMIC OPTIONS ─────
col1, col2, col3 = st.columns(3)
with col1:
    year = st.selectbox("📅 Year", [None] + sorted(df_global['Order_Year'].unique().tolist()))
with col2:
    if year:
        category_options = sorted(df_global[df_global['Order_Year'] == year]['Category'].unique().tolist())
    else:
        category_options = sorted(df_global['Category'].unique().tolist())
    category = st.selectbox("📦 Category", [None] + category_options)
with col3:
    if year:
        region_options = sorted(df_global[df_global['Order_Year'] == year]['Region'].unique().tolist())
    else:
        region_options = sorted(df_global['Region'].unique().tolist())
    region = st.selectbox("🌍 Region", [None] + region_options)

# ───── ANALYSIS BUTTON ─────
if st.button("🚀 Run Analysis"):
    filtered = filter_data(df_global, year, category, region)
    if filtered.empty:
        st.warning("⚠ No data found for the selected filters.")
    else:
        total_sales = filtered['Sales'].sum()
        total_profit = filtered['Profit'].sum()

        m1, m2 = st.columns(2)
        m1.metric("💰 Total Sales", f"${total_sales:,.2f}")
        m2.metric("📈 Total Profit", f"${total_profit:,.2f}")

        st.markdown("---")

        g1, g2, g3 = st.columns(3)

        if year:
            year_fig = px.bar(
                filtered.groupby('Order_Year')[['Sales', 'Profit']].sum().reset_index(),
                x='Order_Year', y=['Sales', 'Profit'],
                barmode='group', title="Sales & Profit by Year",
                color_discrete_sequence=px.colors.sequential.Viridis
            )
            g1.plotly_chart(year_fig, use_container_width=True)

        if category:
            cat_fig = px.bar(
                filtered.groupby('Sub-Category')['Profit'].sum().sort_values(ascending=False).reset_index(),
                x='Profit', y='Sub-Category', orientation='h',
                title="Profit by Sub-Category",
                color='Profit', color_continuous_scale='Viridis'
            )
            g2.plotly_chart(cat_fig, use_container_width=True)

        if region:
            region_fig = px.bar(
                filtered.groupby('Region')[['Sales', 'Profit']].sum().reset_index(),
                x='Region', y=['Sales', 'Profit'],
                barmode='group', title="Sales & Profit by Region",
                color_discrete_sequence=px.colors.sequential.Plasma
            )
            g3.plotly_chart(region_fig, use_container_width=True)

        # ───── TOP PRODUCTS TABLE ─────
        top_products = (
            filtered.groupby('Product Name')['Sales']
            .sum()
            .sort_values(ascending=False)
            .head(5)
            .reset_index()
        )
        st.subheader("🏆 Top 5 Products by Sales")
        st.table(top_products)
