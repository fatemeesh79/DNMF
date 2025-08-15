import streamlit as st
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="DNMF Autoencoder Results",
    page_icon=":bar_chart:",
    layout="wide",
)

# Load the data
@st.cache_data
def load_data():
    df = pd.read_csv("allresults.csv").dropna(axis=1, how='all')
    # cast columns to numeric
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = df[col].astype(float)
            except ValueError:
                df[col] = df[col].map(str)
    return df

# show the data
def show_data(df):
    st.dataframe(df, use_container_width=True)


# # scatter plot
def plot_scatter(df, x_col, y_col, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df[x_col],
        y=df[y_col],
        mode='markers',
        marker=dict(size=20)
    ))
    fig.update_layout(
        height=800,
        title=title,
        xaxis_title=x_col,
        yaxis_title=y_col,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


def line_plot(df, x_col, y_col, title):

    dummy_df = df.copy()
    dummy_df[y_col] = dummy_df[y_col].astype(float)
    dummy_df = dummy_df.groupby(x_col).agg({y_col: 'mean'}).reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dummy_df[x_col],
        y=dummy_df[y_col],
        mode='lines+markers',
        name=y_col,
        marker=dict(size=20),
        line=dict(width=2) 
    ))
    fig.update_layout(
        title=dict(
        text=f"<b>{title}</b>",
        font=dict(family="Arial Black", size=26)
    ),
    xaxis=dict(
        title=dict(text=x_col, font=dict(family="Arial Black", size=26)),
        tickfont=dict(size=100, family="Arial Black")
    ),
    yaxis=dict(
        title=dict(text=y_col, font=dict(family="Arial Black", size=26)),
        tickfont=dict(size=100, family="Arial Black")
    ),
    height=1000,
    width=5000
    )

    fig.update_xaxes(
    tickfont=dict(
        family="Arial Black",   # ← bold font
        size=25        # ← larger size
    ),

    )
    fig.update_yaxes(
        tickfont=dict(
            family="Arial Black",   # ← bold font
            size=25           # ← larger size
        ),

    )
    
    st.plotly_chart(fig, use_container_width=False)


def pivot_and_plot(df, x_col, y_col, value_col, title):
    # Pivot the DataFrame
    pivot_df = df.reset_index().pivot_table(index=x_col, columns=y_col, values=value_col, aggfunc='mean')
    
    # Create a heatmap
    fig = go.Figure(data=go.Heatmap(
        z=pivot_df.values,
        x=pivot_df.columns,
        y=pivot_df.index,
        colorscale='Viridis',
        colorbar=dict(
            title=dict(
                text=f"<b>{value_col}</b>",
                font=dict(size=20, family="Arial Black")
            ),
            tickfont=dict(
                size=16,
                family="Arial Black"   # <-- bold face
            )
        )
    ))

    fig.update_layout(
        title=dict(
            # wrap in <b>…</b> to bold
            text=f"<b>{title}</b>",
            font=dict(size=19, family="Arial Black")
        ),
        xaxis=dict(
            title=dict(text=f"<b>{y_col}</b>", font=dict(size=18, family="Arial Black")),
            tickfont=dict(size=18, family="Arial Black")
        ),
        yaxis=dict(
            title=dict(text=f"<b>{x_col}</b>", font=dict(size=18, family="Arial Black")),
            tickfont=dict(size=18, family="Arial Black")
        ),
        height=800,
        width=800,
    )
    st.plotly_chart(fig, use_container_width=False)


def plot_double_y_axis(df, x_col, y_col1, y_col2, title):

    dummy_df = df.copy()
    dummy_df[y_col1] = dummy_df[y_col1].astype(float)
    dummy_df[y_col2] = dummy_df[y_col2].astype(float)
    dummy_df = dummy_df.dropna(subset=[y_col1, y_col2, x_col])

    # for each x we should take the average of y1 and y2
    dummy_df = dummy_df.groupby(x_col).agg({y_col1: 'mean', y_col2: 'mean'}).reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dummy_df[x_col],
        y=dummy_df[y_col1],
        mode='lines+markers',
        name=y_col1,
        yaxis='y1'
    ))
    fig.add_trace(go.Scatter(
        x=dummy_df[x_col],
        y=dummy_df[y_col2],
        mode='lines+markers',
        name=y_col2,
        yaxis='y2'
    ))
    fig.update_layout(
        title=title,
        xaxis_title=x_col,
        yaxis_title=y_col1,
        yaxis2=dict(
            title=y_col2,
            overlaying='y',
            side='right'
        ),
        height=800,
        width=800,
    )
    st.plotly_chart(fig, use_container_width=True)


st.title("DNMF Autoencoder Results")

df = load_data()
show_data(df)

st.title("Simple Plot")

columns = st.columns(3)

with columns[0]:
    x_col = st.selectbox("Select X-axis column", df.columns, index=0)
with columns[1]:
    y_col = st.selectbox("Select Y-axis column", df.columns, index=1)
with columns[2]:
    plot_type = st.selectbox("Select Plot Type", ["Scatter", "Line"])

if plot_type == "Line":
    line_plot(df, x_col, y_col, f"Line Plot of {x_col} vs {y_col}")
else:
    plot_scatter(df, x_col, y_col, f"Scatter Plot of {x_col} vs {y_col}")

st.title("Heatmap")

columns = st.columns(3)
with columns[0]:
    x_col = st.selectbox("Select X-axis column for heatmap", df.columns, index=0)
with columns[1]:
    y_col = st.selectbox("Select Y-axis column for heatmap", df.columns, index=1)
with columns[2]:
    value_col = st.selectbox("Select Value column for heatmap", df.columns, index=2)

pivot_and_plot(df, x_col, y_col, value_col, f"Heatmap of {x_col} vs {y_col} with values from {value_col}")


st.title("Double Y-Axis Plot")

columns = st.columns(3)
with columns[0]:
    x_col = st.selectbox("Select X-axis column for double Y-axis", df.columns, index=0)
with columns[1]:
    y_col1 = st.selectbox("Select Y-axis column 1", df.columns, index=1)
with columns[2]:
    y_col2 = st.selectbox("Select Y-axis column 2", df.columns, index=2)

plot_double_y_axis(df, x_col, y_col1, y_col2, f"Double Y-Axis Plot of {x_col} with {y_col1} and {y_col2}")