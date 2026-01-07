from fastapi import FastAPI, Query, HTTPException
import pandas as pd
import requests
import io
from functools import lru_cache
import numpy as np

app = FastAPI(
    title="FinOps MCP Server",
    description="Adaptive MCP server for cloud cost optimization",
    version="1.1.1"
)

# =====================================================
# CONFIG (FIXED GOOGLE DRIVE LINK)
# =====================================================
DATA_URL = "https://drive.google.com/uc?id=1siKLcYIaek2Q4LUza3Sxipx0DRdzfQMK"

# =====================================================
# DATA LOADER
# =====================================================
@lru_cache(maxsize=1)
def load_data() -> pd.DataFrame:
    try:
        r = requests.get(DATA_URL, timeout=30)
        r.raise_for_status()

        df = pd.read_csv(io.BytesIO(r.content))
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])

        return df.sort_values("date")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =====================================================
# ADAPTIVE CHUNKING
# =====================================================
def compute_volatility(avg, std):
    if pd.isna(std) or avg == 0:
        return "low"
    if std < avg * 0.2:
        return "low"
    elif std < avg * 0.5:
        return "medium"
    return "high"


def chunk_window(volatility):
    return {"low": 14, "medium": 10, "high": 5}[volatility]


def build_chunks(df: pd.DataFrame) -> pd.DataFrame:
    summaries = []

    for (provider, service, region), group in df.groupby(
        ["cloud_provider", "service_name", "region"]
    ):
        avg_cost = group["hourly_cost_usd"].mean()
        std_cost = group["hourly_cost_usd"].std()

        volatility = compute_volatility(avg_cost, std_cost)
        window = chunk_window(volatility)

        start_date = group["date"].min()
        group = group.copy()
        group["chunk_id"] = ((group["date"] - start_date).dt.days // window)

        for cid, chunk in group.groupby("chunk_id"):
            summaries.append({
                "cloud_provider": provider,
                "service_name": service,
                "region": region,
                "chunk_id": int(cid),
                "chunk_days": window,
                "start_date": chunk["date"].min().date().isoformat(),
                "end_date": chunk["date"].max().date().isoformat(),
                "avg_hourly_cost": round(chunk["hourly_cost_usd"].mean(), 2),
                "total_cost": round(chunk["hourly_cost_usd"].sum(), 2),
                "avg_cpu_util": round(chunk["cpu_util_pct"].mean(), 1),
                "avg_memory_util": round(chunk["memory_util_pct"].mean(), 1),
                "cost_volatility": volatility,
            })

    return pd.DataFrame(summaries)


# =====================================================
# LLM CONTEXT COMPRESSION
# =====================================================
def compress_context(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"message": "No data available for given filters"}

    return {
        "time_span_days": int((df["date"].max() - df["date"].min()).days + 1),
        "total_cost_usd": round(df["hourly_cost_usd"].sum(), 2),
        "avg_daily_cost_usd": round(df["hourly_cost_usd"].mean() * 24, 2),
        "cost_trend": (
            "increasing"
            if df.iloc[-1]["hourly_cost_usd"] > df.iloc[0]["hourly_cost_usd"]
            else "stable"
        ),
        "avg_cpu_util_pct": round(df["cpu_util_pct"].mean(), 1),
        "avg_memory_util_pct": round(df["memory_util_pct"].mean(), 1),
        "top_service": df["service_name"].mode().iloc[0],
        "top_region": df["region"].mode().iloc[0],
        "provider_distribution": (
            df["cloud_provider"]
            .value_counts(normalize=True)
            .round(2)
            .to_dict()
        ),
    }


# =====================================================
# ENDPOINTS
# =====================================================
@app.get("/")
def root():
    return {
        "service": "FinOps MCP Server",
        "features": ["adaptive_chunking", "llm_context_compression"],
        "endpoints": ["/mcp/context", "/mcp/chunks", "/mcp/compressed"]
    }


@app.get("/mcp/context")
def get_context(
    region: str = Query(None),
    cloud_provider: str = Query(None),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
):
    df = load_data()

    if region:
        df = df[df["region"] == region]

    if cloud_provider:
        df = df[df["cloud_provider"] == cloud_provider]

    page = df.iloc[offset: offset + limit]

    return {
        "metadata": {
            "total_rows": len(df),
            "returned_rows": len(page),
            "columns": list(df.columns)
        },
        "data": page.to_dict(orient="records")
    }


@app.get("/mcp/chunks")
def adaptive_chunks():
    df = load_data()
    chunks = build_chunks(df)

    if chunks.empty:
        return {"current_chunks": [], "historical_chunks": []}

    latest_idx = (
        chunks.sort_values("end_date")
        .groupby(["cloud_provider", "service_name", "region"])
        .tail(1)
        .index
    )

    return {
        "current_chunks": chunks.loc[latest_idx].to_dict("records"),
        "historical_chunks": chunks.drop(index=latest_idx).to_dict("records"),
    }


@app.get("/mcp/compressed")
def compressed_context(
    region: str = Query(None),
    cloud_provider: str = Query(None),
):
    df = load_data()

    if region:
        df = df[df["region"] == region]

    if cloud_provider:
        df = df[df["cloud_provider"] == cloud_provider]

    return compress_context(df)