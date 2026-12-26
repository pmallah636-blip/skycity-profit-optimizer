"""Central configuration: paths, column groups, default business assumptions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "SkyCity_Auckland_Restaurants___Bars.csv"
DATA_PATH = RAW_PATH
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 42
CATEGORICAL = ["CuisineType", "Segment", "Subregion"]
CHANNELS = ["InStore", "UberEats", "DoorDash", "SelfDelivery"]

# Canonical "state" of a restaurant-month: everything needed to compute P&L.
# in_share is the *realised* in-store share of total orders (InStoreOrders / MonthlyOrders);
# ue/dd/sd_share are realised shares of *delivery* orders. See data.py for why.
STATE_COLS = CATEGORICAL + [
    "GrowthFactor", "AOV", "MonthlyOrders", "in_share", "ue_share", "dd_share", "sd_share",
    "COGSRate", "OPEXRate", "CommissionRate", "DeliveryRadiusKM", "DeliveryCostPerOrder",
]

TARGETS = {
    "TotalNetProfit": "Total monthly net profit ($)",
    "NetProfitPerOrder": "Net profit per order ($)",
    "InStoreNetProfit": "In-store net profit ($)",
    "UberEatsNetProfit": "Uber Eats net profit ($)",
    "DoorDashNetProfit": "DoorDash net profit ($)",
    "SelfDeliveryNetProfit": "Self-delivery net profit ($)",
}

# Business assumptions used by the optimiser / scenario engine (all adjustable in the app)
DEFAULT_TARGET_MARGIN = 0.05        # minimum acceptable aggregator margin when negotiating
CONFORMAL_COVERAGE = 0.90           # nominal coverage for confidence bands
