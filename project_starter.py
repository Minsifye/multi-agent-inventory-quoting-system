import pandas as pd
import numpy as np
import os
import time
import dotenv
import ast
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union
from sqlalchemy import create_engine, Engine

# Create an SQLite database
db_engine = create_engine("sqlite:///munder_difflin.db")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0


def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": item_value,
        })

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    return {
        "as_of_date": as_of_date,
        "cash_balance": cash,
        "inventory_value": inventory_value,
        "total_assets": cash + inventory_value,
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################

import json
import difflib
from dataclasses import dataclass, field
from typing import Optional

from smolagents import ToolCallingAgent, OpenAIServerModel, tool


# Set up and load your env parameters and instantiate your model.

# The project .env (searched upward from here) wins over keys exported in the shell.
dotenv.load_dotenv(dotenv.find_dotenv(usecwd=True), override=True)

VOCAREUM_API_BASE = "https://openai.vocareum.com/v1"
OPENAI_API_BASE = "https://api.openai.com/v1"
DEFAULT_MODEL_ID = "gpt-4o-mini"


def build_model() -> OpenAIServerModel:
    """
    Instantiate the LLM shared by every agent.

    The Udacity proxy key (UDACITY_OPENAI_API_KEY) is preferred, as in the lesson
    exercises. A plain OPENAI_API_KEY is accepted as a fallback; Vocareum keys
    (prefixed "voc-") are routed to the Vocareum proxy automatically. Both the
    endpoint and model can be overridden with OPENAI_API_BASE / OPENAI_MODEL_ID.

    Returns:
        OpenAIServerModel: A smolagents model wrapper for an OpenAI-compatible endpoint.
    """
    udacity_key = os.getenv("UDACITY_OPENAI_API_KEY")
    api_key = udacity_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set UDACITY_OPENAI_API_KEY (or OPENAI_API_KEY) in a .env file.")

    api_base = os.getenv("OPENAI_API_BASE")
    if not api_base:
        uses_vocareum = bool(udacity_key) or api_key.startswith("voc-")
        api_base = VOCAREUM_API_BASE if uses_vocareum else OPENAI_API_BASE

    return OpenAIServerModel(
        model_id=os.getenv("OPENAI_MODEL_ID", DEFAULT_MODEL_ID),
        api_base=api_base,
        api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Business rules (internal - never shown to customers)
# ---------------------------------------------------------------------------

# Catalog unit prices are our customer list prices; our supplier sells to us at
# a wholesale fraction of list. Kept internal so margins are never disclosed.
WHOLESALE_COST_RATIO = 0.70

# Bulk discount tiers on the total number of units in a quote: (minimum units, rate).
BULK_DISCOUNT_TIERS = [(10_000, 0.15), (5_000, 0.10), (1_000, 0.05)]

# Orders above this value trigger a full financial health check before finalising.
LARGE_ORDER_THRESHOLD = 500.00

SHEETS_PER_REAM = 500

# Phrases that must never appear in customer-facing text.
SENSITIVE_PHRASES = ["wholesale", "margin", "profit", "cost ratio", "traceback", "exception", "cash balance"]


# ---------------------------------------------------------------------------
# Shared state (lesson 5/6 pattern): a structured record of the request being
# processed, so agents exchange facts through state rather than free text.
# ---------------------------------------------------------------------------

@dataclass
class OrderLine:
    """One line of a customer's request, mapped (or not) to a catalog item."""
    requested_description: str
    quantity: int
    catalog_item: Optional[str] = None
    unit_price: float = 0.0
    status: str = "pending"  # in_stock | restock_required | too_late | insufficient_stock | not_carried
    reason: str = ""
    available_date: str = ""
    line_subtotal: float = 0.0
    line_total: float = 0.0
    sold: bool = False

    @property
    def is_fulfillable(self) -> bool:
        return self.status in ("in_stock", "restock_required")


@dataclass
class RestockPlan:
    """Supplier purchases the inventory agent has decided are needed for one item."""
    item_name: str
    shortfall_qty: int      # units needed to cover this order (affects delivery date)
    replenish_qty: int      # extra units to bring stock back to its minimum level
    supplier_delivery_date: str
    unit_cost: float


@dataclass
class Quote:
    """Pricing produced by the quoting agent for the fulfillable lines."""
    subtotal: float
    total_units: int
    discount_rate: float
    discount_amount: float
    total: float
    rationale: str = ""


@dataclass
class RequestState:
    """Everything the agent team knows about the request currently in progress."""
    request_id: int
    request_text: str
    request_date: str
    customer_context: Dict[str, str]
    delivery_deadline: Optional[str] = None
    lines: List[OrderLine] = field(default_factory=list)
    restock_plans: Dict[str, RestockPlan] = field(default_factory=dict)
    assessed: bool = False
    quote: Optional[Quote] = None
    restock_completed: bool = False
    stock_order_ids: List[int] = field(default_factory=list)
    sale_transaction_ids: List[int] = field(default_factory=list)
    sale_finalized: bool = False
    shipment_date: Optional[str] = None
    outcome: str = "pending"  # fulfilled | partially_fulfilled | declined

    def fulfillable_lines(self) -> List[OrderLine]:
        return [line for line in self.lines if line.is_fulfillable]

    def unfulfillable_lines(self) -> List[OrderLine]:
        return [line for line in self.lines if not line.is_fulfillable]


class SystemState:
    """Holds the active request plus the history of completed requests."""

    def __init__(self):
        self.current: Optional[RequestState] = None
        self.history: List[RequestState] = []

    def start_request(self, state: RequestState) -> None:
        self.current = state

    def close_request(self) -> None:
        if self.current is not None:
            self.history.append(self.current)
        self.current = None


SYSTEM_STATE = SystemState()


def active_request() -> RequestState:
    """Return the request in progress, raising if tools are called out of context."""
    if SYSTEM_STATE.current is None:
        raise ValueError("No customer request is currently being processed.")
    return SYSTEM_STATE.current


def log_activity(agent_name: str, message: str) -> None:
    """Print a one-line trace so the processing pipeline is visible in the terminal."""
    print(f"   -> [{agent_name}] {message}")


# ---------------------------------------------------------------------------
# Internal helpers shared by the tools
# ---------------------------------------------------------------------------

def load_carried_items() -> pd.DataFrame:
    """Return the product lines we actively stock (the 'inventory' reference table)."""
    return pd.read_sql("SELECT item_name, category, unit_price, min_stock_level FROM inventory", db_engine)


def resolve_carried_item(item_name: str) -> Optional[Dict]:
    """Case-insensitively match a name to a carried item; return its row as a dict or None."""
    carried = load_carried_items()
    matches = carried[carried["item_name"].str.lower() == item_name.strip().lower()]
    if matches.empty:
        return None
    return matches.iloc[0].to_dict()


def current_stock(item_name: str, as_of_date: str) -> int:
    """Net on-hand units of an item as of a date (wraps get_stock_level)."""
    stock_df = get_stock_level(item_name, as_of_date)
    return int(stock_df["current_stock"].iloc[0] or 0)


def parse_iso_date(date_str: str) -> Optional[str]:
    """Normalise a YYYY-MM-DD string; return None for blanks or unparseable values."""
    if not date_str or date_str.strip().lower() in ("", "none", "null", "n/a"):
        return None
    try:
        return datetime.fromisoformat(date_str.strip()[:10]).strftime("%Y-%m-%d")
    except ValueError:
        return None


def discount_rate_for_units(total_units: int) -> float:
    """Look up the bulk discount rate for a given number of units."""
    for minimum_units, rate in BULK_DISCOUNT_TIERS:
        if total_units >= minimum_units:
            return rate
    return 0.0


def build_customer_summary(state: RequestState) -> str:
    """
    Deterministic, customer-safe description of the request outcome.

    Used by the orchestrator to ground its reply and as a fallback reply if an
    LLM step fails. Contains no costs, margins or internal identifiers.
    """
    parts = []
    fulfilled = [line for line in state.lines if line.sold]
    unfulfilled = [line for line in state.lines if not line.sold]

    if fulfilled and state.quote:
        parts.append("Items confirmed:")
        for line in fulfilled:
            parts.append(
                f"- {line.quantity:,} x {line.catalog_item} (requested as '{line.requested_description}') "
                f"at ${line.unit_price:.2f} each = ${line.line_subtotal:,.2f}"
            )
        parts.append(f"Subtotal: ${state.quote.subtotal:,.2f}")
        if state.quote.discount_rate > 0:
            parts.append(
                f"Bulk discount: {state.quote.discount_rate:.0%} for {state.quote.total_units:,} units "
                f"(-${state.quote.discount_amount:,.2f})"
            )
        parts.append(f"Total charged: ${state.quote.total:,.2f}")
        parts.append(f"Estimated delivery date: {state.shipment_date}")
        if state.quote.rationale:
            parts.append(f"Pricing notes: {state.quote.rationale}")

    if unfulfilled:
        parts.append("Items we cannot supply:")
        for line in unfulfilled:
            reason = line.reason or "This item could not be confirmed for your order."
            parts.append(f"- {line.quantity:,} x '{line.requested_description}': {reason}")

    if not fulfilled:
        parts.append("No charge has been made because none of the requested items could be supplied.")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Tools for inventory agent
# ---------------------------------------------------------------------------

@tool
def get_inventory_snapshot(as_of_date: str) -> str:
    """
    List every item currently in stock with its unit price and minimum stock level.
    Use this to answer inventory questions and to find catalog names for requested items.

    Args:
        as_of_date: Date of the snapshot in YYYY-MM-DD format.

    Returns:
        A JSON list of items with item_name, category, current_stock, unit_price and min_stock_level.
    """
    stock_by_item = get_all_inventory(as_of_date)
    carried = load_carried_items().set_index("item_name")
    snapshot = []
    for item_name, stock in sorted(stock_by_item.items()):
        details = carried.loc[item_name] if item_name in carried.index else None
        snapshot.append({
            "item_name": item_name,
            "category": details["category"] if details is not None else "unknown",
            "current_stock": int(stock),
            "unit_price": float(details["unit_price"]) if details is not None else None,
            "min_stock_level": int(details["min_stock_level"]) if details is not None else None,
        })
    return json.dumps(snapshot)


@tool
def check_item_stock(item_name: str, as_of_date: str) -> str:
    """
    Check the stock level of one specific catalog item and whether it is below its reorder point.

    Args:
        item_name: Exact catalog item name, e.g. "Glossy paper".
        as_of_date: Date to check in YYYY-MM-DD format.

    Returns:
        A short description of current stock, minimum stock level and reorder status.
    """
    item = resolve_carried_item(item_name)
    if item is None:
        return f"'{item_name}' is not an item we carry."
    stock = current_stock(item["item_name"], as_of_date)
    below_minimum = stock < item["min_stock_level"]
    return (
        f"{item['item_name']}: {stock} units on hand as of {as_of_date}; "
        f"minimum stock level {item['min_stock_level']}; "
        f"{'BELOW minimum - reorder recommended' if below_minimum else 'stock level healthy'}."
    )


@tool
def estimate_supplier_delivery(quantity: int, order_date: str) -> str:
    """
    Estimate when our supplier would deliver a restock order of the given size.

    Args:
        quantity: Number of units to order from the supplier.
        order_date: Date the supplier order is placed, in YYYY-MM-DD format.

    Returns:
        The estimated supplier delivery date in YYYY-MM-DD format.
    """
    return get_supplier_delivery_date(order_date, quantity)


@tool
def record_order_line(requested_description: str, catalog_item_name: str, quantity: int) -> str:
    """
    Record one line of the customer's request, mapped to the exact catalog item we carry.
    Call once per requested item. Use catalog_item_name "NOT_CARRIED" if no carried item
    is a reasonable match.

    Args:
        requested_description: The item as the customer described it, e.g. "A4 glossy paper".
        catalog_item_name: Exact carried catalog item name, or "NOT_CARRIED".
        quantity: Number of units (sheets/items) requested. Convert reams to sheets (1 ream = 500 sheets).

    Returns:
        Confirmation of the recorded line, or an error with suggested catalog names.
    """
    state = active_request()
    if quantity <= 0:
        return "Error: quantity must be a positive whole number."
    # A new line invalidates any earlier feasibility evaluation.
    state.assessed = False

    if catalog_item_name.strip().upper() == "NOT_CARRIED":
        state.lines.append(OrderLine(
            requested_description=requested_description,
            quantity=int(quantity),
            status="not_carried",
            reason="This product is not part of our current product range.",
        ))
        return f"Recorded '{requested_description}' x{quantity} as not carried."

    item = resolve_carried_item(catalog_item_name)
    if item is None:
        carried_names = load_carried_items()["item_name"].tolist()
        suggestions = difflib.get_close_matches(catalog_item_name, carried_names, n=3, cutoff=0.4)
        return (
            f"Error: '{catalog_item_name}' is not a carried item. Closest carried items: {suggestions}. "
            "Retry with an exact name or use NOT_CARRIED."
        )

    state.lines.append(OrderLine(
        requested_description=requested_description,
        quantity=int(quantity),
        catalog_item=item["item_name"],
        unit_price=float(item["unit_price"]),
    ))
    return f"Recorded '{requested_description}' x{quantity} as catalog item '{item['item_name']}'."


@tool
def evaluate_order_feasibility(delivery_deadline: str) -> str:
    """
    Check stock and supplier lead times for all recorded order lines against the customer's
    deadline, and decide which items need restocking. Call after recording every line.

    Args:
        delivery_deadline: Customer's required delivery date in YYYY-MM-DD format, or "none" if not stated.

    Returns:
        A per-line availability report with status, availability date and reasons.
    """
    state = active_request()
    if not state.lines:
        return "Error: no order lines recorded yet. Use record_order_line first."

    state.delivery_deadline = parse_iso_date(delivery_deadline)
    state.restock_plans = {}
    carried = load_carried_items().set_index("item_name")

    # Aggregate demand per catalog item (two lines may map to the same product).
    demand_by_item: Dict[str, int] = {}
    for line in state.lines:
        if line.catalog_item:
            demand_by_item[line.catalog_item] = demand_by_item.get(line.catalog_item, 0) + line.quantity

    item_status: Dict[str, Dict[str, str]] = {}
    for item_name, needed in demand_by_item.items():
        on_hand = current_stock(item_name, state.request_date)
        min_level = int(carried.loc[item_name, "min_stock_level"])
        unit_cost = float(carried.loc[item_name, "unit_price"]) * WHOLESALE_COST_RATIO
        shortfall = max(0, needed - on_hand)
        replenish = max(0, min_level - max(0, on_hand - needed))

        if shortfall == 0:
            item_status[item_name] = {"status": "in_stock", "date": state.request_date, "reason": ""}
        else:
            supplier_date = get_supplier_delivery_date(state.request_date, shortfall)
            if state.delivery_deadline and supplier_date > state.delivery_deadline:
                item_status[item_name] = {
                    "status": "too_late",
                    "date": supplier_date,
                    "reason": (
                        f"We only have {on_hand:,} units on hand; restocking the remaining {shortfall:,} units "
                        f"from our supplier would arrive on {supplier_date}, after your required delivery date "
                        f"of {state.delivery_deadline}."
                    ),
                }
                continue
            item_status[item_name] = {"status": "restock_required", "date": supplier_date, "reason": ""}

        state.restock_plans[item_name] = RestockPlan(
            item_name=item_name,
            shortfall_qty=shortfall,
            replenish_qty=replenish,
            supplier_delivery_date=item_status[item_name]["date"],
            unit_cost=unit_cost,
        )

    # Purchasing decision: only commit to restocks the company can afford.
    cash_available = get_cash_balance(state.request_date)
    for item_name, plan in list(state.restock_plans.items()):
        shortfall_cost = plan.shortfall_qty * plan.unit_cost
        if shortfall_cost > cash_available:
            item_status[item_name] = {
                "status": "insufficient_stock",
                "date": "",
                "reason": "We cannot source enough of this item in time to fill the requested quantity.",
            }
            del state.restock_plans[item_name]
        else:
            cash_available -= shortfall_cost

    for line in state.lines:
        if line.catalog_item:
            info = item_status[line.catalog_item]
            line.status, line.available_date, line.reason = info["status"], info["date"], info["reason"]

    state.assessed = True
    report = [{
        "requested": line.requested_description,
        "catalog_item": line.catalog_item or "NOT_CARRIED",
        "quantity": line.quantity,
        "status": line.status,
        "available_date": line.available_date,
        "reason": line.reason,
    } for line in state.lines]
    return json.dumps({"delivery_deadline": state.delivery_deadline, "lines": report})


@tool
def place_restock_orders() -> str:
    """
    Place supplier purchase orders for the current request: cover any shortfall needed to
    fill the order and top items back up to their minimum stock level. Only call after a
    quote has been prepared.

    Returns:
        A summary of the supplier orders placed and their expected delivery dates.
    """
    state = active_request()
    if state.quote is None:
        return "Error: a quote must be prepared before restocking for this order."
    if state.restock_completed:
        return "Restock orders for this request have already been placed."

    fulfillable_items = {line.catalog_item for line in state.fulfillable_lines()}
    placed = []
    for item_name, plan in state.restock_plans.items():
        if item_name not in fulfillable_items:
            continue
        # Shortfall and top-up are separate supplier orders so the top-up's size
        # never pushes back the delivery date the customer is waiting on.
        for label, qty in (("order shortfall", plan.shortfall_qty), ("min-level top-up", plan.replenish_qty)):
            if qty <= 0:
                continue
            cost = round(qty * plan.unit_cost, 2)
            if cost > get_cash_balance(state.request_date):
                placed.append(f"SKIPPED {label} for {item_name}: insufficient funds")
                continue
            transaction_id = create_transaction(item_name, "stock_orders", qty, cost, state.request_date)
            state.stock_order_ids.append(transaction_id)
            delivery = get_supplier_delivery_date(state.request_date, qty)
            placed.append(f"{label}: {qty} x {item_name}, supplier delivery {delivery}")

    state.restock_completed = True
    return "Supplier orders placed:\n" + ("\n".join(placed) if placed else "none required (all items in stock).")


# ---------------------------------------------------------------------------
# Tools for quoting agent
# ---------------------------------------------------------------------------

@tool
def search_past_quotes(search_terms: str, limit: int = 5) -> str:
    """
    Search historical quotes for similar requests to calibrate pricing and wording.

    Args:
        search_terms: Comma-separated keywords, e.g. "cardstock, ceremony".
        limit: Maximum number of quotes to return.

    Returns:
        A JSON list of similar past quotes (request excerpt, total amount, explanation, order size, event type).
    """
    terms = [term.strip() for term in search_terms.split(",") if term.strip()]
    results = search_quote_history(terms, limit=limit)

    # search_quote_history ANDs its terms; fall back to single-term searches for broader recall.
    if not results:
        seen = set()
        for term in terms:
            for quote in search_quote_history([term], limit=limit):
                key = quote["original_request"]
                if key not in seen:
                    seen.add(key)
                    results.append(quote)
            if len(results) >= limit:
                break

    compact = [{
        "request_excerpt": str(quote["original_request"])[:200],
        "total_amount": quote["total_amount"],
        "explanation": str(quote["quote_explanation"])[:300],
        "order_size": quote["order_size"],
        "event_type": quote["event_type"],
    } for quote in results[:limit]]
    return json.dumps(compact) if compact else "No similar past quotes found."


@tool
def calculate_quote() -> str:
    """
    Price every fulfillable line of the current request at list price and apply the
    company's bulk discount tiers (5% from 1,000 units, 10% from 5,000, 15% from 10,000).

    Returns:
        A JSON price breakdown: per-line subtotals, total units, discount rate and amount, and total.
    """
    state = active_request()
    if not state.assessed:
        return "Error: the inventory assessment must be completed before quoting."

    lines = state.fulfillable_lines()
    subtotal = 0.0
    total_units = 0
    for line in lines:
        line.line_subtotal = round(line.quantity * line.unit_price, 2)
        subtotal += line.line_subtotal
        total_units += line.quantity

    rate = discount_rate_for_units(total_units)
    discount_amount = round(subtotal * rate, 2)
    for line in lines:
        line.line_total = round(line.line_subtotal * (1 - rate), 2)

    state.quote = Quote(
        subtotal=round(subtotal, 2),
        total_units=total_units,
        discount_rate=rate,
        discount_amount=discount_amount,
        total=round(subtotal - discount_amount, 2),
    )
    return json.dumps({
        "lines": [{
            "item": line.catalog_item,
            "quantity": line.quantity,
            "unit_price": line.unit_price,
            "line_subtotal": line.line_subtotal,
        } for line in lines],
        "total_units": total_units,
        "subtotal": state.quote.subtotal,
        "discount_rate": rate,
        "discount_amount": discount_amount,
        "total": state.quote.total,
    })


# ---------------------------------------------------------------------------
# Tools for ordering (sales) agent
# ---------------------------------------------------------------------------

@tool
def check_cash_balance(as_of_date: str) -> str:
    """
    Check the company's cash balance (internal use only, never share with customers).

    Args:
        as_of_date: Date in YYYY-MM-DD format.

    Returns:
        The cash balance as of the date.
    """
    return f"Cash balance as of {as_of_date}: ${get_cash_balance(as_of_date):,.2f}"


@tool
def run_financial_health_check(as_of_date: str) -> str:
    """
    Generate the company financial report and summarise its health. Use before finalising
    large orders (internal use only, never share with customers).

    Args:
        as_of_date: Date in YYYY-MM-DD format.

    Returns:
        Cash, inventory value, total assets and the number of items below minimum stock.
    """
    report = generate_financial_report(as_of_date)
    carried = load_carried_items().set_index("item_name")
    low_stock = [
        entry["item_name"] for entry in report["inventory_summary"]
        if entry["item_name"] in carried.index and entry["stock"] < carried.loc[entry["item_name"], "min_stock_level"]
    ]
    return json.dumps({
        "cash_balance": round(report["cash_balance"], 2),
        "inventory_value": round(report["inventory_value"], 2),
        "total_assets": round(report["total_assets"], 2),
        "items_below_min_stock": low_stock,
        "healthy": report["cash_balance"] > 0,
    })


@tool
def finalize_sale() -> str:
    """
    Finalise the current order: record a sales transaction for every fulfillable line at its
    quoted (discounted) price after confirming stock is available. Call once per request.

    Returns:
        An order confirmation with the items sold, amount charged and delivery date, or an error.
    """
    state = active_request()
    if state.quote is None:
        return "Error: no quote has been prepared for this request."
    if state.sale_finalized:
        return "This sale has already been finalised."
    if state.restock_plans and not state.restock_completed:
        return "Error: restock orders must be placed before the sale can be finalised."

    sold_lines = []
    for line in state.fulfillable_lines():
        on_hand = current_stock(line.catalog_item, state.request_date)
        if on_hand < line.quantity:
            line.status = "insufficient_stock"
            line.reason = "We cannot source enough of this item in time to fill the requested quantity."
            continue
        transaction_id = create_transaction(
            line.catalog_item, "sales", line.quantity, line.line_total, state.request_date
        )
        state.sale_transaction_ids.append(transaction_id)
        line.sold = True
        sold_lines.append(line)

    # Re-price if any line dropped out, so the charge matches what was sold.
    charged = round(sum(line.line_total for line in sold_lines), 2)
    if abs(charged - state.quote.total) > 0.005:
        state.quote.subtotal = round(sum(line.line_subtotal for line in sold_lines), 2)
        state.quote.total_units = sum(line.quantity for line in sold_lines)
        state.quote.discount_amount = round(state.quote.subtotal - charged, 2)
        state.quote.total = charged

    state.sale_finalized = True
    if sold_lines:
        state.shipment_date = max(line.available_date for line in sold_lines)
        state.outcome = "fulfilled" if len(sold_lines) == len(state.lines) else "partially_fulfilled"
        return (
            f"Sale finalised: {len(sold_lines)} line(s), total charged ${charged:,.2f}, "
            f"delivery on {state.shipment_date}."
        )
    state.outcome = "declined"
    return "No lines could be sold; nothing was charged."


# ---------------------------------------------------------------------------
# Tools for business advisor agent
# ---------------------------------------------------------------------------

@tool
def get_financial_report(as_of_date: str) -> str:
    """
    Generate the full company financial report: cash, inventory value, total assets,
    top-selling products and items below their minimum stock level.

    Args:
        as_of_date: Date in YYYY-MM-DD format.

    Returns:
        A JSON financial report.
    """
    report = generate_financial_report(as_of_date)
    carried = load_carried_items().set_index("item_name")
    low_stock = [{
        "item_name": entry["item_name"],
        "stock": int(entry["stock"]),
        "min_stock_level": int(carried.loc[entry["item_name"], "min_stock_level"]),
    } for entry in report["inventory_summary"]
        if entry["stock"] < carried.loc[entry["item_name"], "min_stock_level"]]
    return json.dumps({
        "as_of_date": report["as_of_date"],
        "cash_balance": round(report["cash_balance"], 2),
        "inventory_value": round(report["inventory_value"], 2),
        "total_assets": round(report["total_assets"], 2),
        # Drop the opening-cash seed row (item_name None), which is not a product sale.
        "top_selling_products": [p for p in report["top_selling_products"] if p.get("item_name")],
        "items_below_min_stock": low_stock,
    }, default=str)


@tool
def get_request_outcomes() -> str:
    """
    Summarise how every processed customer request ended: outcome, revenue and the
    reasons any items were declined.

    Returns:
        A JSON list with one entry per processed request.
    """
    summary = []
    for state in SYSTEM_STATE.history:
        summary.append({
            "request_id": state.request_id,
            "date": state.request_date,
            "customer": state.customer_context.get("job", ""),
            "outcome": state.outcome,
            "revenue": state.quote.total if state.quote and state.sale_transaction_ids else 0.0,
            "declined_items": [
                {"requested": line.requested_description, "quantity": line.quantity, "status": line.status}
                for line in state.lines if not line.sold
            ],
        })
    return json.dumps(summary)


# Set up your agents and create an orchestration agent that will manage them.

class InventoryAgent(ToolCallingAgent):
    """Maps requests to catalog items, checks stock/lead times and places supplier restocks."""

    def __init__(self, model: OpenAIServerModel):
        super().__init__(
            tools=[
                get_inventory_snapshot,
                check_item_stock,
                estimate_supplier_delivery,
                record_order_line,
                evaluate_order_feasibility,
                place_restock_orders,
            ],
            model=model,
            name="inventory_agent",
            description="Checks stock, supplier lead times and decides/places reorders.",
            max_steps=12,
            verbosity_level=0,
        )

    def assess_request(self, state: RequestState) -> str:
        """Break the customer request into catalog lines and evaluate feasibility."""
        carried_names = load_carried_items()["item_name"].tolist()
        prompt = f"""
You are the inventory manager of a paper supply company. Today's date is {state.request_date}.

Customer request:
\"\"\"{state.request_text}\"\"\"

Items we carry (exact names): {json.dumps(carried_names)}

Steps:
1. For EVERY item the customer asks for, call record_order_line once.
   - Map it to the single best carried item name, or use NOT_CARRIED if nothing we carry is a reasonable match.
   - Our general paper types (e.g. "Glossy paper", "Matte paper", "Colored paper", "Cardstock") are standard
     letter/A4 size, so "A4 glossy paper" -> "Glossy paper", "heavy cardstock" -> "Cardstock",
     "A4 printer paper" -> "A4 paper", "8.5x11 colored paper" -> "Colored paper".
   - Requests that explicitly need a different size (A3, A5) or a product we do not list
     (e.g. balloons, tickets, streamers, envelopes, napkins, A3 paper) are NOT_CARRIED.
   - Quantity is in sheets/units; convert reams to sheets (1 ream = {SHEETS_PER_REAM} sheets).
2. Call evaluate_order_feasibility with the customer's required delivery date (YYYY-MM-DD) or "none".
3. Reply with a brief availability summary of each line (status and reason).
"""
        return str(self.run(prompt))

    def restock_for_request(self, state: RequestState) -> str:
        """Place the supplier orders needed for the quoted request."""
        prompt = f"""
You are the inventory manager. Today's date is {state.request_date}.
The order has been quoted. Call place_restock_orders exactly once to cover any shortfall and bring
items back to their minimum stock level, then reply with a one-paragraph summary of the purchases.
"""
        return str(self.run(prompt))


class QuotingAgent(ToolCallingAgent):
    """Prices requests using list prices, bulk discount tiers and historical quotes."""

    def __init__(self, model: OpenAIServerModel):
        super().__init__(
            tools=[search_past_quotes, calculate_quote],
            model=model,
            name="quoting_agent",
            description="Generates competitive quotes with bulk discounts informed by quote history.",
            max_steps=6,
            verbosity_level=0,
        )

    def prepare_quote(self, state: RequestState) -> str:
        """Search similar past quotes, price the order and write a customer-facing rationale."""
        items = [f"{line.quantity} x {line.catalog_item}" for line in state.fulfillable_lines()]
        prompt = f"""
You are the sales quoting specialist of a paper supply company.
Customer: a {state.customer_context.get('job', 'customer')} organising a {state.customer_context.get('event', 'event')}
(order size: {state.customer_context.get('need_size', 'unknown')}).
Items we can supply: {items}

Steps:
1. Call search_past_quotes with 2-3 comma-separated keywords (e.g. the main item and the event type)
   to see how similar orders were priced.
2. Call calculate_quote to get the official price breakdown. Never invent or change prices.
3. Reply with a 2-3 sentence customer-facing pricing rationale: mention the bulk discount (or why
   none applies, e.g. how many more units would reach the next tier) and how the price compares to
   similar past orders. Do NOT mention costs, margins or internal systems.
"""
        return str(self.run(prompt))


class SalesAgent(ToolCallingAgent):
    """Finalises orders: checks the company's financial position and records sales."""

    def __init__(self, model: OpenAIServerModel):
        super().__init__(
            tools=[check_cash_balance, run_financial_health_check, finalize_sale],
            model=model,
            name="sales_agent",
            description="Finalises sales transactions after financial checks.",
            max_steps=6,
            verbosity_level=0,
        )

    def finalize_order(self, state: RequestState) -> str:
        """Run the pre-sale checks and record the sale."""
        order_total = state.quote.total if state.quote else 0.0
        prompt = f"""
You are the sales operations manager. Today's date is {state.request_date}.
A quoted order worth ${order_total:,.2f} is ready to be finalised.

Steps:
1. Call check_cash_balance for {state.request_date}.
2. If the order is worth more than ${LARGE_ORDER_THRESHOLD:,.2f}, also call run_financial_health_check for {state.request_date}.
3. Call finalize_sale exactly once.
4. Reply with the confirmation returned by finalize_sale.
"""
        return str(self.run(prompt))


class BusinessAdvisorAgent(ToolCallingAgent):
    """Reviews all processed requests and the financial report to recommend improvements."""

    def __init__(self, model: OpenAIServerModel):
        super().__init__(
            tools=[get_financial_report, get_request_outcomes, get_inventory_snapshot],
            model=model,
            name="business_advisor_agent",
            description="Analyses transactions and recommends operational improvements.",
            max_steps=6,
            verbosity_level=0,
        )

    def advise(self, as_of_date: str) -> str:
        """Produce an internal business review as of the given date."""
        prompt = f"""
You are a business advisor for a paper supply company. Review operations as of {as_of_date}.
Call get_financial_report, get_request_outcomes and get_inventory_snapshot, then write an internal
memo (under 250 words) with: (1) key performance figures, (2) the main reasons orders were lost,
(3) three concrete recommendations to increase revenue and efficiency (e.g. products to start
stocking, items to reorder, stock levels to raise).
"""
        return str(self.run(prompt))


def workflow_complete(final_answer, memory, agent=None) -> bool:
    """final_answer check: the orchestrator may only reply once the order has been fully handled."""
    state = active_request()
    if not state.assessed:
        raise ValueError("Call delegate_inventory_assessment before replying to the customer.")
    if state.fulfillable_lines() and state.quote is None:
        raise ValueError("Some items can be supplied: call delegate_quote_generation before replying.")
    if state.quote is not None and not state.sale_finalized:
        raise ValueError(
            "Our policy is to fulfil every item we can supply, even when other items are unavailable: "
            "call delegate_order_fulfillment, then get_order_summary, before replying."
        )
    return True


def no_sensitive_content(final_answer, memory, agent=None) -> bool:
    """final_answer check: customer replies must not leak internal financial or system details."""
    text_lower = str(final_answer).lower()
    leaked = [phrase for phrase in SENSITIVE_PHRASES if phrase in text_lower]
    if leaked:
        raise ValueError(f"Reply mentions internal information ({leaked}); rewrite it without those details.")
    return True


class OrchestratorAgent(ToolCallingAgent):
    """Front-desk agent that delegates each step to the worker agents and replies to the customer."""

    def __init__(self, model: OpenAIServerModel):
        self.inventory_agent = InventoryAgent(model)
        self.quoting_agent = QuotingAgent(model)
        self.sales_agent = SalesAgent(model)

        @tool
        def delegate_inventory_assessment() -> str:
            """
            Ask the inventory agent to map the customer's request to catalog items and check
            stock and delivery feasibility. Always the first step.

            Returns:
                Availability of each requested item, with reasons for anything we cannot supply.
            """
            state = active_request()
            if state.assessed:
                return build_line_status_report(state)
            log_activity("Inventory Agent", "assessing stock and delivery feasibility")
            self._run_worker(self.inventory_agent.assess_request, state)
            if not state.assessed:
                # One retry with a clean slate if the worker stopped before evaluating.
                state.lines = []
                self._run_worker(self.inventory_agent.assess_request, state)
            if not state.assessed:
                return "Inventory assessment failed; tell the customer we will follow up shortly."
            return build_line_status_report(state)

        @tool
        def delegate_quote_generation() -> str:
            """
            Ask the quoting agent to price the items we can supply, applying bulk discounts.
            Call after the inventory assessment if at least one item is available.

            Returns:
                The quote breakdown and a customer-facing pricing rationale.
            """
            state = active_request()
            if not state.assessed:
                return "Error: run delegate_inventory_assessment first."
            if not state.fulfillable_lines():
                return "Nothing to quote: none of the requested items can be supplied."
            if state.quote is None:
                log_activity("Quoting Agent", "searching quote history and pricing the order")
                rationale = self._run_worker(self.quoting_agent.prepare_quote, state)
                if state.quote is None:
                    log_activity("Orchestrator", "quoting agent did not price the order; applying standard pricing")
                    calculate_quote()
                state.quote.rationale = rationale if rationale and not is_sensitive(rationale) else ""
            quote = state.quote
            return json.dumps({
                "subtotal": quote.subtotal,
                "total_units": quote.total_units,
                "discount_rate": quote.discount_rate,
                "discount_amount": quote.discount_amount,
                "total": quote.total,
                "rationale": quote.rationale,
            })

        @tool
        def delegate_order_fulfillment() -> str:
            """
            Fulfil the quoted order: the inventory agent places any supplier restocks, then the
            sales agent finalises the sale. Call after the quote has been generated.

            Returns:
                The order confirmation, or an explanation of why it could not be completed.
            """
            state = active_request()
            if state.quote is None:
                return "Error: run delegate_quote_generation first."
            if not state.restock_completed:
                log_activity("Inventory Agent", "placing supplier restock orders")
                self._run_worker(self.inventory_agent.restock_for_request, state)
                if not state.restock_completed:
                    log_activity("Orchestrator", "inventory agent did not restock; placing orders directly")
                    place_restock_orders()
            if not state.sale_finalized:
                log_activity("Sales Agent", "running financial checks and recording the sale")
                self._run_worker(self.sales_agent.finalize_order, state)
                if not state.sale_finalized:
                    log_activity("Orchestrator", "sales agent did not finalise; finalising directly")
                    finalize_sale()
            return build_customer_summary(state)

        @tool
        def get_order_summary() -> str:
            """
            Get the authoritative, customer-safe summary of the current request outcome.
            Use it to write the final reply.

            Returns:
                Items confirmed with prices, discounts and delivery date, plus items declined with reasons.
            """
            return build_customer_summary(active_request())

        super().__init__(
            tools=[delegate_inventory_assessment, delegate_quote_generation, delegate_order_fulfillment, get_order_summary],
            model=model,
            name="orchestrator",
            description="Handles customer inquiries and delegates to inventory, quoting and sales agents.",
            max_steps=10,
            verbosity_level=0,
            final_answer_checks=[workflow_complete, no_sensitive_content],
        )

    @staticmethod
    def _run_worker(worker_method, state: RequestState) -> str:
        """Run a worker agent step, containing failures so they never reach the customer."""
        try:
            return worker_method(state)
        except Exception as error:  # LLM/API errors are logged internally only
            log_activity("Orchestrator", f"worker error contained: {type(error).__name__}: {error}")
            return ""

    def handle_request(self, request_id: int, request_text: str, request_date: str,
                       customer_context: Dict[str, str]) -> Dict[str, str]:
        """
        Process one customer request end to end.

        Returns:
            Dict with the customer-facing 'response' and the request 'outcome'.
        """
        state = RequestState(
            request_id=request_id,
            request_text=request_text,
            request_date=request_date,
            customer_context=customer_context,
        )
        SYSTEM_STATE.start_request(state)
        log_activity("Orchestrator", "received request, delegating to specialists")

        prompt = f"""
You are the customer service lead of the Beaver's Choice Paper Company. Today's date is {request_date}.
A {customer_context.get('job', 'customer')} sent this request:
\"\"\"{request_text}\"\"\"

Handle it by delegating, in this order:
1. delegate_inventory_assessment
2. If at least one item is available: delegate_quote_generation, then delegate_order_fulfillment.
   The customer has asked to place the order and our policy is partial fulfilment: always fulfil the
   items we can supply, even if other items are unavailable.
3. get_order_summary
Then call final_answer with a polite reply to the customer that:
- lists each confirmed item with quantity, unit price and line amount, the subtotal, any bulk
  discount with the reason it applies, the total charged and the delivery date;
- explains clearly, for each item we cannot supply, the reason (not carried, or cannot be delivered
  by their deadline) and suggests an alternative where reasonable (e.g. a later delivery date);
- uses only figures from the order summary. Never mention costs, margins, cash, internal tools,
  agents, or errors, and do not include personal data.
"""
        try:
            response = str(self.run(prompt))
        except Exception as error:
            log_activity("Orchestrator", f"orchestrator error contained: {type(error).__name__}")
            response = ""

        # Partial-fulfilment policy: never leave a quoted order unprocessed.
        if state.assessed and state.quote is not None and not state.sale_finalized:
            log_activity("Orchestrator", "quoted order left unfinished; completing fulfilment")
            if not state.restock_completed:
                place_restock_orders()
            finalize_sale()
            response = "Thank you for your order request.\n" + build_customer_summary(state)

        # Guarantee a complete, safe reply even if the LLM response is empty or off-policy.
        if not state.assessed:
            response = (
                "Thank you for your order request. We were unable to review it automatically today; "
                "a member of our sales team will contact you shortly to confirm availability and pricing. "
                "No charge has been made."
            )
        elif not response.strip() or is_sensitive(response):
            response = (
                "Thank you for your order request.\n" + build_customer_summary(state)
            )
        if state.outcome == "pending":
            state.outcome = "declined" if not state.sale_transaction_ids else "partially_fulfilled"

        outcome = state.outcome
        SYSTEM_STATE.close_request()
        log_activity("Orchestrator", f"request complete - outcome: {outcome}")
        return {"response": response, "outcome": outcome}


def is_sensitive(text_value: str) -> bool:
    """True if text contains phrases that must not reach customers."""
    lowered = text_value.lower()
    return any(phrase in lowered for phrase in SENSITIVE_PHRASES)


def build_line_status_report(state: RequestState) -> str:
    """Customer-safe JSON of each line's availability, returned to the orchestrator."""
    return json.dumps({
        "delivery_deadline": state.delivery_deadline,
        "lines": [{
            "requested": line.requested_description,
            "quantity": line.quantity,
            "catalog_item": line.catalog_item or "not carried",
            "can_supply": line.is_fulfillable,
            "available_date": line.available_date,
            "reason": line.reason,
        } for line in state.lines],
    })


# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios():

    print("Initializing Database...")
    init_database(db_engine)
    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Get initial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    ############
    ############
    ############
    # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
    ############
    ############
    ############

    model = build_model()
    orchestrator = OrchestratorAgent(model)
    business_advisor = BusinessAdvisorAgent(model)

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        ############
        ############
        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        ############
        ############

        result = orchestrator.handle_request(
            request_id=idx + 1,
            request_text=request_with_date,
            request_date=request_date,
            customer_context={"job": row["job"], "event": row["event"], "need_size": row["need_size"]},
        )
        response = result["response"]

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "cash_balance": current_cash,
                "inventory_value": current_inventory,
                "outcome": result["outcome"],
                "response": response,
            }
        )

        time.sleep(1)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    # Internal business review by the advisor agent (not customer facing).
    print("\n===== BUSINESS ADVISOR MEMO =====")
    try:
        advisor_memo = business_advisor.advise(final_date)
    except Exception as error:
        advisor_memo = f"Business advisor unavailable: {type(error).__name__}"
    print(advisor_memo)
    with open("business_advisor_memo.txt", "w") as memo_file:
        memo_file.write(advisor_memo)

    # Save results
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()
