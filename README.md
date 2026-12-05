# Multi-Agent Inventory, Quoting and Sales System for a Paper Supply Company

A team of five LLM agents that reads a customer's free-text paper-supply request, checks stock and supplier lead times, prices a quote with bulk discounts, and records the sale in a SQLite database. It writes a customer-safe reply for each request.

> This project is part of my learning journey in **Agentic AI** through the Udacity Agentic AI course. See [Learning Context](#learning-context).

---

## Table of Contents

1. [Overview](#overview)
2. [What It Can Do](#what-it-can-do)
3. [Architecture and Workflow](#architecture-and-workflow)
4. [Agents](#agents)
5. [Tech Stack](#tech-stack)
6. [How It Works](#how-it-works)
7. [Setup and Installation](#setup-and-installation)
8. [Usage and Example](#usage-and-example)
9. [Concepts Used](#concepts-used)
10. [Design Decisions](#design-decisions)
11. [Testing and Results](#testing-and-results)
12. [Where Else This Pattern Can Be Used](#where-else-this-pattern-can-be-used)
13. [Limitations and Future Improvements](#limitations-and-future-improvements)
14. [Project Structure](#project-structure)
15. [Learning Context](#learning-context)

---

## Overview

A paper supply company loses sales because it answers customer inquiries slowly, can't tell quickly whether it can deliver by the customer's deadline, and quotes inconsistently. This system automates that flow. For every incoming request it decides what can be supplied and by when, prices it using bulk-discount rules and past quotes, restocks from suppliers if needed, and replies to the customer with the reasons for anything it can't fulfil.

## What It Can Do

- Map messy free-text requests ("200 sheets of A4 glossy paper") to exact catalog items.
- Check current stock and supplier lead times against the customer's delivery deadline.
- Place restock orders, and top stock back up to minimum levels after each sale.
- Quote with bulk discounts (5% / 10% / 15%), informed by similar historical quotes.
- Fulfil orders **partially** when only some items are available, and explain every declined item.
- Run a financial health check on larger orders.
- Produce an internal memo (Business Advisor agent) after all requests are processed.
- Keep internal data (costs, margins, cash) out of customer replies.

## Architecture and Workflow

The diagram is saved as an image ([agent_workflow_diagram.png](agent_workflow_diagram.png)) and as editable Mermaid source ([agent_workflow_diagram.mmd](agent_workflow_diagram.mmd)).

![Agent workflow diagram](agent_workflow_diagram.png)

In short: **Customer request → Orchestrator → Inventory Agent → Quoting Agent → (restock) → Sales Agent → Orchestrator → Customer reply**, with shared structured state and a SQLite database underneath.

## Agents

The system uses 5 agents, the maximum allowed by the project brief.

| # | Agent | Responsibility |
|---|---|---|
| 1 | **Orchestrator** | Receives the request, delegates each step to the specialists in a fixed order, and writes the final customer reply. It never touches the database directly. |
| 2 | **Inventory Agent** | Maps request text to catalog items, checks stock and lead times against the deadline, decides what to reorder, and places supplier orders. |
| 3 | **Quoting Agent** | Prices the supplyable items, applies bulk discounts, and writes the pricing rationale from similar past quotes. |
| 4 | **Sales Agent** | Checks cash, runs a financial health check on larger orders, re-checks stock, and records the sale. |
| 5 | **Business Advisor Agent** | Runs once after all requests. Reviews financials and outcomes and writes an internal memo with recommendations. |

## Tech Stack

- **Python**
- **smolagents**: `ToolCallingAgent` for each agent, `@tool` for tools
- **OpenAI-compatible API** (`gpt-4o-mini` by default)
- **SQLite** through **SQLAlchemy**
- **pandas** for CSV data and reporting
- **python-dotenv** for API keys

## How It Works

1. **Inquiry.** A request arrives with a date and customer context, for example "200 sheets of A4 glossy paper by 2025-04-10".
2. **Inventory check.** The Inventory Agent records one order line per item and assigns a status:
   - `in_stock`
   - `restock_required` (supplier can deliver by the deadline)
   - `too_late` (lead time misses the deadline)
   - `insufficient_stock` (restock is not affordable)
   - `not_carried`
3. **Quote.** If any line can be supplied, the Quoting Agent calculates the price. Bulk tiers are based on total units: 5% at 1,000 or more, 10% at 5,000 or more, 15% at 10,000 or more.
4. **Transaction.** The Inventory Agent places supplier orders (a shortfall order that sets the delivery date, plus a separate top-up to minimum stock). The Sales Agent then records the sale.
5. **Reply.** The Orchestrator writes the customer reply: items, unit prices, discount, total, delivery date, and a reason for every declined item.
6. **Review.** After all requests, the Business Advisor writes `business_advisor_memo.txt`.

## Setup and Installation

```bash
# 1. Enter the project folder
cd multi-agent-inventory-quoting-system

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies (includes smolagents)
pip install -r requirements.txt

# 4. Create a .env file with your API key
echo 'UDACITY_OPENAI_API_KEY=your_key_here' > .env
#    or: OPENAI_API_KEY=sk-...   (optional: OPENAI_API_BASE, OPENAI_MODEL_ID)

# 5. Run the full evaluation (creates the SQLite DB if needed)
python project_starter.py
```

Notes:
- Keys starting with `voc-` and the `UDACITY_OPENAI_API_KEY` variable are routed to the Vocareum proxy automatically. A plain OpenAI key uses the standard OpenAI endpoint.
- The database (`munder_difflin.db`) is generated from the CSV files in this folder.
- **Never commit `.env`.**
- A full run calls the LLM many times, so expect API costs.

## Usage and Example

Running `python project_starter.py` processes all 20 requests in `quote_requests_sample.csv` in date order. It prints each agent's trace and writes:

- `test_results.csv`: one row per request with the date, cash balance, inventory value, outcome, and the customer reply
- `business_advisor_memo.txt`: the internal recommendations memo
- `run_log.txt`: the console trace from a full run

A request, abridged from request #1 in `test_results.csv`:

```
Request:  200 sheets of A4 glossy paper, 100 sheets of heavy cardstock (white),
          100 sheets of colored paper (assorted colors)

Reply:    - 200 sheets of Glossy paper  at $0.20 each = $40.00
          - 100 sheets of Cardstock     at $0.15 each = $15.00
          - 100 sheets of Colored paper at $0.10 each = $10.00
          Subtotal: $65.00   Total charged: $65.00   Delivery: 2025-04-01
          (400 units: no bulk discount applies)
```

A declined request (#2) was told that colorful poster paper, streamers and balloons are outside the product range.

## Concepts Used

| Concept | How it appears in this project |
|---|---|
| **Multi-agent orchestration** | A coordinator agent delegates to specialist agents with non-overlapping roles. |
| **Tool use** | Each agent has tools that wrap deterministic database and pricing functions. |
| **Shared structured state** | A `RequestState` dataclass carries order lines, statuses, quote and transaction IDs between agents. |
| **Guardrails and guarded tool ordering** | Tools refuse to run out of order, so a wrong LLM choice can't corrupt the database. |
| **Output validation** | `final_answer_checks` reject customer replies that contain internal terms (margins, cash, errors). |
| **Retrieval of similar history** | Past quotes are searched to inform pricing rationale. |
| **Separation of language and logic** | The LLM does language work (understanding, mapping, explaining). Arithmetic and database writes happen in plain code. |
| **Resilience** | Worker exceptions are caught, and key deterministic tools are called directly if a worker stops early. |

## Design Decisions

- **smolagents `ToolCallingAgent`.** It matches the pattern used in the course lessons, with simple tool decoration and explicit agents.
- **Shared structured state instead of free-text hand-offs.** Numbers don't drift between LLM calls.
- **Guarded tools.** For example, `calculate_quote` needs a completed assessment, and `finalize_sale` needs restocking done. The tradeoff is more code, in return for safety.
- **Partial fulfilment.** Selling what can be supplied protects revenue, instead of rejecting the whole order.
- **Business Advisor as the fifth agent.** It adds analysis without overlapping any customer-facing role.
- **Strict item matching.** Standard letter/A4 stock only. A3/A5 sizes and products not stocked are declined consistently.

The full reasoning is in [reflection_report.md](reflection_report.md).

## Testing and Results

The system was run on all 20 requests in `quote_requests_sample.csv`. The full outputs are in `test_results.csv` and `run_log.txt`. Results as reported in `reflection_report.md`:

| Metric | Result |
|---|---|
| Requests that changed the cash balance | 17 of 20 |
| Fully fulfilled / partially fulfilled | 3 / 14 |
| Declined with a stated reason | 3 |
| Revenue from sales | $3,673.50 |
| Cash balance | $45,059.70 → $46,639.47 |
| Customer replies that leaked internal data | 0 of 20 |

Two guardrails were added after the first run exposed failures. These were orders replied to before partial fulfilment, and lines recorded after they had been evaluated. LLM output varies from run to run, so exact numbers may differ if you re-run.

## Where Else This Pattern Can Be Used

The "intake → availability check → quote → transaction" pattern fits many businesses:

- Wholesale and distribution order desks
- Parts and spares quoting for manufacturers
- Travel and event booking (availability, pricing, confirmation)
- Rental and fleet management
- Printing, catering, and other made-to-order services
- Procurement assistants that check stock and reorder from suppliers

## Limitations and Future Improvements

Current limitations:
- Lines are all-or-nothing, so a line with partial stock on hand is declined whole.
- Item matching is sometimes loose, and substitutions aren't confirmed with the customer.
- Products customers ask for repeatedly but the company doesn't stock are only reported, not acted on.
- Margins on rush restocks can be thin.
- It runs as a batch script, with no live inbox or API.

Improvements for a real application:

1. **Partial quantities and alternative dates** instead of declining a whole line.
2. **Demand-driven product range:** use the Advisor's outcome analysis to add frequently requested items.
3. **Forecast-driven safety stock** for fast-moving items ahead of peak periods.
4. **Customer confirmation of substitutions** before charging.
5. **Negotiation agent** that can counter-offer on price or date.
6. **Real integrations:** email intake, ERP or inventory systems, payment, and supplier APIs.
7. **Automated regression tests** over a labeled set of requests, and cost and latency tracking.
8. **Human-in-the-loop approval** for large orders or low-margin quotes.

## Project Structure

```
multi-agent-inventory-quoting-system/
├── README.md
├── LICENSE
├── .gitignore
├── project_starter.py              # complete implementation (single file)
├── requirements.txt
├── agent_workflow_diagram.png      # workflow diagram
├── agent_workflow_diagram.mmd      # diagram source (Mermaid)
├── reflection_report.md            # design document and evaluation
├── quote_requests_sample.csv       # 20 test requests
├── quote_requests.csv, quotes.csv  # historical data
├── test_results.csv                # output of the evaluation run
├── business_advisor_memo.txt       # internal memo from the Advisor agent
├── run_log.txt                     # console trace of a full run
├── munder_difflin.db               # generated SQLite database
└── project_instructions.txt, project_overview.txt, rubric.txt   # course brief
```

## Learning Context

This project is part of my learning of **Agentic AI** through the **Udacity Agentic AI course**. It covers multi-agent design, tool use, orchestration, guardrails, and evaluation. The starter code, data and brief come from Udacity, and I designed and implemented the agents, tools and workflow.

## License

Released under the MIT License (see [LICENSE](LICENSE)). Built for educational purposes.