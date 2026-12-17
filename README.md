# Enterprise AI Portfolio & Value Management Hub

A control view for an AI Portfolio Manager. It shows what is on the industrial AI book, why it is funded, where value is realized, and which initiatives should be held at the next stage-gate.

**Live demo:** [https://yulia-ai-portfolio.streamlit.app](https://yulia-ai-portfolio.streamlit.app)

`data/ai_portfolio_mock.csv` is a 25-row synthetic dataset built to demonstrate that steering logic. It is not a historical book and not a financial forecast. Investment, value cases, and stages are scaled so the portfolio ROI is positive, while some pilots and the retired case have not earned back their cost.

The steering pitch is in [docs/ai-portfolio-pitch.pdf](docs/ai-portfolio-pitch.pdf) and [docs/ai-portfolio-pitch.pptx](docs/ai-portfolio-pitch.pptx).

## The three questions

**What are we doing with AI?**
Twenty-five initiatives across aggregates, minerals processing, metals refining, and the group functions that support them. Each row has a business unit, a category (enterprise-wide, business-led, or everyday AI), a stage, a role as sponsor, and a one-line description.

**Why are we doing it?**
Each initiative is tied to one strategic goal: energy and water efficiency, productivity, internal efficiency, or risk and safety.

**What value is it creating?**
Investment is full cost. Expected value is the approved value case. Realized value is what has been booked: zero in Intake and Discovery, partial in Pilot, and close to the case in Production. Portfolio ROI is `(realized value − investment) / investment`.

## Stage-gate

Funding and risk are checked before an initiative moves on. Value tracking continues after go-live. A case that misses the hurdle moves to Retired, and its cost stays in the ROI.

```mermaid
flowchart LR
    A[Intake] --> B[Discovery]
    B --> C[Pilot]
    C --> D[Production]
    D --> E[Value Tracking]
```

| Gate | Required to progress |
| --- | --- |
| Intake → Discovery | Business problem, sponsor, and strategic goal defined. |
| Discovery → Pilot | Data readiness at the sufficient-data bar, EU AI Act risk classified, initial cost/value case reviewed with Finance. |
| Pilot → Production | Measurable KPIs validated, technical and security sign-off complete, delivery risk below 70%. |
| Production → Value Tracking | Realized value tracked against the approved business case; reuse opportunities logged. |

The same four gates are drawn on the Executive Overview tab. EU AI Act class and data readiness (1–5) are called out on Risk & Readiness. High-risk uses in this book are worker monitoring and safety components, not product quality inspection.

## What the tabs are for

| Tab | Use it to |
| --- | --- |
| Executive Overview | Read investment, expected value, realized value, and ROI, then see the book by stage and value by business unit. |
| Overlaps & Reuse | Find components already used in more than one unit, and clusters inside a unit that may be duplication. |
| Risk & Readiness | Compare investment with the value case, and isolate high EU AI Act risk or low data readiness before scale. |
| ML Signals & Predictions | See where delivery risk clusters on low data readiness, and which initiatives in different units describe the same work. |

Sidebar filters for business unit, category, and stage apply to every tab. Leave a filter empty to include all values.

## Lightweight ML signals

Both models are fit on the 25-row synthetic book to show the method. A production model would be trained on historical gate outcomes.

- **Stage-gate delivery risk.** Logistic regression scores each initiative from 0–100% using investment, expected value, data readiness, EU AI Act class, and category. The portfolio chart is a 2×2 matrix: readiness against that score, with a 70% gate-hold line and an 80% critical line. Bubble size is investment. Color is the EU AI Act tier. High-risk cases list three factual options: hold the gate, narrow scope onto the existing reusable component, or pause and reallocate effort. There is no estimated budget-loss figure.
- **Overlap detection.** TF-IDF and cosine similarity compare names, descriptions, and reusable-component tags across business units, including pairs that a shared tag did not already group.

## Run locally

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints. The default is `http://localhost:8501`.
